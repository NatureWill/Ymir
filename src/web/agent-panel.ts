/// <reference path="../agent/md.d.ts" />
import { FitAddon, init as initGhostty, Terminal } from 'ghostty-web';
import { runPrompt } from '../agent/run-prompt';
import { manipulationGuide, teleopTools } from '../agent/teleop-tools';
import manipulationSkill from '../agent/manipulation-skill.md' with { type: 'text' };
import type { CompiledProgram } from '../ir/compiler';
import type { ManipulationIR } from '../ir/schema';
import type { Vec3, Workcell } from '../sim/contract';
import { computeWristCamera } from '../task/manipulation/posture';
import {
  TeleopRuntime,
  type CompileReply,
  type CompileRequest,
  type ControlRequest,
  type DriftPolicy,
  type ExecRequest,
  type ObserveRequest,
  type RingSnapshot,
  type RuntimeReceipt,
} from '../task/manipulation/runtime';
import type { ManipulationIntent } from '../task/teleop';
import type { VlmModelEntry } from '../vlm/config';
import { projectWorldFromMat4, raycastHeadFromMat4 } from './camera-ray';
import { control, externalAgentHolds, FREE, setControl, type ControlSnapshot } from './control-lock';
import type { CompiledPreviewReply, Frame } from './protocol';

export type { DriftPolicy };
export type ListedModel = VlmModelEntry;

export interface AgentStatusPayload {
  running: boolean;
  connected: boolean;
  sandbox?: string;
  workspaceDir?: string;
  model: string;
  driftPolicy: DriftPolicy;
  turns: number;
  toolCalls: number;
  driftAborts: number;
  goalMet: boolean;
  cacheHitRate: number;
  totalTokens: number;
}

export interface AgentContextSnapshot {
  locked: boolean;
  dirtyWhileLocked: boolean;
  driftPolicy: DriftPolicy;
  taskName: string;
  taskPrompt: string;
  customInstructions: string;
  parts: {
    core: string;
    policy: string;
    taskGoal: string;
    custom: string;
    assembled: string;
  };
  openingUserPrompt: string;
  tools: { name: string; description: string; params: string[]; schemaJson: string }[];
  transcript: {
    index: number;
    role: 'system' | 'user' | 'assistant' | 'tool';
    label: string;
    detail: string;
    images: number;
    cached: boolean;
  }[];
  estimatedSystemTokens: number;
  estimatedToolsTokens: number;
  totalFramesInContext: number;
  cacheHitRate: number;
  totalTokens: number;
}

export interface AgentVisionFrame {
  index: number;
  simTimeS: number;
  relS: number;
  events: string[];
  camera: 'head' | 'left_wrist' | 'right_wrist';
  mimeType: string;
  base64: string;
}

export interface AgentVisionPayload {
  source: 'observe' | 'exec' | 'control' | 'preview';
  frames: AgentVisionFrame[];
}

interface BrowserRawExposure {
  jpeg: string;
  camera: number[];
}

export interface AgentHostHooks {
  getSpec(): Workcell | undefined;
  getFrame(): Frame | undefined;
  getTableTopM(): number;
  getTaskInfo(): { taskName: string; prompt: string };
  headExposure(): { jpeg: string; camera: number[] };
  wristExposure(eye: Vec3, lookAt: Vec3, up: Vec3, fovDeg?: number): { jpeg: string };
  sendTeleop(action: ManipulationIntent, autoPlay?: boolean): Promise<Frame>;
  compileIR(program: ManipulationIR, camera?: number[]): Promise<CompiledPreviewReply>;
  // `admit` runs right before the program goes to the simulation, and throws when it may not.
  execIR(program: ManipulationIR, camera?: number[], autoPlay?: boolean, admit?: () => void): Promise<Frame>;
  play(): Promise<void>;
  pause(): Promise<void>;
  reset(): Promise<void>;
  onStatus(status: AgentStatusPayload): void;
  onEndpointEdit?(patch: { model?: string }): void;
  onVisionFrames?(payload: AgentVisionPayload): void;
  onControl(snapshot: ControlSnapshot): void;
  // Calls `accept` once the page can be taken, before it changes. Rejects with the reason the page is busy.
  takeForAgent(accept: () => void): Promise<void>;
}

const POLICY_STORAGE = 'ymir-agent-policy';
const CUSTOM_STORAGE = 'ymir-agent-custom-instructions';
const RECONNECT_MS = 2000;
// "Hand back" shows up where "Stop and take over" was, so a second click of a double-click can land on it.
const HAND_BACK_GUARD_MS = 1000;
// Calls only an agent makes. The others are also commands the operator types in Pi's terminal.
const AGENT_CALLS = new Set(['take', 'observe', 'compile', 'exec', 'control']);

function estimateTokens(text: string): number {
  if (!text) return 0;
  let cjk = 0;
  for (const ch of text) {
    if (ch.charCodeAt(0) > 0x2e7f) cjk++;
  }
  return Math.max(1, Math.ceil(cjk * 1.1 + (text.length - cjk) / 4));
}

const TOOLS_SUMMARY = teleopTools.map((t) => ({
  name: t.name,
  description: t.description,
  params: Object.keys((t.parameters as { properties?: Record<string, unknown> }).properties ?? {}),
  schemaJson: JSON.stringify(t.parameters, null, 2),
}));
const ESTIMATED_TOOLS_TOKENS = estimateTokens(
  JSON.stringify(teleopTools.map(({ name, description, parameters }) => ({ name, description, parameters }))),
);

function buildPromptPreview(
  taskPrompt: string,
  driftPolicy: DriftPolicy,
  customInstructions: string,
  workspaceDir?: string,
) {
  const core = [
    'You are an embodied humanoid robot manipulation engineer operating a dual-arm dexterous robot (Ymir: 2x7-DOF Rokae arms + 2x20-DOF Wuji hands) via Physical System 0 (`ymir-ir@1`).',
    '',
    '## Asynchronous Real-Time World',
    '- The 600Hz physics simulation runs CONTINUOUSLY in real time even while you think. Control guards (self-collision CBF, support invariants, slip monitor) execute independently on the kernel.',
    '- Every `observe` / `exec` / `control` receipt includes `thinkElapsedS`, `eventsWhileThinking`, `eventsDuringAction`, `execution` (modeHistory + physical trap stack trace), and event-pinned keyframes.',
    '- YOU choose `frames` (1..8) per call: 1-2 for calm positioning, 3-5 for contact probing, grasping, lifting, or dynamic motion.',
    '',
    '## Visual & Spatial Guide',
    '- Head camera images include a 0..1000 coordinate grid (`u` left->right, `v` top->bottom), with cyan `L` and orange `R` fingertip markers (red at limit).',
    '- Check `goalMet` in every response. Stop immediately once `goalMet` is `true` and give a concise final summary.',
    ...(workspaceDir
      ? [
          '',
          '## Sandbox Environment',
          `- Writable workspace: \`${workspaceDir}\` (repository is mounted read-only at \`./repo\`).`,
        ]
      : []),
    '',
    manipulationGuide,
    '',
    manipulationSkill.trim(),
  ].join('\n');

  const policy =
    driftPolicy === 'abort'
      ? '## Drift Policy · B (Abort)\n- Stale commands abort safely (`abortedByDrift: true`) with fresh frames when critical events occur during thinking.'
      : '## Drift Policy · A (Continue)\n- Commands execute immediately and `eventsWhileThinking` are highlighted alongside sampled frames.';

  const taskGoal = `## Current Task Goal\n${taskPrompt.trim() || 'Complete the manipulation task cleanly and safely.'}`;
  const trimmedCustom = customInstructions.trim();
  const custom = trimmedCustom ? `## Custom Instructions\n${trimmedCustom}` : '';
  const assembled = [core, policy, taskGoal, ...(custom ? [custom] : [])].join('\n\n');
  return { core, policy, taskGoal, custom, assembled };
}

async function decodeImage(jpegBase64: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Failed to decode head frame'));
    img.src = `data:image/jpeg;base64,${jpegBase64}`;
  });
}

async function annotateSnap(
  snap: RingSnapshot<BrowserRawExposure>,
  nowSimS: number,
  spec: Workcell,
  opts: { grid?: boolean; crop?: [number, number, number, number]; events?: string[] },
): Promise<string> {
  if (!snap.raw) return '';
  const outW = 672,
    outH = 384;
  const canvas = document.createElement('canvas');
  canvas.width = outW;
  canvas.height = outH;
  const ctx = canvas.getContext('2d')!;
  const img = await decodeImage(snap.raw.jpeg);
  ctx.drawImage(img, 0, 0, outW, outH);

  if (opts.grid !== false) {
    ctx.save();
    ctx.font = '600 11px ui-monospace, SFMono-Regular, Menlo, monospace';
    for (let step = 100; step < 1000; step += 100) {
      const major = step === 500;
      const gx = Math.round((step / 1000) * outW);
      const gy = Math.round((step / 1000) * outH);
      ctx.strokeStyle = major ? 'rgba(255,255,255,0.34)' : 'rgba(255,255,255,0.16)';
      ctx.lineWidth = major ? 1.2 : 1;
      ctx.setLineDash(major ? [] : [4, 4]);
      ctx.beginPath();
      ctx.moveTo(gx, 0);
      ctx.lineTo(gx, outH);
      ctx.moveTo(0, gy);
      ctx.lineTo(outW, gy);
      ctx.stroke();
      if (step % 200 === 0) {
        ctx.fillStyle = 'rgba(15,23,42,0.62)';
        ctx.fillRect(gx + 3, 2, 26, 14);
        ctx.fillRect(2, gy + 3, 26, 14);
        ctx.fillStyle = 'rgba(226,232,240,0.92)';
        ctx.fillText(String(step), gx + 5, 13);
        ctx.fillText(String(step), 4, gy + 14);
      }
    }
    ctx.restore();
  }

  const markers: { label: string; pos: Vec3; color: string }[] = [
    { label: 'L', pos: snap.teleop.left.measured, color: snap.teleop.left.reachable ? '#22d3ee' : '#ef4444' },
    { label: 'R', pos: snap.teleop.right.measured, color: snap.teleop.right.reachable ? '#fb923c' : '#ef4444' },
  ];
  for (const m of markers) {
    const p = projectWorldFromMat4(m.pos, snap.raw.camera, spec, outW, outH);
    if (!p) continue;
    const [mx, my] = p;
    ctx.save();
    ctx.strokeStyle = 'rgba(15,23,42,0.8)';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.arc(mx, my, 8, 0, Math.PI * 2);
    ctx.stroke();
    ctx.strokeStyle = m.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(mx, my, 8, 0, Math.PI * 2);
    ctx.moveTo(mx - 13, my);
    ctx.lineTo(mx - 4, my);
    ctx.moveTo(mx + 4, my);
    ctx.lineTo(mx + 13, my);
    ctx.moveTo(mx, my - 13);
    ctx.lineTo(mx, my - 4);
    ctx.moveTo(mx, my + 4);
    ctx.lineTo(mx, my + 13);
    ctx.stroke();
    ctx.fillStyle = 'rgba(15,23,42,0.85)';
    ctx.fillRect(mx + 10, my - 10, 14, 16);
    ctx.fillStyle = m.color;
    ctx.font = '700 12px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillText(m.label, mx + 13, my + 2);
    ctx.restore();
  }

  let finalCanvas = canvas;
  if (opts.crop && opts.crop.length === 4) {
    const x1 = Math.max(0, Math.min(outW - 8, Math.floor((opts.crop[0] / 1000) * outW)));
    const y1 = Math.max(0, Math.min(outH - 8, Math.floor((opts.crop[1] / 1000) * outH)));
    const x2 = Math.max(x1 + 8, Math.min(outW, Math.ceil((opts.crop[2] / 1000) * outW)));
    const y2 = Math.max(y1 + 8, Math.min(outH, Math.ceil((opts.crop[3] / 1000) * outH)));
    const cw = x2 - x1,
      ch = y2 - y1;
    const scale = cw < 360 ? 2 : 1;
    const cropped = document.createElement('canvas');
    cropped.width = cw * scale;
    cropped.height = ch * scale;
    const cctx = cropped.getContext('2d')!;
    cctx.drawImage(canvas, x1, y1, cw, ch, 0, 0, cropped.width, cropped.height);
    finalCanvas = cropped;
  }

  const fctx = finalCanvas.getContext('2d')!;
  const relS = snap.simTimeS - nowSimS;
  const relTag = Math.abs(relS) < 0.05 ? 'now' : `${relS.toFixed(1)}s`;
  const evTag = opts.events?.length ? ` · ${opts.events[0]}` : '';
  const text = `t=${snap.simTimeS.toFixed(1)}s (${relTag})${evTag}`;
  fctx.font = '600 12px ui-monospace, SFMono-Regular, Menlo, monospace';
  const tw = Math.ceil(fctx.measureText(text).width) + 14;
  fctx.fillStyle = 'rgba(15,23,42,0.8)';
  fctx.fillRect(6, 6, tw, 22);
  fctx.fillStyle = '#f1f5f9';
  fctx.fillText(text, 13, 21);

  return finalCanvas.toDataURL('image/jpeg', 0.85).split(',')[1];
}

let ghosttyReady: Promise<void> | undefined;

// Workbench Agent Panel: connects ghostty-web to a real sandboxed local Pi TUI PTY
// and bridges reverse-RPC teleop calls (`observe` / `compile` / `exec` / `control`)
// of Pi and of external agents to the live browser TeleopRuntime and Agent Vision pane.
export class AgentPanel {
  private term?: Terminal;
  private fit?: FitAddon;
  private resizeObserver?: ResizeObserver;
  private readonly runtime: TeleopRuntime<BrowserRawExposure>;
  private readonly decoder = new TextDecoder();

  private mounted?: Promise<void>;
  private active = false;
  private hasVision = false;
  private lastCaptureWallMs = 0;
  private rpcInFlight = 0;

  private bridgeWs?: WebSocket;
  private bridgeId?: string;
  private agentHost?: { available?: boolean; sandbox?: string; token?: string; mcp?: string };
  // From the operator's stop until the host confirms it. A call that crosses it on the wire must not run.
  private takingOver = false;
  private tookOverAtMs = -Infinity;
  // From the operator's hand-back until the host confirms it.
  private handingBack = false;
  // From pressing the chip to hold agents off until the host confirms it.
  private pendingHold = false;
  private pageHidden = false;
  private reconnectTimer?: ReturnType<typeof setTimeout>;
  private ptyWs?: WebSocket;
  private connecting?: Promise<void>;
  private connected = false;
  private ptyReady = false;
  private pendingPtyInput: string[] = [];

  private sandboxKind?: string;
  private workspaceDir?: string;

  private modelId = '';
  private models: ListedModel[] = [];
  private driftPolicy: DriftPolicy =
    localStorage.getItem(POLICY_STORAGE) === 'continue' ? 'continue' : 'abort';
  private customInstructions = localStorage.getItem(CUSTOM_STORAGE) ?? '';
  private taskName = '';
  private taskPrompt = '';

  private running = false;
  private turns = 0;
  private toolCalls = 0;
  private driftAborts = 0;
  private goalMet = false;
  private cacheHitRate = 0;
  private totalTokens = 0;

  constructor(
    private readonly container: HTMLElement,
    private readonly hooks: AgentHostHooks,
  ) {
    this.runtime = new TeleopRuntime<BrowserRawExposure>(
      {
        taskName: () => this.hooks.getTaskInfo().taskName,
        prompt: () => this.hooks.getTaskInfo().prompt,
        seed: () => 0,
        timeScale: () => 1,
        tableTopM: () => this.hooks.getTableTopM(),
        simTimeS: () => this.simTimeS(),
        tick: () => this.hooks.getFrame()?.sample.tick ?? 0,
        isPaused: () => !(this.hooks.getFrame()?.playing ?? false),
        isGoalMet: () => this.hooks.getFrame()?.result.success === true,
        readState: () => this.hooks.getFrame()!.teleop!,
        captureRaw: () => {
          this.lastCaptureWallMs = performance.now();
          return this.hooks.headExposure();
        },
        renderFrame: async (snap, nowSimS, opts) => ({
          mimeType: 'image/jpeg',
          base64: await annotateSnap(snap, nowSimS, this.hooks.getSpec()!, opts),
        }),
        renderWristFrame: async (snap, side, nowSimS) => this.renderWristSnap(snap, side, nowSimS),
        compile: async (ir) => {
          const cam = this.hooks.headExposure().camera;
          const res = await this.hooks.compileIR(ir, cam);
          return {
            ir,
            resolvedModes: ir.modes,
            sides: res.sides,
            estimatedDurationS: res.estimatedDurationS,
            diagnostics: res.diagnostics,
            ok: res.ok,
            previewJoints: [],
            previewHands: res.previewHands,
            resolvedCenters: res.resolvedCenters,
          } satisfies CompiledProgram;
        },
        projectPixel: (u, v, height) => {
          const spec = this.hooks.getSpec();
          if (!spec) return undefined;
          return raycastHeadFromMat4(u, v, this.hooks.getTableTopM() + height, this.hooks.headExposure().camera, spec);
        },
        submitIR: async (ir, resume) => {
          const cam = this.hooks.headExposure().camera;
          const compiledRes = await this.hooks.compileIR(ir, cam);
          const entry = ir.modes[ir.entry];
          const isStop = entry?.law?.kind === 'stop' && !entry.on?.length;
          const admit = () => {
            if (!isStop) this.requireAgentCall('exec');
          };
          admit();
          // A stop is admitted after a take-over too, and must not start what the operator stopped.
          if (!isStop) await resume?.();
          const frame = await this.hooks.execIR(ir, cam, !isStop, admit);
          const id = frame.teleop!.execution!.id;
          return {
            id,
            compiled: {
              ir,
              resolvedModes: ir.modes,
              sides: compiledRes.sides,
              estimatedDurationS: compiledRes.estimatedDurationS,
              diagnostics: compiledRes.diagnostics,
              ok: compiledRes.ok,
              previewJoints: [],
              previewHands: compiledRes.previewHands,
              resolvedCenters: compiledRes.resolvedCenters,
            },
            state: frame.teleop!,
          };
        },
        readExecution: (id) => {
          const ex = this.hooks.getFrame()?.teleop?.execution;
          return ex?.id === id ? ex : undefined;
        },
        waitSim: (seconds, stopCheck) => this.waitSim(seconds, stopCheck),
      },
      { driftPolicy: this.driftPolicy, ringMax: 220 },
    );
  }

  /** Whether `/mcp` on this host drives the page. */
  get mcpServed(): boolean {
    return this.agentHost?.mcp === 'workbench';
  }

  /** Whether the page has a bridge to the host. */
  get online(): boolean {
    return this.bridgeId !== undefined;
  }

  getConfig() {
    return {
      model: this.modelId,
      driftPolicy: this.driftPolicy,
      customInstructions: this.customInstructions,
    };
  }

  getContextSnapshot(): AgentContextSnapshot {
    const info = this.hooks.getTaskInfo();
    const taskName = info.taskName || this.taskName;
    const taskPrompt = info.prompt || this.taskPrompt;
    const parts = buildPromptPreview(taskPrompt || taskName, this.driftPolicy, this.customInstructions, this.workspaceDir);
    const goal = taskPrompt.trim() || taskName || 'the active task';
    return {
      locked: false,
      dirtyWhileLocked: false,
      driftPolicy: this.driftPolicy,
      taskName,
      taskPrompt,
      customInstructions: this.customInstructions,
      parts,
      openingUserPrompt: runPrompt(goal),
      tools: TOOLS_SUMMARY,
      transcript: [],
      estimatedSystemTokens: estimateTokens(parts.assembled),
      estimatedToolsTokens: ESTIMATED_TOOLS_TOKENS,
      totalFramesInContext: 0,
      cacheHitRate: this.cacheHitRate,
      totalTokens: this.totalTokens,
    };
  }

  // Reserve 2 rightmost columns exclusively for ghostty-web's overlay scrollbar so it never clips TUI text.
  private ptyColsFor(termCols: number): number {
    return Math.max(20, termCols - 2);
  }

  private fitNow() {
    const term = this.term;
    if (!term || !this.active) return;
    const el = this.container;
    const cs = getComputedStyle(el);
    const padX = (parseFloat(cs.paddingLeft) || 0) + (parseFloat(cs.paddingRight) || 0);
    const padY = (parseFloat(cs.paddingTop) || 0) + (parseFloat(cs.paddingBottom) || 0);
    const innerW = Math.max(0, el.clientWidth - padX);
    const innerH = Math.max(0, el.clientHeight - padY);
    if (innerW < 40 || innerH < 30) return;

    const renderer = (term as unknown as { renderer?: { getMetrics?(): { width: number; height: number } } }).renderer;
    const metrics = renderer?.getMetrics?.();
    let cols: number | undefined;
    let rows: number | undefined;
    if (metrics && metrics.width > 0 && metrics.height > 0) {
      cols = Math.max(24, Math.floor(innerW / metrics.width));
      rows = Math.max(6, Math.floor(innerH / metrics.height));
    } else {
      const proposed = this.fit?.proposeDimensions();
      if (proposed) {
        cols = Math.max(24, proposed.cols);
        rows = Math.max(6, proposed.rows);
      }
    }
    if (cols && rows && (cols !== term.cols || rows !== term.rows)) {
      term.resize(cols, rows);
    }
  }

  fitTerminal() {
    requestAnimationFrame(() => this.fitNow());
  }

  focusTerminal() {
    if (!externalAgentHolds()) this.term?.focus();
  }

  private emitReceiptVision(source: 'observe' | 'exec' | 'control', receipt: RuntimeReceipt) {
    const valid = (receipt.frames ?? []).filter((f) => Boolean(f.base64));
    if (!valid.length) return;
    this.hasVision = true;
    this.hooks.onVisionFrames?.({
      source,
      frames: valid.map((f) => ({
        index: f.index,
        simTimeS: f.simTimeS,
        relS: f.relS,
        events: f.events,
        camera: f.camera ?? 'head',
        mimeType: f.mimeType,
        base64: f.base64,
      })),
    });
  }

  private pushStatus() {
    this.hooks.onStatus({
      running: this.running,
      connected: this.connected,
      sandbox: this.sandboxKind,
      workspaceDir: this.workspaceDir,
      model: this.modelId,
      driftPolicy: this.driftPolicy,
      turns: this.turns,
      toolCalls: this.toolCalls,
      driftAborts: this.driftAborts,
      goalMet: this.goalMet,
      cacheHitRate: this.cacheHitRate,
      totalTokens: this.totalTokens,
    });
  }

  private sendBridge(msg: Record<string, unknown>) {
    if (this.bridgeWs?.readyState === WebSocket.OPEN) {
      this.bridgeWs.send(JSON.stringify(msg));
    }
  }

  private pushVlmConfig() {
    this.sendBridge({
      type: 'vlm_config',
      model: this.modelId,
      models: this.models,
    });
  }

  private liveStatus() {
    const info = this.hooks.getTaskInfo();
    const frame = this.hooks.getFrame();
    return {
      taskName: info.taskName,
      prompt: info.prompt,
      driftPolicy: this.driftPolicy,
      tableTopM: this.hooks.getTableTopM(),
      paused: !(frame?.playing ?? false),
      goalMet: frame?.result.success === true,
    };
  }

  private pushTaskState() {
    const status = this.liveStatus();
    this.taskName = status.taskName;
    this.taskPrompt = status.prompt;
    this.sendBridge({ type: 'task_state', ...status, customInstructions: this.customInstructions });
  }

  private reportFocus() {
    this.sendBridge({ type: 'focus' });
  }

  private applyControl(next: ControlSnapshot) {
    const external = externalAgentHolds();
    if (next.state === 'operator') this.takingOver = false;
    this.handingBack = false;
    setControl(next);
    if (externalAgentHolds()) this.term?.blur();
    this.hooks.onControl(next);
    if (external && !externalAgentHolds()) void this.startPi();
  }

  // The host sends no agent's call after it has confirmed the operator's control. What it still sends then are the
  // operator's own commands from Pi's terminal, such as `/pause`.
  private requireAgentCall(method: string) {
    if (method === 'status') return;
    const held = this.pendingHold || control().state === 'operator';
    if (this.takingOver || (held && AGENT_CALLS.has(method)))
      throw new Error('operator_holds_control: the operator took control of this tab');
  }

  // The host announces the agent only after the page is taken. The page locks itself as it accepts, so that
  // the operator's input and Pi's start do not interfere with the switch to the Agent workspace.
  private async takeForAgent(holder: ControlSnapshot['holder']) {
    const accepted: ControlSnapshot = { state: 'agent', holder, calls: 1, goalMet: false };
    try {
      await this.hooks.takeForAgent(() => this.applyControl(accepted));
    } catch (err) {
      if (control() === accepted) this.applyControl(FREE);
      throw err;
    }
  }

  private sendPtyInput(data: string) {
    if (this.ptyWs?.readyState === WebSocket.OPEN && this.ptyReady) {
      this.ptyWs.send(JSON.stringify({ type: 'input', data }));
      return;
    }
    this.pendingPtyInput.push(data);
  }

  private flushPendingPtyInput() {
    if (!this.ptyReady || this.ptyWs?.readyState !== WebSocket.OPEN) return;
    while (this.pendingPtyInput.length > 0) {
      const next = this.pendingPtyInput.shift()!;
      this.ptyWs.send(JSON.stringify({ type: 'input', data: next }));
    }
  }

  private async handleBridgeRpc(id: string, method: string, params: Record<string, unknown>) {
    this.rpcInFlight++;
    try {
      this.requireAgentCall(method);
      let result: unknown;
      if (method === 'status') {
        result = this.liveStatus();
      } else if (method === 'take') {
        await this.takeForAgent(params.holder as ControlSnapshot['holder']);
        result = { taken: true };
      } else if (method === 'observe') {
        const res = await this.runtime.observe(params as ObserveRequest);
        this.emitReceiptVision('observe', res);
        result = res;
      } else if (method === 'compile') {
        result = (await this.runtime.compile(params as unknown as CompileRequest)) as CompileReply;
      } else if (method === 'exec') {
        const request = {
          ...(params as unknown as ExecRequest),
          driftPolicy: (params.driftPolicy as DriftPolicy | undefined) ?? this.driftPolicy,
        };
        const res = await this.runtime.exec(request, () => this.hooks.play());
        this.emitReceiptVision('exec', res);
        if (res.goalMet) {
          this.goalMet = true;
          this.pushStatus();
        }
        result = res;
      } else if (method === 'control') {
        const res = await this.runtime.control(params as unknown as ControlRequest);
        this.emitReceiptVision('control', res);
        result = res;
      } else if (method === 'pause') {
        await this.runControl('pause');
        result = { paused: true };
      } else if (method === 'play') {
        await this.runControl('play');
        result = { paused: false };
      } else if (method === 'reset') {
        await this.runControl('reset');
        result = { reset: true, goalMet: false };
      } else if (method === 'home_both') {
        await this.runControl('home_both');
        result = { ok: true };
      } else if (method === 'stop_arms') {
        await this.runControl('stop_arms');
        result = { ok: true };
      } else if (method === 'set_policy') {
        await this.runControl('set_policy', params);
        result = { driftPolicy: this.driftPolicy };
      } else {
        throw new Error(`Unsupported teleop bridge method: ${method}`);
      }
      this.sendBridge({ type: 'rpc_res', id, ok: true, result });
    } catch (err) {
      this.sendBridge({
        type: 'rpc_res',
        id,
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      });
    } finally {
      this.rpcInFlight = Math.max(0, this.rpcInFlight - 1);
    }
  }

  private handleAgentEvent(ev: Record<string, unknown>) {
    if (ev.type === 'status') {
      this.running = Boolean(ev.running);
      if (typeof ev.turns === 'number') this.turns = ev.turns;
      if (typeof ev.toolCalls === 'number') this.toolCalls = ev.toolCalls;
      if (typeof ev.driftAborts === 'number') this.driftAborts = ev.driftAborts;
      if (typeof ev.goalMet === 'boolean') this.goalMet = ev.goalMet;
      if (typeof ev.cacheHitRate === 'number') this.cacheHitRate = ev.cacheHitRate;
      if (typeof ev.totalTokens === 'number') this.totalTokens = ev.totalTokens;
      this.pushStatus();
      return;
    }
    if (ev.type === 'model_select' && typeof ev.model === 'string' && ev.model.trim()) {
      this.modelId = ev.model.trim();
      this.hooks.onEndpointEdit?.({ model: this.modelId });
      this.pushStatus();
    }
  }

  /** Opens the bridge while the page loads, on a host whose `/mcp` drives the page. */
  async start() {
    window.addEventListener('focus', () => this.reportFocus());
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'visible') this.reportFocus();
    });
    window.addEventListener('pagehide', () => {
      this.pageHidden = true;
      clearTimeout(this.reconnectTimer);
    });
    // A page the browser kept and shows again has lost its bridge.
    window.addEventListener('pageshow', (event) => {
      this.pageHidden = false;
      if (event.persisted && !this.bridgeWs) this.reconnect();
    });
    await this.connectBridge('load');
  }

  // Keeps an open tab reachable for external agents when the host restarts.
  private reconnect() {
    if (!this.mcpServed || this.pageHidden) return;
    clearTimeout(this.reconnectTimer);
    this.reconnectTimer = setTimeout(() => void this.connectBridge('retry'), RECONNECT_MS);
  }

  // Opening the Agent workspace connects on every host, since Pi needs the bridge too.
  private async connectBridge(reason: 'load' | 'retry' | 'operator' = 'operator') {
    while (this.connecting) await this.connecting;
    if (this.bridgeWs) return;
    const attempt = this.openBridge(reason);
    this.connecting = attempt;
    try {
      await attempt;
    } finally {
      if (this.connecting === attempt) this.connecting = undefined;
    }
  }

  private async openBridge(reason: 'load' | 'retry' | 'operator') {
    try {
      const res = await fetch('/agent/config', { cache: 'no-store' });
      if (!res.ok) throw new Error(`Host agent service unavailable (HTTP ${res.status})`);
      const cfg = (await res.json()) as NonNullable<typeof this.agentHost>;
      this.agentHost = cfg;
      if (this.pageHidden || (reason !== 'operator' && !this.mcpServed)) return;
      if (!cfg.token) throw new Error('Host agent service sent no token');
      const wsProto = location.protocol === 'https:' ? 'wss:' : 'ws:';
      const bridgeUrl = `${wsProto}//${location.host}/agent/bridge?token=${encodeURIComponent(cfg.token)}`;
      const bridgeWs = new WebSocket(bridgeUrl);
      this.bridgeWs = bridgeWs;

      bridgeWs.onmessage = (event) => {
        if (typeof event.data !== 'string') return;
        let msg: Record<string, unknown>;
        try {
          msg = JSON.parse(event.data) as Record<string, unknown>;
        } catch {
          return;
        }
        if (msg.type === 'hello' && typeof msg.bridgeId === 'string') {
          // The host starts every bridge free. A hold from before it goes first.
          if (this.pendingHold || control().state === 'operator') this.sendBridge({ type: 'hold_agents' });
          this.pushVlmConfig();
          this.pushTaskState();
          this.bridgeId = msg.bridgeId;
          if (document.hasFocus()) this.reportFocus();
          this.hooks.onControl(control());
          void this.startPi();
          return;
        }
        if (msg.type === 'control_state') {
          const { state, holder, calls, goalMet } = msg as unknown as ControlSnapshot;
          this.pendingHold = false;
          this.applyControl({ state, holder, calls, goalMet });
          return;
        }
        if (msg.type === 'rpc_req' && typeof msg.id === 'string' && typeof msg.method === 'string') {
          void this.handleBridgeRpc(msg.id, msg.method, (msg.params as Record<string, unknown>) ?? {});
          return;
        }
        if (msg.type === 'agent_event' && msg.event && typeof msg.event === 'object') {
          this.handleAgentEvent(msg.event as Record<string, unknown>);
        }
      };

      bridgeWs.onclose = () => {
        if (this.bridgeWs === bridgeWs) this.bridgeWs = undefined;
        this.bridgeId = undefined;
        // Only the operator gives control back, and a lost bridge does not.
        const held =
          this.takingOver || this.pendingHold || (control().state === 'operator' && !this.handingBack);
        this.takingOver = false;
        this.pendingHold = false;
        this.applyControl(held ? { ...FREE, state: 'operator' } : FREE);
        this.connected = false;
        this.ptyReady = false;
        this.running = false;
        this.pushStatus();
        this.reconnect();
      };
    } catch (err) {
      this.reconnect();
      if (reason === 'retry') return;
      const msg = err instanceof Error ? err.message : String(err);
      if (!this.term) console.warn(`Could not connect to the agent host: ${msg}`);
      this.term?.write(
        `\r\n\x1b[38;2;180;35;24mCould not connect to local Pi agent host:\x1b[0m ${msg}\r\n` +
          `\x1b[38;2;115;115;115mStart Ymir locally with \`bun run dev\` or \`bun run sim serve\` to launch the sandboxed Pi TUI.\x1b[0m\r\n`,
      );
    }
  }

  // Pi runs while the operator has the Agent workspace open, and is not started for an external agent.
  private async startPi() {
    if (!this.active || externalAgentHolds()) return;
    await this.ensureTerminal();
    if (!this.active || externalAgentHolds() || !this.bridgeId || this.ptyWs) return;
    const { available, sandbox, token } = this.agentHost!;
    if (!available) {
      this.term?.write(
        `\r\n\x1b[38;2;180;35;24mSandboxed Pi agent is unavailable on this host (${sandbox ?? 'unsupported'}).\x1b[0m\r\n`,
      );
      return;
    }
    this.openPty(token!, this.bridgeId);
  }

  // An external agent's run goes on when Pi ends.
  private piEnded() {
    this.ptyReady = false;
    if (!externalAgentHolds()) this.running = false;
  }

  private openPty(token: string, bridgeId: string) {
    const cols = this.ptyColsFor(this.term?.cols ?? 80);
    const rows = this.term?.rows ?? 24;
    const wsProto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ptyUrl = `${wsProto}//${location.host}/agent/pty?token=${encodeURIComponent(token)}&bridge=${encodeURIComponent(bridgeId)}&cols=${cols}&rows=${rows}`;
    const ptyWs = new WebSocket(ptyUrl);
    ptyWs.binaryType = 'arraybuffer';
    this.ptyWs = ptyWs;

    ptyWs.onmessage = (event) => {
      if (event.data instanceof ArrayBuffer) {
        const text = this.decoder.decode(new Uint8Array(event.data), { stream: true });
        if (text) this.term?.write(text);
        return;
      }
      if (typeof event.data !== 'string') return;
      let msg: Record<string, unknown>;
      try {
        msg = JSON.parse(event.data) as Record<string, unknown>;
      } catch {
        this.term?.write(event.data);
        return;
      }
      if (msg.type === 'ready') {
        this.connected = true;
        this.ptyReady = true;
        this.sandboxKind = typeof msg.sandbox === 'string' ? msg.sandbox : undefined;
        this.workspaceDir = typeof msg.workspaceDir === 'string' ? msg.workspaceDir : undefined;
        this.pushStatus();
        this.flushPendingPtyInput();
      } else if (msg.type === 'exit') {
        this.piEnded();
        this.pushStatus();
        this.term?.write(
          `\r\n\x1b[38;2;115;115;115m[pi exited (${String(msg.code ?? 0)}) · click Restart to start a new sandboxed session]\x1b[0m\r\n`,
        );
      } else if (msg.type === 'error' && typeof msg.message === 'string') {
        this.term?.write(`\r\n\x1b[38;2;180;35;24m[sandbox error] ${msg.message}\x1b[0m\r\n`);
      }
    };

    ptyWs.onclose = () => {
      if (this.ptyWs === ptyWs) this.ptyWs = undefined;
      this.connected = false;
      this.piEnded();
      this.pushStatus();
    };
  }

  private async renderWristSnap(
    snap: RingSnapshot<BrowserRawExposure>,
    side: 'left' | 'right',
    nowSimS: number,
  ): Promise<{ mimeType: 'image/jpeg'; base64: string }> {
    const hand = snap.teleop[side];
    const rig = computeWristCamera({
      side,
      measured: hand.measured,
      measuredAxes: hand.measuredAxes,
    });
    const raw = this.hooks.wristExposure(rig.eye, rig.lookAt, rig.up, rig.fovDeg);
    const img = await decodeImage(raw.jpeg);
    const canvas = document.createElement('canvas');
    canvas.width = 448;
    canvas.height = 336;
    const ctx = canvas.getContext('2d')!;
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    const relS = snap.simTimeS - nowSimS;
    const relTag = Math.abs(relS) < 0.05 ? 'now' : `${relS.toFixed(1)}s`;
    const text = `WRIST-${side === 'left' ? 'L' : 'R'} t=${snap.simTimeS.toFixed(1)}s (${relTag})`;
    ctx.font = '600 12px ui-monospace, SFMono-Regular, Menlo, monospace';
    const tw = Math.ceil(ctx.measureText(text).width) + 14;
    ctx.fillStyle = 'rgba(15,23,42,0.82)';
    ctx.fillRect(6, 6, tw, 22);
    ctx.fillStyle = side === 'left' ? '#22d3ee' : '#fb923c';
    ctx.fillText(text, 13, 21);
    return {
      mimeType: 'image/jpeg',
      base64: canvas.toDataURL('image/jpeg', 0.85).split(',')[1],
    };
  }

  async capturePreview(camera: 'head' | 'left_wrist' | 'right_wrist' = 'head') {
    const frame = this.hooks.getFrame();
    const spec = this.hooks.getSpec();
    if (!frame?.teleop || !spec) return;
    const nowS = this.simTimeS();
    const snap: RingSnapshot<BrowserRawExposure> = {
      tick: frame.sample.tick,
      simTimeS: nowS,
      teleop: frame.teleop,
      goalMet: frame.result.success === true,
      raw: camera === 'head' ? this.hooks.headExposure() : undefined,
    };
    const img =
      camera === 'head'
        ? { mimeType: 'image/jpeg' as const, base64: await annotateSnap(snap, nowS, spec, { grid: true }) }
        : await this.renderWristSnap(snap, camera === 'left_wrist' ? 'left' : 'right', nowS);
    if (!img.base64) return;
    this.hasVision = true;
    this.hooks.onVisionFrames?.({
      source: 'preview',
      frames: [
        {
          index: 0,
          simTimeS: nowS,
          relS: 0,
          events: [],
          camera,
          mimeType: img.mimeType,
          base64: img.base64,
        },
      ],
    });
  }

  async activate() {
    this.active = true;
    if (!externalAgentHolds()) await this.ensureTerminal();
    this.syncConfig();
    await this.connectBridge();
    await this.startPi();
    requestAnimationFrame(() => {
      this.fitNow();
      this.focusTerminal();
      if (!this.hasVision) void this.capturePreview('head');
    });
  }

  deactivate() {
    this.active = false;
  }

  private ensureTerminal(): Promise<void> {
    return (this.mounted ??= this.mountTerminal());
  }

  private async mountTerminal() {
    ghosttyReady ??= initGhostty();
    await ghosttyReady;
    const term = new Terminal({
      fontSize: 12,
      fontFamily: 'ui-monospace, "SF Mono", Menlo, Monaco, Consolas, monospace',
      cursorBlink: true,
      cursorStyle: 'bar',
      scrollback: 5000,
      theme: {
        background: '#f8f9fa',
        foreground: '#171717',
        cursor: '#171717',
        selectionBackground: '#dce3ec',
        black: '#171717',
        red: '#b42318',
        green: '#17794a',
        yellow: '#8a5300',
        blue: '#1d4ed8',
        magenta: '#6d28d9',
        cyan: '#0e7490',
        white: '#656565',
      },
    });
    const fit = new FitAddon();
    term.loadAddon(fit);
    term.open(this.container);
    this.term = term;
    this.fit = fit;
    this.fitNow();
    term.onResize(({ cols, rows }) => {
      if (this.ptyWs?.readyState === WebSocket.OPEN) {
        this.ptyWs.send(JSON.stringify({ type: 'resize', cols: this.ptyColsFor(cols), rows }));
      }
    });
    term.onData((data) => {
      this.sendPtyInput(data);
    });
    this.container.addEventListener('pointerdown', () => this.focusTerminal());
    const ro = new ResizeObserver(() => {
      if (this.active) this.fitNow();
    });
    ro.observe(this.container);
    this.resizeObserver = ro;
    this.pushStatus();
  }

  syncConfig(overrides?: {
    model?: string;
    models?: ListedModel[];
    driftPolicy?: DriftPolicy;
    customInstructions?: string;
  }) {
    if (overrides?.model !== undefined && overrides.model.trim()) this.modelId = overrides.model.trim();
    if (overrides?.models !== undefined) this.models = overrides.models;
    if (overrides?.driftPolicy !== undefined) {
      this.driftPolicy = overrides.driftPolicy;
      this.runtime.driftPolicy = this.driftPolicy;
      localStorage.setItem(POLICY_STORAGE, this.driftPolicy);
    }
    if (overrides?.customInstructions !== undefined) {
      this.customInstructions = overrides.customInstructions;
      if (this.customInstructions.trim()) localStorage.setItem(CUSTOM_STORAGE, this.customInstructions);
      else localStorage.removeItem(CUSTOM_STORAGE);
    }
    this.pushVlmConfig();
    this.pushTaskState();
    this.pushStatus();
  }

  resetTimeline() {
    this.lastCaptureWallMs = 0;
    this.goalMet = false;
    this.runtime.resetTimeline();
    this.pushTaskState();
    this.pushStatus();
    if (this.active && !this.running) {
      requestAnimationFrame(() => void this.capturePreview('head'));
    }
  }

  restartSession() {
    this.turns = 0;
    this.toolCalls = 0;
    this.driftAborts = 0;
    this.goalMet = false;
    this.piEnded();
    this.cacheHitRate = 0;
    this.totalTokens = 0;
    this.pendingPtyInput = [];
    this.term?.write('\x1b[2J\x1b[H');
    if (this.ptyWs?.readyState === WebSocket.OPEN) {
      this.ptyWs.send(JSON.stringify({ type: 'restart' }));
    } else {
      void this.connectBridge().then(() => this.startPi());
    }
    this.pushStatus();
  }

  private interruptPi() {
    if (this.ptyWs?.readyState === WebSocket.OPEN) {
      this.ptyWs.send(JSON.stringify({ type: 'signal', signal: 'SIGINT' }));
    }
  }

  /** Stops the agent and both arms, and gives the operator control. */
  async takeOver() {
    const held = control().state === 'operator' && !this.handingBack;
    if (this.takingOver || held) return;
    this.tookOverAtMs = performance.now();
    if (control().holder?.kind === 'pi') this.interruptPi();
    this.takingOver = this.online;
    try {
      await this.runControl('stop_arms');
    } finally {
      this.sendBridge({ type: 'take_control' });
    }
  }

  private justTookOver(): boolean {
    return performance.now() - this.tookOverAtMs < HAND_BACK_GUARD_MS;
  }

  handBack() {
    if (this.justTookOver()) return;
    this.pendingHold = false;
    if (!this.online) return this.applyControl(FREE);
    this.handingBack = control().state === 'operator';
    this.sendBridge({ type: 'hand_back' });
  }

  holdAgents() {
    this.pendingHold = true;
    this.handingBack = false;
    this.sendBridge({ type: 'hold_agents' });
  }

  allowAgents() {
    if (this.justTookOver()) return;
    this.pendingHold = false;
    this.handingBack = control().state === 'operator';
    this.sendBridge({ type: 'allow_agents' });
  }

  sendCommand(text: string) {
    const cmd = text.trim();
    if (!cmd) return;
    if (cmd === '/stop') {
      this.interruptPi();
      void this.runControl('stop_arms');
      return;
    }
    if (cmd === '/clear') {
      this.restartSession();
      return;
    }
    if (cmd === '/reset') {
      void this.runControl('reset');
      this.restartSession();
      return;
    }
    if (cmd.startsWith('/policy ')) {
      const arg = cmd.slice(8).trim();
      if (arg === 'continue' || arg === 'abort') {
        this.syncConfig({ driftPolicy: arg });
      }
      return;
    }
    // Forward interactive commands (e.g. `/run`) directly into the Pi TUI editor.
    this.sendPtyInput(`${cmd}\r`);
  }

  onFrame(frame: Frame) {
    if (!this.active || !frame.teleop || !this.hooks.getSpec()) return;
    const nowWall = performance.now();
    const activelyObserving = this.running || this.rpcInFlight > 0 || control().state === 'agent';
    const shouldCapture = activelyObserving && nowWall - this.lastCaptureWallMs >= 180;
    const eventFired = this.runtime.recordSnapshot({ captureRaw: shouldCapture });
    if (activelyObserving && eventFired && !shouldCapture) {
      this.runtime.recordSnapshot({ captureRaw: true });
    }
  }

  private simTimeS(): number {
    const f = this.hooks.getFrame();
    const hz = this.hooks.getSpec()?.physicsHz ?? 600;
    return f ? f.sample.tick / hz : 0;
  }

  private async waitSim(seconds: number, stopCheck?: () => boolean) {
    const target = this.simTimeS() + Math.max(0, seconds);
    const deadline = performance.now() + Math.max(400, seconds * 2500 + 800);
    while (this.simTimeS() < target && performance.now() < deadline) {
      if (stopCheck?.()) break;
      await new Promise((r) => setTimeout(r, 30));
    }
  }

  private async runControl(action: string, extra?: Record<string, unknown>) {
    if (action === 'ensure_playing' || action === 'play') {
      await this.hooks.play();
    } else if (action === 'pause') {
      await this.hooks.pause();
    } else if (action === 'reset') {
      await this.hooks.reset();
      this.resetTimeline();
    } else if (action === 'stop_arms') {
      await this.hooks.sendTeleop({ type: 'stop', side: 'both' }, false);
    } else if (action === 'home_both') {
      await this.hooks.sendTeleop({ type: 'home', side: 'both' }, true);
    } else if (action === 'set_policy' && (extra?.driftPolicy === 'continue' || extra?.driftPolicy === 'abort')) {
      this.syncConfig({ driftPolicy: extra.driftPolicy });
    }
    this.pushTaskState();
  }
}
