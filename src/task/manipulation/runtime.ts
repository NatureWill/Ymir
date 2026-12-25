import type { Vec3 } from '../../sim/contract';
import { InputError } from '../../sim/contract';
import type { CompiledProgram } from '../../ir/compiler';
import { evalIRCode, type EvalStateView, type SkillRegistry } from '../../ir/eval';
import { readManipulationIR, type Diagnostic, type ExecutionReceipt, type ManipulationIR } from '../../ir/schema';
import {
  compactHand,
  critical as CRITICAL_EVENTS,
  handEvents,
  priority as EVENT_PRIORITY,
  validateObservation,
  type EventType,
} from '../../agent/teleop-action';
import type { OperationStatus } from './operations';
import type { SpeedProfile, TeleopSide, TeleopState, TeleopTargetSide } from './action';
import { isExecutionTerminal } from './kernel';

export type DriftPolicy = 'continue' | 'abort';
export type TeleopEventType = EventType;

export interface TeleopEvent {
  tick: number;
  simTimeS: number;
  side: TeleopSide | 'task';
  type: TeleopEventType;
  detail?: string;
  critical: boolean;
}

export interface SampledFrame {
  index: number;
  tick: number;
  simTimeS: number;
  relS: number;
  camera?: 'head' | 'left_wrist' | 'right_wrist';
  events: string[];
  mimeType: 'image/png' | 'image/jpeg';
  base64: string;
}

export interface ObserveRequest {
  windowS?: number;
  frames?: number;
  waitS?: number;
  crop?: [number, number, number, number];
  grid?: boolean;
  wrist?: 'left' | 'right' | 'both';
  probePixels?: [number, number][];
  probeHeightM?: number;
}

export interface CompileRequest {
  program?: ManipulationIR;
  code?: string;
}

export interface CompileReply {
  ok: boolean;
  sides: TeleopSide[];
  estimatedDurationS: number;
  diagnostics: Diagnostic[];
  resolvedCenters: Record<string, Vec3>;
  definedSkills?: string[];
  availableSkills?: string[];
  compiledProgram?: ManipulationIR;
}

export interface ExecRequest {
  program?: ManipulationIR;
  code?: string;
  wait?: 'done' | number;
  maxWaitS?: number;
  frames?: number;
  grid?: boolean;
  crop?: [number, number, number, number];
  wrist?: 'left' | 'right' | 'both';
  driftPolicy?: DriftPolicy;
}

export interface ControlRequest {
  action: 'stop' | 'home';
  side?: TeleopTargetSide;
  profile?: SpeedProfile;
  wait?: 'done' | number;
  maxWaitS?: number;
  frames?: number;
  grid?: boolean;
}

export type CompactHandStatus = ReturnType<typeof compactHand>;

export interface RuntimeReceipt {
  execution?: ExecutionReceipt;
  operation?: OperationStatus;
  diagnostics?: Diagnostic[];
  definedSkills?: string[];
  availableSkills?: string[];
  simTimeS: number;
  wallElapsedS: number;
  thinkElapsedS: number;
  executed: boolean;
  abortedByDrift: boolean;
  driftPolicy: DriftPolicy;
  resolvedCenter?: Vec3;
  resolvedCenters?: Record<string, Vec3>;
  probedCenters?: Record<string, Vec3>;
  goalMet: boolean;
  paused: boolean;
  eventsWhileThinking: TeleopEvent[];
  eventsDuringAction: TeleopEvent[];
  left: CompactHandStatus;
  right: CompactHandStatus;
  framesMeta: { index: number; tick: number; simTimeS: number; relS: number; camera?: 'head' | 'left_wrist' | 'right_wrist'; events: string[] }[];
  frames: SampledFrame[];
}

export interface RuntimeMetrics {
  taskName: string;
  prompt: string;
  seed: number;
  driftPolicy: DriftPolicy;
  timeScale: number;
  startedAtMs: number;
  wallElapsedS: number;
  simTimeS: number;
  goalMet: boolean;
  goalMetAtS?: number;
  observeCalls: number;
  actionCalls: number;
  compileCalls: number;
  framesReturned: number;
  driftAborts: number;
  eventsWhileThinkingCount: number;
  totalEvents: number;
}

export interface RingSnapshot<TRaw = unknown> {
  tick: number;
  simTimeS: number;
  teleop: TeleopState;
  goalMet: boolean;
  raw?: TRaw;
}

export interface RuntimeAdapter<TRaw = unknown> {
  taskName(): string;
  prompt(): string;
  seed(): number;
  timeScale(): number;
  tableTopM(): number;
  simTimeS(): number;
  tick(): number;
  isPaused(): boolean;
  isGoalMet(): boolean;
  readState(): TeleopState;
  captureRaw(): TRaw | undefined;
  renderFrame(
    snap: RingSnapshot<TRaw>,
    nowSimS: number,
    opts: { grid?: boolean; crop?: [number, number, number, number]; events?: string[] },
  ): Promise<{ mimeType: 'image/png' | 'image/jpeg'; base64: string }>;
  renderWristFrame?: (
    snap: RingSnapshot<TRaw>,
    side: TeleopSide,
    nowSimS: number,
  ) => Promise<{ mimeType: 'image/png' | 'image/jpeg'; base64: string }>;
  compile(ir: ManipulationIR): Promise<CompiledProgram>;
  // `resume` starts a paused simulation. The adapter calls it once the program may run.
  submitIR(
    ir: ManipulationIR,
    resume?: () => Promise<void>,
  ): Promise<{ id: number; compiled: CompiledProgram; state: TeleopState }>;
  projectPixel?: (u: number, v: number, heightAboveTableM: number) => Vec3 | undefined;
  readExecution(id: number): ExecutionReceipt | undefined;
  waitSim(seconds: number, stopCheck?: () => boolean): Promise<void>;
  ensureReady?: () => Promise<void>;
}

const round3 = (n: number) => Math.round(n * 1000) / 1000;

// Platform-agnostic real-time manipulation runtime shared by headless Bun daemon and Browser Workbench.
export class TeleopRuntime<TRaw = unknown> {
  driftPolicy: DriftPolicy;
  private readonly ringMax: number;
  private readonly ring: RingSnapshot<TRaw>[] = [];
  private readonly events: TeleopEvent[] = [];
  private readonly skills: SkillRegistry = new Map();
  private startedAtMs = performance.now();
  private lastSeenSimTimeS = 0;
  private prevState?: TeleopState;
  private prevGoalMet = false;
  private goalMetEmittedAtS?: number;
  private goalLostAtS?: number;
  private goalMetAtS?: number;
  private observeCalls = 0;
  private actionCalls = 0;
  private compileCalls = 0;
  private framesReturned = 0;
  private driftAborts = 0;
  private eventsWhileThinkingCount = 0;

  constructor(
    private readonly adapter: RuntimeAdapter<TRaw>,
    opts?: { driftPolicy?: DriftPolicy; ringMax?: number },
  ) {
    this.driftPolicy = opts?.driftPolicy ?? 'continue';
    this.ringMax = opts?.ringMax ?? 300;
    this.lastSeenSimTimeS = adapter.simTimeS();
  }

  resetTimeline() {
    this.ring.length = 0;
    this.events.length = 0;
    this.prevState = undefined;
    this.prevGoalMet = false;
    this.goalMetEmittedAtS = undefined;
    this.goalLostAtS = undefined;
    this.goalMetAtS = undefined;
    this.startedAtMs = performance.now();
    this.lastSeenSimTimeS = this.adapter.simTimeS();
  }

  get wallElapsedS(): number {
    return (performance.now() - this.startedAtMs) / 1000;
  }

  // Record a control-rate snapshot & detect discrete state transitions for event-pinned sampling.
  recordSnapshot(opts?: { captureRaw?: boolean }): boolean {
    const tick = this.adapter.tick();
    const simTimeS = this.adapter.simTimeS();
    const teleop = this.adapter.readState();
    const goalMet = this.adapter.isGoalMet();
    let fired = false;

    if (this.prevState) {
      for (const side of ['left', 'right'] as const) {
        handEvents(this.prevState[side], teleop[side], (type, detail) => {
          if (this.pushEvent(tick, simTimeS, side, type, detail)) fired = true;
        });
      }
    }
    if (this.prevGoalMet && !goalMet) {
      this.goalLostAtS = simTimeS;
    }
    if (!this.prevGoalMet && goalMet) {
      this.goalMetAtS ??= simTimeS;
      const sustainedLoss =
        this.goalMetEmittedAtS === undefined ||
        (this.goalLostAtS !== undefined && simTimeS - this.goalLostAtS >= 0.5 && simTimeS - this.goalMetEmittedAtS >= 1.0);
      if (sustainedLoss && this.pushEvent(tick, simTimeS, 'task', 'goal_met')) {
        this.goalMetEmittedAtS = simTimeS;
        fired = true;
      }
    }

    this.prevState = teleop;
    this.prevGoalMet = goalMet;

    if (opts?.captureRaw !== false) {
      const entry: RingSnapshot<TRaw> = {
        tick,
        simTimeS,
        teleop,
        goalMet,
        raw: this.adapter.captureRaw(),
      };
      this.ring.push(entry);
      if (this.ring.length > this.ringMax) this.ring.shift();
    }
    return fired;
  }

  backfillLatestRaw() {
    const latest = this.ring[this.ring.length - 1];
    if (latest && latest.raw === undefined) {
      latest.raw = this.adapter.captureRaw();
    }
  }

  latestSnapshot(): RingSnapshot<TRaw> | undefined {
    return this.ring[this.ring.length - 1];
  }

  private pushEvent(
    tick: number,
    simTimeS: number,
    side: TeleopSide | 'task',
    type: TeleopEventType,
    detail?: string,
  ): boolean {
    const last = this.events[this.events.length - 1];
    if (last && last.side === side && last.type === type && simTimeS - last.simTimeS < 0.08) return false;
    this.events.push({
      tick,
      simTimeS: round3(simTimeS),
      side,
      type,
      ...(detail !== undefined && { detail }),
      critical: CRITICAL_EVENTS.has(type),
    });
    if (this.events.length > 500) this.events.shift();
    return true;
  }

  // Event-pinned keyframe selection across [fromS, toS] returning up to `count` entries in chronological order.
  selectEntries(fromS: number, toS: number, count: number): RingSnapshot<TRaw>[] {
    const n = Math.max(1, Math.min(8, Math.round(count)));
    if (this.ring.length === 0) this.recordSnapshot({ captureRaw: true });
    if (this.ring.length === 0) return [];
    const latest = this.ring[this.ring.length - 1];
    if (n === 1) return [latest];

    const windowEntries = this.ring.filter((e) => e.simTimeS >= fromS - 0.05 && e.simTimeS <= toS + 0.05);
    if (windowEntries.length <= 1) return [latest];
    if (windowEntries.length <= n) return windowEntries;

    const chosen = new Map<number, RingSnapshot<TRaw>>();
    chosen.set(latest.tick, latest);
    const maxPinned = Math.min(n - 2, 2);
    if (maxPinned > 0) {
      const winEvents = this.events
        .filter((ev) => ev.simTimeS >= fromS - 0.05 && ev.simTimeS <= toS + 0.05)
        .sort((a, b) => EVENT_PRIORITY[b.type] - EVENT_PRIORITY[a.type] || b.simTimeS - a.simTimeS);
      for (const ev of winEvents) {
        if (chosen.size >= 1 + maxPinned) break;
        const nearest = windowEntries.reduce((best, cur) =>
          Math.abs(cur.tick - ev.tick) < Math.abs(best.tick - ev.tick) ? cur : best,
        );
        const tooClose = [...chosen.values()].some((c) => Math.abs(c.simTimeS - nearest.simTimeS) < 0.08);
        if (!tooClose) chosen.set(nearest.tick, nearest);
      }
    }
    const remaining = n - chosen.size;
    for (let i = 0; i < remaining; i++) {
      const frac = remaining === 1 ? 0 : i / remaining;
      const idx = Math.min(windowEntries.length - 1, Math.floor(frac * (windowEntries.length - 1)));
      const candidate = windowEntries[idx];
      if (!chosen.has(candidate.tick)) {
        chosen.set(candidate.tick, candidate);
      } else {
        for (let offset = 1; offset < windowEntries.length; offset++) {
          const hi = windowEntries[idx + offset];
          if (hi && !chosen.has(hi.tick)) {
            chosen.set(hi.tick, hi);
            break;
          }
          const lo = windowEntries[idx - offset];
          if (lo && !chosen.has(lo.tick)) {
            chosen.set(lo.tick, lo);
            break;
          }
        }
      }
    }
    return [...chosen.values()].sort((a, b) => a.tick - b.tick);
  }

  private async buildFrames(
    fromS: number,
    toS: number,
    count: number,
    opts: { grid?: boolean; crop?: [number, number, number, number] },
  ): Promise<SampledFrame[]> {
    // Capture a fresh snapshot right at `now` so the latest frame is always exact.
    this.recordSnapshot({ captureRaw: true });
    const entries = this.selectEntries(fromS, toS, count);
    const out: SampledFrame[] = [];
    for (let i = 0; i < entries.length; i++) {
      const entry = entries[i];
      const nearEvents = this.events
        .filter((ev) => Math.abs(ev.simTimeS - entry.simTimeS) <= 0.09)
        .map((ev) => (ev.side === 'task' ? ev.type : `${ev.side}:${ev.type}`));
      const rendered = await this.adapter.renderFrame(entry, toS, {
        grid: opts.grid,
        crop: opts.crop,
        events: nearEvents,
      });
      out.push({
        index: i,
        tick: entry.tick,
        simTimeS: round3(entry.simTimeS),
        relS: round3(entry.simTimeS - toS),
        camera: 'head',
        events: nearEvents,
        mimeType: rendered.mimeType,
        base64: rendered.base64,
      });
    }
    this.framesReturned += out.length;
    return out;
  }

  private async appendWristFrames(
    frames: SampledFrame[],
    wrist: 'left' | 'right' | 'both' | undefined,
    nowS: number,
  ): Promise<void> {
    if (!wrist || !this.adapter.renderWristFrame) return;
    const latest = this.latestSnapshot();
    if (!latest) return;
    const sides: TeleopSide[] = wrist === 'both' ? ['left', 'right'] : [wrist];
    for (const side of sides) {
      const rendered = await this.adapter.renderWristFrame(latest, side, nowS);
      if (!rendered.base64) continue;
      frames.push({
        index: frames.length,
        tick: latest.tick,
        simTimeS: round3(latest.simTimeS),
        relS: 0,
        camera: side === 'left' ? 'left_wrist' : 'right_wrist',
        events: [],
        mimeType: rendered.mimeType,
        base64: rendered.base64,
      });
      this.framesReturned++;
    }
  }

  async observe(req: ObserveRequest = {}): Promise<RuntimeReceipt> {
    validateObservation(req);
    await this.adapter.ensureReady?.();
    this.observeCalls++;
    const thinkStartS = this.lastSeenSimTimeS;
    const beforeWaitS = this.adapter.simTimeS();
    const thinkElapsedS = round3(Math.max(0, beforeWaitS - thinkStartS));
    const eventsWhileThinking = this.events.filter(
      (ev) => ev.simTimeS > thinkStartS + 1e-4 && ev.simTimeS <= beforeWaitS + 1e-4,
    );
    this.eventsWhileThinkingCount += eventsWhileThinking.length;

    const waitS = req.waitS !== undefined ? Math.max(0, Math.min(8, req.waitS)) : 0;
    if (waitS > 0) await this.adapter.waitSim(waitS);

    // Flush current tick state & events before settling `nowS` so no terminal event leaks into the next turn.
    this.recordSnapshot({ captureRaw: true });
    const nowS = this.adapter.simTimeS();
    const fromS = req.windowS !== undefined ? Math.max(0, nowS - Math.max(0, req.windowS)) : thinkStartS;
    const frameCount = req.frames ?? (waitS > 0.2 ? 3 : 1);
    const frames = await this.buildFrames(fromS, nowS, frameCount, { grid: req.grid, crop: req.crop });
    await this.appendWristFrames(frames, req.wrist, nowS);
    const eventsDuringAction = this.events.filter(
      (ev) => ev.simTimeS > beforeWaitS + 1e-4 && ev.simTimeS <= nowS + 1e-4,
    );
    // Advance watermark past any physics ticks that ran while rendering PNG frames.
    this.recordSnapshot({ captureRaw: false });
    this.lastSeenSimTimeS = this.adapter.simTimeS();

    const probedCenters: Record<string, Vec3> = {};
    if (req.probePixels?.length && this.adapter.projectPixel) {
      const h = req.probeHeightM ?? 0;
      for (const [u, v] of req.probePixels) {
        const hit = this.adapter.projectPixel(u, v, h);
        if (hit) probedCenters[`${Math.round(u)},${Math.round(v)}`] = [round3(hit[0]), round3(hit[1]), round3(hit[2])];
      }
    }

    const state = this.adapter.readState();
    const tableTopM = this.adapter.tableTopM();
    return {
      simTimeS: round3(nowS),
      wallElapsedS: round3(this.wallElapsedS),
      thinkElapsedS,
      executed: true,
      abortedByDrift: false,
      driftPolicy: this.driftPolicy,
      execution: state.execution,
      operation: state.latest,
      ...(Object.keys(probedCenters).length > 0 && { probedCenters }),
      goalMet: this.adapter.isGoalMet(),
      paused: this.adapter.isPaused(),
      eventsWhileThinking,
      eventsDuringAction,
      left: compactHand(state.left, tableTopM),
      right: compactHand(state.right, tableTopM),
      framesMeta: frames.map(({ index, tick, simTimeS, relS, camera, events }) => ({
        index,
        tick,
        simTimeS,
        relS,
        ...(camera && { camera }),
        events,
      })),
      frames,
    };
  }

  private evalStateView(): EvalStateView {
    const st = this.adapter.readState();
    const handView = (h: TeleopState['left']) => ({
      measured: [...h.measured] as [number, number, number],
      target: [...h.target] as [number, number, number],
      palmDir: [round3(-h.measuredAxes[2][0]), round3(-h.measuredAxes[2][1]), round3(-h.measuredAxes[2][2])] as [number, number, number],
      jawDir: [round3(h.measuredAxes[0][0]), round3(h.measuredAxes[0][1]), round3(h.measuredAxes[0][2])] as [number, number, number],
      apertureM: h.apertureM,
      closure: h.closure,
      mode: h.mode,
      held: h.held,
      contact: h.contact,
      freshContacts: [...h.freshContacts],
      digitRoles: [...h.digitRoles],
      fingersDeg: [...h.measuredFingersDeg],
    });
    return {
      simTimeS: round3(this.adapter.simTimeS()),
      tableTopM: this.adapter.tableTopM(),
      goalMet: this.adapter.isGoalMet(),
      left: handView(st.left),
      right: handView(st.right),
    };
  }

  private resolveIR(req: { program?: ManipulationIR; code?: string }): {
    ir: ManipulationIR;
    definedSkills: string[];
  } {
    if (req.code !== undefined && req.program !== undefined) {
      throw new InputError('/program', 'Provide either program JSON or code, not both');
    }
    if (req.code !== undefined) {
      const evaluated = evalIRCode(req.code, this.evalStateView(), this.skills);
      return { ir: evaluated.program, definedSkills: evaluated.definedSkills };
    }
    if (req.program !== undefined) {
      return { ir: readManipulationIR(req.program), definedSkills: [] };
    }
    throw new InputError('/program', 'Provide either program (ymir-ir@1 JSON) or code (JS returning IR)');
  }

  async compile(req: CompileRequest): Promise<CompileReply> {
    await this.adapter.ensureReady?.();
    this.compileCalls++;
    let ir: ManipulationIR;
    let definedSkills: string[] = [];
    try {
      const resolved = this.resolveIR(req);
      ir = resolved.ir;
      definedSkills = resolved.definedSkills;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return {
        ok: false,
        sides: [],
        estimatedDurationS: 0,
        diagnostics: [{ severity: 'error', code: req.code !== undefined ? 'E_CODE' : 'E_SCHEMA', message: msg }],
        resolvedCenters: {},
        ...(this.skills.size > 0 && { availableSkills: [...this.skills.keys()] }),
      };
    }
    const compiled = await this.adapter.compile(ir);
    return {
      ok: compiled.ok,
      sides: compiled.sides,
      estimatedDurationS: compiled.estimatedDurationS,
      diagnostics: compiled.diagnostics,
      resolvedCenters: compiled.resolvedCenters,
      ...(definedSkills.length > 0 && { definedSkills }),
      ...(this.skills.size > 0 && { availableSkills: [...this.skills.keys()] }),
      ...(req.code !== undefined && { compiledProgram: ir }),
    };
  }

  async exec(req: ExecRequest, resume?: () => Promise<void>): Promise<RuntimeReceipt> {
    await this.adapter.ensureReady?.();
    const { ir, definedSkills } = this.resolveIR(req);
    validateObservation({ frames: req.frames, grid: req.grid, crop: req.crop });
    if (req.driftPolicy !== undefined && req.driftPolicy !== 'abort' && req.driftPolicy !== 'continue') {
      throw new InputError('/driftPolicy', 'Expected abort or continue');
    }
    if (
      req.wait !== undefined &&
      req.wait !== 'done' &&
      (typeof req.wait !== 'number' || !Number.isFinite(req.wait) || req.wait < 0 || req.wait > 15)
    ) {
      throw new InputError('/wait', 'Expected done or 0 to 15 simulation seconds');
    }

    this.actionCalls++;
    const policy = req.driftPolicy ?? this.driftPolicy;
    const thinkStartS = this.lastSeenSimTimeS;
    const actionStartS = this.adapter.simTimeS();
    const thinkElapsedS = round3(Math.max(0, actionStartS - thinkStartS));
    const eventsWhileThinking = this.events.filter(
      (ev) => ev.simTimeS > thinkStartS + 1e-4 && ev.simTimeS <= actionStartS + 1e-4,
    );
    this.eventsWhileThinkingCount += eventsWhileThinking.length;

    const isEmergency = ir.modes[ir.entry]?.law?.kind === 'stop';
    const hasCriticalDrift = eventsWhileThinking.some((ev) => ev.critical);
    if (policy === 'abort' && hasCriticalDrift && !isEmergency) {
      this.driftAborts++;
      const frameCount = Math.max(2, req.frames ?? 2);
      const frames = await this.buildFrames(thinkStartS, actionStartS, frameCount, {
        grid: req.grid,
        crop: req.crop,
      });
      this.lastSeenSimTimeS = actionStartS;
      const state = this.adapter.readState();
      const tableTopM = this.adapter.tableTopM();
      return {
        simTimeS: round3(actionStartS),
        wallElapsedS: round3(this.wallElapsedS),
        thinkElapsedS,
        executed: false,
        abortedByDrift: true,
        driftPolicy: policy,
        goalMet: this.adapter.isGoalMet(),
        paused: this.adapter.isPaused(),
        eventsWhileThinking,
        eventsDuringAction: [],
        left: compactHand(state.left, tableTopM),
        right: compactHand(state.right, tableTopM),
        framesMeta: frames.map(({ index, tick, simTimeS, relS, camera, events }) => ({
        index,
        tick,
        simTimeS,
        relS,
        ...(camera && { camera }),
        events,
      })),
        frames,
      };
    }

    const { id, compiled } = await this.adapter.submitIR(ir, resume);
    const wait = req.wait ?? 'done';
    const maxWait = Number(req.maxWaitS ?? Math.max(10, compiled.estimatedDurationS + 4));
    if (compiled.ok) {
      if (typeof wait === 'number') {
        if (wait > 0) await this.adapter.waitSim(Math.min(wait, maxWait));
      } else {
        await this.adapter.waitSim(maxWait, () => {
          const ex = this.adapter.readExecution(id);
          return !ex || isExecutionTerminal(ex);
        });
      }
    }

    // Flush terminal state/events (timeout, collision, reached, goal_met) BEFORE settling nowS
    // so they belong strictly to `eventsDuringAction` and never leak into the next turn's `eventsWhileThinking`.
    this.recordSnapshot({ captureRaw: true });
    const execution = this.adapter.readExecution(id);
    const nowS = this.adapter.simTimeS();
    const eventsDuringAction = this.events.filter(
      (ev) => ev.simTimeS > actionStartS + 1e-4 && ev.simTimeS <= nowS + 1e-4,
    );
    const defaultFrames =
      wait === 0 ? 1 : eventsDuringAction.some((e) => e.critical || e.type === 'contact') ? 2 : 1;
    const frameCount = req.frames ?? defaultFrames;
    const frames = await this.buildFrames(thinkStartS, nowS, frameCount, {
      grid: req.grid,
      crop: req.crop,
    });
    await this.appendWristFrames(frames, req.wrist, nowS);
    // Advance watermark past any physics ticks that ran during frame encoding so terminal events never leak.
    this.recordSnapshot({ captureRaw: false });
    this.lastSeenSimTimeS = this.adapter.simTimeS();

    const state = this.adapter.readState();
    const tableTopM = this.adapter.tableTopM();
    const firstCenter = Object.values(compiled.resolvedCenters)[0];
    return {
      simTimeS: round3(nowS),
      wallElapsedS: round3(this.wallElapsedS),
      thinkElapsedS,
      executed: compiled.ok && execution?.status !== 'rejected',
      execution: execution ? structuredClone(execution) : undefined,
      diagnostics: compiled.diagnostics,
      ...(definedSkills.length > 0 && { definedSkills }),
      ...(this.skills.size > 0 && { availableSkills: [...this.skills.keys()] }),
      abortedByDrift: false,
      driftPolicy: policy,
      ...(firstCenter && { resolvedCenter: firstCenter }),
      ...(Object.keys(compiled.resolvedCenters).length > 0 && { resolvedCenters: compiled.resolvedCenters }),
      goalMet: this.adapter.isGoalMet(),
      paused: this.adapter.isPaused(),
      eventsWhileThinking,
      eventsDuringAction,
      left: compactHand(state.left, tableTopM),
      right: compactHand(state.right, tableTopM),
      framesMeta: frames.map(({ index, tick, simTimeS, relS, camera, events }) => ({
        index,
        tick,
        simTimeS,
        relS,
        ...(camera && { camera }),
        events,
      })),
      frames,
    };
  }

  async control(req: ControlRequest): Promise<RuntimeReceipt> {
    const side = req.side ?? 'both';
    const ir: ManipulationIR =
      req.action === 'stop'
        ? {
            format: 'ymir-ir@1',
            name: 'control:stop',
            replace: true,
            entry: 'stop',
            modes: { stop: { law: { kind: 'stop', side } } },
          }
        : {
            format: 'ymir-ir@1',
            name: 'control:home',
            replace: true,
            entry: 'home',
            modes: {
              home: {
                law: {
                  kind: 'home',
                  side,
                  ...(req.profile && { profile: req.profile }),
                },
                on: [{ when: { kind: 'reached' }, to: { done: true } }],
              },
            },
          };
    return this.exec({
      program: ir,
      wait: req.wait ?? 'done',
      maxWaitS: req.maxWaitS,
      frames: req.frames ?? 1,
      grid: req.grid,
    });
  }

  metrics(): RuntimeMetrics {
    return {
      taskName: this.adapter.taskName(),
      prompt: this.adapter.prompt(),
      seed: this.adapter.seed(),
      driftPolicy: this.driftPolicy,
      timeScale: this.adapter.timeScale(),
      startedAtMs: this.startedAtMs,
      wallElapsedS: round3(this.wallElapsedS),
      simTimeS: round3(this.adapter.simTimeS()),
      goalMet: this.adapter.isGoalMet(),
      ...(this.goalMetAtS !== undefined && { goalMetAtS: round3(this.goalMetAtS) }),
      observeCalls: this.observeCalls,
      actionCalls: this.actionCalls,
      compileCalls: this.compileCalls,
      framesReturned: this.framesReturned,
      driftAborts: this.driftAborts,
      eventsWhileThinkingCount: this.eventsWhileThinkingCount,
      totalEvents: this.events.length,
    };
  }

  recentEvents(limit = 20): TeleopEvent[] {
    return this.events.slice(-limit);
  }
}
