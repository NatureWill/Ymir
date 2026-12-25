import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import {
  hostHeaderValidationResponse,
  localhostAllowedHostnames,
  localhostAllowedOrigins,
  originValidationResponse,
} from '@modelcontextprotocol/server';
import packageJson from '../../package.json';
import { Lease, withLease } from '../agent/lease';
import { createMcpHandler, type AgentBackend } from '../agent/mcp';
import { skillUrl } from '../agent/skill';
import {
  agentAction,
  compactHand,
  waitForOperation,
  type EventType,
} from '../agent/teleop-action';
import { lowerLegacyIntent } from '../ir/lower-legacy';
import type { CompiledProgram } from '../ir/compiler';
import { ManipulationIRSchema, type ManipulationIR } from '../ir/schema';
import type { Physics } from '../physics/mujoco';
import { InputError, isObject, manipulationPolicy, type Vec3 } from '../sim/contract';
import type { Episode } from '../sim/episode';
import { openEpisode } from '../task/open';
import { robotOf, type Task } from '../task/task';
import type { OperationStatus } from '../task/manipulation/operations';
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
  type RuntimeMetrics,
  type RuntimeReceipt,
  type SampledFrame,
  type TeleopEvent,
} from '../task/manipulation/runtime';
import {
  type ApproachMode,
  type GripForce,
  type GripMode,
  type ManipulationIntent,
  type MotionFrame,
  type Precision,
  type SpeedProfile,
  type StopCondition,
  type TeleopController,
  type TeleopSide,
  type TeleopTargetSide,
} from '../task/teleop';
import { poses, readGeometry, readVisuals } from '../web/geometry';
import { skillResponse } from './agent-host';
import { openHeadlessWorkbench, type HeadlessWorkbench } from './browser';
import { dist } from './build';
import { workcellDir } from './local';
import { serve } from './serve';
import {
  annotateHeadPng,
  headPoseFromLayout,
  raycastHeadPixel,
  type CameraIntrinsics,
  type HeadCameraPose,
  type HudMarker,
} from './teleop-hud';

export type {
  CompileReply,
  CompileRequest,
  ControlRequest,
  DriftPolicy,
  ExecRequest,
  ObserveRequest,
  RuntimeMetrics as TeleopSessionMetrics,
  RuntimeReceipt as TeleopReceipt,
  SampledFrame,
  TeleopEvent,
};
export type TeleopEventType = EventType;
export type CompactHandStatus = ReturnType<typeof compactHand>;

export interface DaemonActionRequest extends Precision, Pick<ManipulationIntent, 'replace' | 'timeoutS'> {
  tool: 'move' | 'nudge' | 'orient' | 'grasp' | 'stop_or_home';
  side?: TeleopTargetSide;
  center?: Vec3;
  pixel?: [number, number];
  heightAboveTableM?: number;
  motion?: 'arc' | 'direct';
  deltaM?: Vec3;
  frame?: MotionFrame;
  deltaYawDeg?: number;
  deltaPitchDeg?: number;
  deltaRollDeg?: number;
  approach?: ApproachMode;
  yawDeg?: number;
  pitchDeg?: number;
  rollDeg?: number;
  pivotOffsetM?: number;
  closure?: number;
  mode?: GripMode;
  force?: GripForce;
  retractM?: number;
  action?: 'stop' | 'home';
  profile?: SpeedProfile;
  speed?: number;
  until?: StopCondition;
  stopOnSlip?: boolean;
  guardReach?: boolean;
  guardCollision?: boolean;
  guardStall?: boolean;
  coupled?: boolean;
  wait?: 'done' | number;
  maxWaitS?: number;
  frames?: number;
  grid?: boolean;
  crop?: [number, number, number, number];
  driftPolicy?: DriftPolicy;
}

export interface TeleopSessionOptions {
  task: Task;
  taskName: string;
  seed: number;
  driftPolicy?: DriftPolicy;
  timeScale?: number;
  realtime?: boolean;
  render?: boolean;
  renderWidth?: number;
  renderHeight?: number;
  renderSamples?: number;
  ringSeconds?: number;
}

interface RawPoseSnapshot {
  poses: Float64Array;
  head: Float64Array;
}

interface ThreeRendererState {
  workbench: HeadlessWorkbench;
  intrinsics: CameraIntrinsics;
  width: number;
  height: number;
}

// Thin Bun + headless Three.js adapter around the platform-agnostic TeleopRuntime.
export class TeleopSession {
  readonly episode: Episode;
  readonly controller: TeleopController;
  readonly runtime: TeleopRuntime<RawPoseSnapshot>;
  readonly tableTopM: number;
  readonly hz: number;
  readonly period: number;
  readonly taskName: string;
  readonly prompt: string;
  readonly seed: number;
  timeScale: number;

  private readonly world: Physics;
  private readonly drawable: number[];
  private readonly renderTaskDoc: Record<string, unknown>;
  private readonly renderEnabled: boolean;
  private readonly renderWidth: number;
  private readonly renderHeight: number;
  private renderer?: ThreeRendererState;
  private rendererInit?: Promise<ThreeRendererState>;
  private renderQueue: Promise<unknown> = Promise.resolve();
  private timer?: ReturnType<typeof setInterval>;
  private lastWallMs = 0;
  private tickRemainder = 0;
  private paused = false;
  private closed = false;

  constructor(world: Physics, opts: TeleopSessionOptions) {
    this.world = world;
    this.taskName = opts.taskName;
    this.prompt = opts.task.prompt ?? '';
    this.seed = opts.seed;
    this.timeScale = opts.timeScale ?? 1.0;
    this.renderEnabled = opts.render ?? true;
    this.renderWidth = opts.renderWidth ?? 672;
    this.renderHeight = opts.renderHeight ?? 384;

    this.episode = openEpisode(world, opts.task, opts.seed, {
      policy: manipulationPolicy,
      unlimited: true,
      capture: true,
    });
    const visBytes = readFileSync(resolve(workcellDir, world.spec.visualsFile));
    const visuals = readVisuals(
      visBytes.buffer.slice(visBytes.byteOffset, visBytes.byteOffset + visBytes.byteLength),
    );
    const robotGeom = readGeometry(world, visuals);
    const sceneGeom = readGeometry(world, visuals, true);
    this.drawable = [
      ...robotGeom.shapes.map((s) => s.id),
      ...(robotGeom.skins ?? []).flatMap((sk) => sk.bones),
      ...sceneGeom.shapes.map((s) => s.id),
    ];
    this.renderTaskDoc = {
      schemaVersion: 1,
      id: opts.task.id,
      robot: robotOf(world.spec),
      scene: { ...this.episode.spec.scene.ground, objects: this.episode.spec.scene.objects },
      ...(opts.task.prompt !== undefined && { prompt: opts.task.prompt }),
      episodes: { seeds: [opts.seed] },
      horizonTicks: 1800,
    };
    this.controller = this.episode.controller as TeleopController;
    this.tableTopM = this.episode.spec.scene.ground.surfaces[0].topM;
    this.hz = world.spec.physicsHz;
    this.period = Math.round(world.spec.handTracker.segmentS * this.hz);
    const ringMax = Math.max(120, Math.round((opts.ringSeconds ?? 60) * (this.hz / this.period)));

    this.runtime = new TeleopRuntime<RawPoseSnapshot>(
      {
        taskName: () => this.taskName,
        prompt: () => this.prompt,
        seed: () => this.seed,
        timeScale: () => this.timeScale,
        tableTopM: () => this.tableTopM,
        simTimeS: () => this.simTimeS,
        tick: () => this.episode.tick,
        isPaused: () => this.paused,
        isGoalMet: () => this.goalMet,
        readState: () => this.controller.state(),
        captureRaw: () => {
          const p = poses(this.world, this.drawable);
          return { poses: p.poses.slice(), head: p.head.slice() };
        },
        renderFrame: async (snap, nowSimS, renderOpts) => {
          const png = await this.renderEntryPng(snap, nowSimS, renderOpts);
          return {
            mimeType: 'image/png',
            base64: png.byteLength ? Buffer.from(png).toString('base64') : '',
          };
        },
        renderWristFrame: async (snap, side, nowSimS) => {
          const png = await this.renderWristEntryPng(snap, side, nowSimS);
          return {
            mimeType: 'image/png',
            base64: png.byteLength ? Buffer.from(png).toString('base64') : '',
          };
        },
        compile: async (ir) =>
          this.controller.compileIR(ir, {
            project: (u, v, height) => raycastHeadPixel(u, v, this.tableTopM + height, this.currentCameraPose()),
          }),
        projectPixel: (u, v, height) => raycastHeadPixel(u, v, this.tableTopM + height, this.currentCameraPose()),
        submitIR: async (ir) => {
          const { id, compiled } = this.controller.submitIR(ir, {
            project: (u, v, height) => raycastHeadPixel(u, v, this.tableTopM + height, this.currentCameraPose()),
          });
          return { id, compiled, state: this.controller.state() };
        },
        readExecution: (id) => this.controller.execution(id),
        waitSim: (seconds, stopCheck) => this.waitSimSeconds(seconds, stopCheck),
        ensureReady: async () => {
          await this.ensureRenderer();
        },
      },
      { driftPolicy: opts.driftPolicy ?? 'continue', ringMax },
    );

    // Settle physics briefly (0.15 s) before opening the live session.
    this.stepPeriods(9);
    this.runtime.resetTimeline();
    this.runtime.recordSnapshot({ captureRaw: true });
    this.lastWallMs = performance.now();

    if (opts.realtime !== false) {
      this.startClock();
    }
  }

  get driftPolicy(): DriftPolicy {
    return this.runtime.driftPolicy;
  }
  set driftPolicy(v: DriftPolicy) {
    this.runtime.driftPolicy = v;
  }
  get simTimeS(): number {
    return this.episode.tick / this.hz;
  }
  get wallElapsedS(): number {
    return this.runtime.wallElapsedS;
  }
  get isPaused(): boolean {
    return this.paused;
  }
  get goalMet(): boolean {
    return this.episode.result().success === true;
  }

  setPaused(paused: boolean) {
    this.paused = paused;
    this.lastWallMs = performance.now();
    this.tickRemainder = 0;
  }

  private startClock() {
    if (this.timer) return;
    this.lastWallMs = performance.now();
    this.timer = setInterval(() => {
      if (this.closed || this.paused) {
        this.lastWallMs = performance.now();
        return;
      }
      const now = performance.now();
      const dtS = Math.min(0.1, Math.max(0, (now - this.lastWallMs) / 1000));
      this.lastWallMs = now;
      this.tickRemainder += dtS * this.timeScale * this.hz;
      const periods = Math.floor(this.tickRemainder / this.period);
      if (periods > 0) {
        this.tickRemainder -= periods * this.period;
        this.stepPeriods(Math.min(periods, 6));
      }
    }, 16);
  }

  stepPeriods(periods: number) {
    for (let i = 0; i < periods; i++) {
      this.episode.advance(this.period);
      this.runtime.recordSnapshot({ captureRaw: true });
    }
  }

  private async waitSimSeconds(seconds: number, stopCheck?: () => boolean) {
    const targetSimS = this.simTimeS + Math.max(0, seconds);
    if (!this.timer) {
      const maxPeriods = Math.ceil((seconds * this.hz) / this.period);
      for (let i = 0; i < maxPeriods; i++) {
        this.stepPeriods(1);
        if (stopCheck?.()) break;
      }
      return;
    }
    while (!this.closed && !this.paused && this.simTimeS < targetSimS) {
      if (stopCheck?.()) break;
      await Bun.sleep(20);
    }
  }

  async ensureRenderer(): Promise<ThreeRendererState | undefined> {
    if (!this.renderEnabled) return undefined;
    if (this.renderer) return this.renderer;
    if (!this.rendererInit) {
      this.rendererInit = (async () => {
        let workbench: HeadlessWorkbench | undefined;
        try {
          workbench = await openHeadlessWorkbench(undefined, this.world.spec.station.id);
          await workbench.page.evaluate(
            async ({ task, seed }) => {
              await window.ymir!.load(task, seed);
            },
            { task: this.renderTaskDoc, seed: this.seed },
          );
          if (this.closed) {
            await workbench.close();
            throw new Error('TeleopSession closed');
          }
          const camSpec = this.world.spec.camera;
          const fy = (0.5 * camSpec.height) / Math.tan((camSpec.verticalFovDeg * Math.PI) / 360);
          const intrinsics: CameraIntrinsics = {
            width: camSpec.width,
            height: camSpec.height,
            fx: fy,
            fy,
            cx: camSpec.width * 0.5,
            cy: camSpec.height * 0.5,
          };
          const state: ThreeRendererState = {
            workbench,
            intrinsics,
            width: this.renderWidth,
            height: this.renderHeight,
          };
          this.renderer = state;
          this.runtime.backfillLatestRaw();
          return state;
        } catch (error) {
          this.rendererInit = undefined;
          if (workbench) await workbench.close();
          throw error;
        }
      })();
    }
    return this.rendererInit;
  }

  private currentCameraPose(): HeadCameraPose {
    const spec = this.world.spec.camera;
    const fy = (0.5 * spec.height) / Math.tan((spec.verticalFovDeg * Math.PI) / 360);
    const intrinsics: CameraIntrinsics = {
      width: spec.width,
      height: spec.height,
      fx: fy,
      fy,
      cx: spec.width * 0.5,
      cy: spec.height * 0.5,
    };
    const r = spec.cameraAxesWorld;
    return {
      position: [...spec.positionM] as Vec3,
      rotation: [r[0][0], r[0][1], r[0][2], r[1][0], r[1][1], r[1][2], r[2][0], r[2][1], r[2][2]],
      intrinsics,
    };
  }

  private async renderEntryPng(
    entry: RingSnapshot<RawPoseSnapshot>,
    nowSimS: number,
    opts: { grid?: boolean; crop?: [number, number, number, number]; events?: string[] },
  ): Promise<Uint8Array> {
    const r = await this.ensureRenderer();
    if (!r) return new Uint8Array(0);
    const job = this.renderQueue.then(async () => {
      const snap = entry.raw ?? poses(this.world, this.drawable);
      const b64 = await r.workbench.page.evaluate(
        ({ posesArr, headArr, w, h }) => window.ymir!.renderPosesPng(posesArr, headArr, w, h),
        {
          posesArr: Array.from(snap.poses),
          headArr: Array.from(snap.head),
          w: r.width,
          h: r.height,
        },
      );
      const rawPng = new Uint8Array(Buffer.from(b64, 'base64'));
      const camPose = headPoseFromLayout(snap.head, 0, r.intrinsics);
      const markers: HudMarker[] = [
        {
          label: 'L',
          worldPos: entry.teleop.left.measured,
          color: entry.teleop.left.reachable ? [34, 211, 238] : [239, 68, 68],
        },
        {
          label: 'R',
          worldPos: entry.teleop.right.measured,
          color: entry.teleop.right.reachable ? [251, 146, 60] : [239, 68, 68],
        },
      ];
      const relS = entry.simTimeS - nowSimS;
      const relTag = Math.abs(relS) < 0.05 ? 'NOW' : `${relS.toFixed(1)}S`;
      const evTag = opts.events?.length ? ` ${opts.events[0].toUpperCase()}` : '';
      const caption = `T=${entry.simTimeS.toFixed(1)}S ${relTag}${evTag}`;
      return annotateHeadPng(rawPng, {
        grid: opts.grid ?? true,
        markers,
        camera: camPose,
        caption,
        crop: opts.crop,
      });
    });
    this.renderQueue = job.catch(() => {});
    return job;
  }

  private async renderWristEntryPng(
    entry: RingSnapshot<RawPoseSnapshot>,
    side: TeleopSide,
    nowSimS: number,
  ): Promise<Uint8Array> {
    const r = await this.ensureRenderer();
    if (!r) return new Uint8Array(0);
    const job = this.renderQueue.then(async () => {
      const snap = entry.raw ?? poses(this.world, this.drawable);
      const hand = entry.teleop[side];
      const rig = computeWristCamera({
        side,
        measured: hand.measured,
        measuredAxes: hand.measuredAxes,
      });
      const width = 448;
      const height = 336;
      const b64 = await r.workbench.page.evaluate(
        ({ posesArr, headArr, w, h, wrist }) => window.ymir!.renderPosesPng(posesArr, headArr, w, h, wrist),
        {
          posesArr: Array.from(snap.poses),
          headArr: Array.from(snap.head),
          w: width,
          h: height,
          wrist: { eye: rig.eye, lookAt: rig.lookAt, up: rig.up, fovDeg: rig.fovDeg },
        },
      );
      const rawPng = new Uint8Array(Buffer.from(b64, 'base64'));
      const fy = (0.5 * height) / Math.tan((rig.fovDeg * Math.PI) / 360);
      const [right, up, negZ] = rig.axes;
      const camPose: HeadCameraPose = {
        position: rig.eye,
        rotation: [
          right[0],
          up[0],
          negZ[0],
          right[1],
          up[1],
          negZ[1],
          right[2],
          up[2],
          negZ[2],
        ],
        intrinsics: { width, height, fx: fy, fy, cx: width * 0.5, cy: height * 0.5 },
      };
      const markers: HudMarker[] = [
        {
          label: side === 'left' ? 'L' : 'R',
          worldPos: hand.measured,
          color: side === 'left' ? [34, 211, 238] : [251, 146, 60],
        },
      ];
      const relS = entry.simTimeS - nowSimS;
      const relTag = Math.abs(relS) < 0.05 ? 'NOW' : `${relS.toFixed(1)}S`;
      const caption = `WRIST-${side === 'left' ? 'L' : 'R'} T=${entry.simTimeS.toFixed(1)}S ${relTag}`;
      return annotateHeadPng(rawPng, {
        grid: false,
        markers,
        camera: camPose,
        caption,
      });
    });
    this.renderQueue = job.catch(() => {});
    return job;
  }

  async renderLiveFramePng(grid = true): Promise<Uint8Array> {
    await this.ensureRenderer();
    const latest = this.runtime.latestSnapshot();
    if (!latest) return new Uint8Array(0);
    return this.renderEntryPng(latest, latest.simTimeS, { grid });
  }

  observe(req: ObserveRequest = {}): Promise<RuntimeReceipt> {
    return this.runtime.observe(req);
  }

  compile(req: CompileRequest): Promise<CompileReply> {
    return this.runtime.compile(req);
  }

  exec(req: ExecRequest): Promise<RuntimeReceipt> {
    return this.runtime.exec(req);
  }

  control(req: ControlRequest): Promise<RuntimeReceipt> {
    return this.runtime.control(req);
  }

  // Backward-compatible entry point for legacy tool requests (lowers to ymir-ir@1 or executes directly).
  async executeAction(req: DaemonActionRequest): Promise<RuntimeReceipt> {
    const { tool, ...params } = req;
    const { action, resolvedCenter } = agentAction(tool, params, (u, v, height) =>
      raycastHeadPixel(u, v, this.tableTopM + height, this.currentCameraPose()),
    );
    const ir = lowerLegacyIntent(action);
    const receipt = await this.runtime.exec({
      program: ir,
      wait: req.wait,
      maxWaitS: req.maxWaitS,
      frames: req.frames,
      grid: req.grid,
      crop: req.crop,
      driftPolicy: req.driftPolicy,
    });
    const ex = receipt.execution;
    const compatOp: OperationStatus | undefined = ex
      ? {
          id: ex.id,
          side: action.side,
          phase:
            ex.status === 'done' || ex.status === 'trapped'
              ? 'finished'
              : ex.status,
          ...(ex.reason !== undefined && { reason: ex.reason }),
          ...(ex.startTick !== undefined && { startTick: ex.startTick }),
          ...(ex.endTick !== undefined && { endTick: ex.endTick }),
          limited: ex.limited,
          ...(ex.supportSatisfied !== undefined && { supportSatisfied: ex.supportSatisfied }),
          ...(ex.contactDigit !== undefined && { contactDigit: ex.contactDigit }),
          progress: ex.progress,
        }
      : undefined;
    return {
      ...receipt,
      ...(compatOp && { operation: compatOp }),
      ...(resolvedCenter && { resolvedCenter }),
    };
  }

  metrics(): RuntimeMetrics {
    return this.runtime.metrics();
  }

  recentEvents(limit = 20): TeleopEvent[] {
    return this.runtime.recentEvents(limit);
  }

  snapshotRecording() {
    return this.episode.snapshot();
  }

  async close() {
    if (this.closed) return;
    this.closed = true;
    if (this.timer) clearInterval(this.timer);
    if (this.rendererInit) {
      const r = await this.rendererInit.catch(() => undefined);
      if (r) await r.workbench.close();
    } else if (this.renderer) {
      await this.renderer.workbench.close();
    }
  }
}

export interface TeleopHttpServer {
  url: string;
  port: number;
  session: TeleopSession;
  close(): Promise<void>;
  mcpUrl?: string;
  skillUrl?: string;
}

// The session has no operator, so its lease only keeps two agents apart.
export function sessionBackend(session: TeleopSession): AgentBackend {
  const lease = new Lease({ operator: false });
  return {
    capabilities: () => ({ reset: false, pause: true }),
    status: async () => ({
      taskName: session.taskName,
      prompt: session.prompt,
      goalMet: session.goalMet,
      paused: session.isPaused,
      driftPolicy: session.driftPolicy,
      tableTopM: session.tableTopM,
      control: lease.snapshot(),
    }),
    call: (holder, tool, args) =>
      withLease(
        lease,
        holder,
        tool,
        async () => {
          switch (tool) {
            case 'observe':
              return session.observe(args as ObserveRequest);
            case 'compile':
              return session.compile(args as CompileRequest);
            case 'exec':
              return session.exec(args as ExecRequest);
            case 'control':
              return session.control(args as unknown as ControlRequest);
            case 'pause':
            case 'play':
              session.setPaused(tool === 'pause');
              return { paused: session.isPaused };
            case 'reset':
              throw new Error('A teleop session cannot start its episode over');
          }
        },
        { motion: tool === 'control' && isObject(args) && args.action === 'home' },
      ),
    release: (holder) => lease.release(holder.id),
    sessionEnded: (holder) => lease.sessionEnded(holder.id),
  };
}

// Create HTTP/JSON teleop routes mounted either standalone (--headless) or alongside the real Ymir Workbench.
export function createTeleopRoutes(
  session: TeleopSession,
  opts?: { headless?: boolean; mcp?: { fetch(request: Request): Promise<Response> }; onShutdown?: () => void },
) {
  return async (req: Request, url: URL): Promise<Response | undefined> => {
    if (url.pathname === '/mcp' && opts?.mcp) return opts.mcp.fetch(req);
    const path = url.pathname.startsWith('/api/teleop')
      ? url.pathname.slice('/api/teleop'.length) || '/'
      : url.pathname;
    try {
      if (req.method === 'GET' && path === '/' && opts?.headless) {
        return Response.json({
          service: 'ymir-teleop',
          format: 'ymir-ir@1',
          task: session.taskName,
          seed: session.seed,
          endpoints: ['/schema', '/status', '/frame.png', '/observe', '/compile', '/exec', '/control', '/pause', '/resume', '/export', '/shutdown'],
        });
      }
      if (req.method === 'GET' && path === '/schema') {
        return Response.json(ManipulationIRSchema);
      }
      if (req.method === 'GET' && path === '/status') {
        const st = session.controller.state();
        return Response.json({
          paused: session.isPaused,
          tableTopM: session.tableTopM,
          metrics: session.metrics(),
          left: compactHand(st.left, session.tableTopM),
          right: compactHand(st.right, session.tableTopM),
          ...(st.execution && { execution: st.execution }),
          recentEvents: session.recentEvents(20),
        });
      }
      if (req.method === 'GET' && path === '/frame.png') {
        const grid = url.searchParams.get('grid') !== '0';
        const png = await session.renderLiveFramePng(grid);
        return new Response(Buffer.from(png), {
          headers: { 'Content-Type': 'image/png', 'Cache-Control': 'no-store' },
        });
      }
      if (req.method === 'POST' && path === '/observe') {
        const body = (await req.json().catch(() => ({}))) as ObserveRequest;
        return Response.json(await session.observe(body));
      }
      if (req.method === 'POST' && path === '/compile') {
        const body = (await req.json()) as CompileRequest | ManipulationIR;
        const reqObj: CompileRequest = 'program' in body || 'code' in body ? (body as CompileRequest) : { program: body as ManipulationIR };
        return Response.json(await session.compile(reqObj));
      }
      if (req.method === 'POST' && path === '/exec') {
        const body = (await req.json()) as ExecRequest | ManipulationIR;
        const reqObj: ExecRequest = 'program' in body || 'code' in body ? (body as ExecRequest) : { program: body as ManipulationIR };
        return Response.json(await session.exec(reqObj));
      }
      if (req.method === 'POST' && path === '/control') {
        const body = (await req.json()) as ControlRequest;
        return Response.json(await session.control(body));
      }
      if (req.method === 'POST' && path === '/action') {
        const body = (await req.json()) as DaemonActionRequest;
        return Response.json(await session.executeAction(body));
      }
      if (req.method === 'POST' && path === '/pause') {
        session.setPaused(true);
        return Response.json({ paused: true });
      }
      if (req.method === 'POST' && path === '/resume') {
        session.setPaused(false);
        return Response.json({ paused: false });
      }
      if (req.method === 'POST' && path === '/export') {
        const body = (await req.json().catch(() => ({}))) as { path?: string };
        const rec = session.snapshotRecording();
        if (body.path) {
          await Bun.write(body.path, JSON.stringify(rec));
          return Response.json({ saved: body.path, ticks: rec.spec.horizonTicks, success: rec.result.success });
        }
        return Response.json(rec);
      }
      if (req.method === 'POST' && path === '/shutdown') {
        setTimeout(() => opts?.onShutdown?.(), 20);
        return Response.json({ ok: true });
      }
      return undefined;
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      const status = err instanceof InputError ? 400 : 500;
      return Response.json({ error: message }, { status });
    }
  };
}

// Serve a TeleopSession over local HTTP+JSON alongside the real Ymir Workbench (or headless API-only).
export function serveTeleopDaemon(
  session: TeleopSession,
  port = 0,
  opts?: { headless?: boolean; mcp?: boolean },
): TeleopHttpServer {
  let stopServer: (() => void) | undefined;
  let mcpUrl: string | undefined;
  const mcp =
    opts?.mcp === false
      ? undefined
      : createMcpHandler(sessionBackend(session), { version: packageJson.version, mcpUrl: () => mcpUrl! });
  const routes = createTeleopRoutes(session, {
    headless: opts?.headless,
    mcp,
    onShutdown: () => {
      mcp?.close();
      void session.close().finally(() => stopServer?.());
    },
  });

  const server = opts?.headless
    ? Bun.serve({
        port,
        hostname: '127.0.0.1',
        idleTimeout: 255,
        async fetch(req) {
          const rejected =
            hostHeaderValidationResponse(req, localhostAllowedHostnames()) ??
            originValidationResponse(req, localhostAllowedOrigins());
          if (rejected) return rejected;
          const url = new URL(req.url);
          if (mcpUrl && url.pathname === '/agent/skill.md') return skillResponse(req, mcpUrl);
          const res = await routes(req, url);
          return res ?? new Response('Not found', { status: 404 });
        },
      })
    : serve(port, dist, undefined, routes, undefined, { mcp: mcp ? 'session' : 'none' });

  stopServer = () => server.stop(true);
  const actualPort = server.port ?? port;
  if (mcp) mcpUrl = `http://127.0.0.1:${actualPort}/mcp`;
  return {
    url: `http://127.0.0.1:${actualPort}`,
    mcpUrl,
    skillUrl: mcpUrl && skillUrl(mcpUrl),
    port: actualPort,
    session,
    async close() {
      mcp?.close();
      server.stop(true);
      await session.close();
    },
  };
}
