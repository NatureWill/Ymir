import { base64, bytes64, InputError, type Command, type Workcell } from '../../sim/contract';
import type { EpisodeSpec } from '../../sim/spec';
import type { Exposure, RemotePolicyTrace, Sample } from '../../sim/recording';
import {
  publicationCount,
  stationController,
  truncateTrace,
  tcanvasController,
  type Actuator,
  type Geometry,
  type RemotePolicyController,
} from './controller';
import {
  actionRow,
  admit,
  blockState,
  bootstrap,
  checkProfile,
  geometryDigest,
  history,
  historyAtStride,
  jointRows,
  pchipBlock,
  publicationTicks,
} from './profile';
import { brandLabel, isJointPchip, jointPchipProfiles } from './registry';
import type { Exchange } from './transport';
import { actionBytes, checkJpeg, floatRows, floats, mask, requirePrompt, serviceMetadata, sessionId } from './wire';

export interface ExposeOptions {
  tcanvas?: boolean;
  scale?: number;
}
export type HostExposure = Exposure & { camera: number[] };

export interface EpisodeHost {
  advance(ticks: number): Promise<Pick<Sample, 'tick' | 'joints'> & { done?: boolean }>;
  append(commands: Command[], until: number): Promise<void>;
  expose(options?: ExposeOptions): Promise<HostExposure>;
  // A host whose exposure reads the world at the call has this: the run advances while the image renders, and collects
  // the images of a block when the block ends.
  startExpose?: (options?: ExposeOptions) => Promise<HostExposure>;
}
export type ConnectionState = 'idle' | 'connecting' | 'inferencing' | 'connected' | 'ended' | 'fault';
export type RemotePolicyInferenceMode = 'sync' | 'async';
export type Connect = (signal: AbortSignal, lost: (error: Error) => void) => Promise<Exchange>;
// What the run does when the Episode reaches the end of its confirmed segment.
type Stage = 'ask' | 'apply' | 'hold';
const ASYNC_REPLAN_TICKS = 240; // 0.4 s (2.5 Hz replan)
const ASYNC_FRAME_STEP_TICKS = 120; // 0.2 s frame cadence (4 frames = 0.8 s)
const ASYNC_BLOCK_TICKS = 480; // 0.8 s causal history window (24 rows at 30 Hz)
interface AsyncFlight {
  phase: 'A' | 'B';
  triggerTick: number;
  step: number;
  frames: Exposure[];
  historyAction?: ReturnType<typeof floats>;
  prefixAction?: ReturnType<typeof floats>;
  settled: boolean;
  error?: unknown;
  promise: Promise<{ raw: Uint8Array; action: number[][]; requestMs: number; sessionId: bigint }>;
}

export class RemotePolicyFailure extends Error {
  constructor(
    public tick: number,
    public cleanup: string,
    cause: unknown
  ) {
    super(
      `${brandLabel()} at tick ` +
        tick +
        ' (cleanup ' +
        cleanup +
        '): ' +
        (cause instanceof Error ? cause.message : String(cause))
    );
  }
}
export class RemotePolicyRun {
  tick = 0;
  trace?: RemotePolicyTrace;
  asyncActive = false;
  lastSpliceWaitMs?: number;
  private socket?: Exchange;
  private socketB?: Exchange;
  private id?: bigint;
  private idB?: bigint;
  private pendingBootstrap = false;
  private pendingBootstrapB = false;
  private stepA = 0;
  private stepB = 0;
  private frameHeight = 256;
  private blockState = false;
  private frames: Exposure[] = [];
  private pendingCaptures: { tick: number; promise: Promise<HostExposure> }[] = [];
  private exposures: number[] = [];
  private frameByTick = new Map<number, Exposure>();
  private executedByRow = new Map<number, number[]>();
  private pchipAt?: number[];
  private pchipPrev?: number[];
  private committedPrefix?: [number[], number[]];
  private nextCaptureTick = Infinity;
  private nextTriggerTick = Infinity;
  private nextPhase: 'A' | 'B' = 'B';
  private inFlight?: AsyncFlight;
  private measured: number[];
  private stage: Stage = 'ask';
  private action?: number[][];
  private historyAction?: ReturnType<typeof floats>;
  private endTick = 0;
  private active?: Promise<void>;
  private closing?: Promise<void>;
  private stopped = false;
  private lost?: Error;
  private abort = new AbortController();
  private readonly prompt: string;
  private controller: RemotePolicyController;
  private readonly actuator: Actuator;
  cleanup: 'no-session' | 'unconfirmed' | 'session_ended' = 'no-session';
  constructor(
    private task: Pick<EpisodeSpec, 'prompt' | 'horizonTicks'>,
    private seed: number,
    private model: string,
    private spec: Workcell,
    private geometry: Geometry,
    private initial: Sample,
    private host: EpisodeHost,
    private connect: Connect,
    private status: (state: ConnectionState) => void = () => {},
    private renderer: RemotePolicyTrace['renderer'] = 'ymir-studio@1',
    private mode: RemotePolicyInferenceMode = 'sync'
  ) {
    this.prompt = requirePrompt(task.prompt);
    this.controller = stationController(spec, geometry, initial.targets);
    checkProfile(spec);
    if (initial.tick !== 0) throw new Error(`${brandLabel()} requires a fresh Episode`);
    if (task.horizonTicks <= this.controller.wait(0))
      throw new InputError('/horizonTicks', `${brandLabel()} needs a time limit longer than its bootstrap reply wait`);
    this.measured = initial.joints;
    const run = this;
    this.actuator = {
      get tick() {
        return run.tick;
      },
      get measured() {
        return run.measured;
      },
      submit: (rows, until, offset) => this.submit(rows, until, offset),
    };
  }
  private exposeOptions(): ExposeOptions | undefined {
    return this.frameHeight === 384 ? { tcanvas: true } : undefined;
  }
  private async capture(options?: ExposeOptions) {
    const frame = await this.host.expose(options);
    if (frame.tick !== this.tick) throw new Error('head_rgb exposure tick mismatch');
    checkJpeg(bytes64(frame.jpeg), this.frameHeight);
    this.frames.push({ tick: frame.tick, jpeg: frame.jpeg });
    return frame.camera;
  }
  private async flushCaptures(discard = false) {
    if (!this.pendingCaptures.length) return;
    const pending = this.pendingCaptures;
    this.pendingCaptures = [];
    const results = await Promise.allSettled(pending.map((item) => item.promise));
    if (discard) return;
    for (let i = 0; i < results.length; i++) {
      const outcome = results[i];
      if (outcome.status === 'rejected') throw outcome.reason;
      const frame = outcome.value;
      if (frame.tick !== pending[i].tick) throw new Error('head_rgb exposure tick mismatch');
      checkJpeg(bytes64(frame.jpeg), this.frameHeight);
      this.frames.push({ tick: frame.tick, jpeg: frame.jpeg });
    }
  }
  // Append 30 Hz targets from this tick after driver admission; an empty list holds the last target.
  private async submit(rows: number[][], until: number, firstOffset = 0) {
    const end = Math.min(until, this.task.horizonTicks);
    const submitted = rows
      .slice(0, publicationCount(this.tick, end, firstOffset))
      .map((row) => admit(this.spec, row));
    const commands = submitted.map((row, i) => ({
      tick: this.tick + (i ? i * publicationTicks : firstOffset),
      targets: Object.fromEntries(this.spec.joints.map((joint, j) => [joint.name, row[j]])),
    }));
    await this.host.append(commands, end);
    this.endTick = end;
    return submitted;
  }
  private async ask() {
    let first: Record<string, unknown> = {};
    if (!this.socket) {
      this.status('connecting');
      this.socket = await this.connect(this.abort.signal, (error) => {
        this.lost = error;
        if (this.id !== undefined || this.pendingBootstrap) this.cleanup = 'unconfirmed';
        this.status('fault');
        if (!this.active && !this.closing) void this.finish().catch(() => {});
      });
      const meta = serviceMetadata(await this.socket.greeting);
      this.frameHeight = meta.frameHeight;
      this.blockState = meta.blockState;
      if (meta.frameHeight === 384) {
        if (!isJointPchip(this.spec.station.controller))
          throw new Error(`T-Canvas 448×384 requires a ${jointPchipProfiles[0]} station`);
        if (this.mode === 'async' && meta.blockState) {
          await this.startAsyncSession(meta.anchor);
          return;
        }
        this.controller = tcanvasController(this.spec, this.geometry, this.initial.joints);
      }
      if (this.stopped) return;
      const camera = await this.capture(this.exposeOptions());
      const initialState = this.controller.bootstrap
        ? this.controller.bootstrap(meta.anchor, this.initial.joints, this.initial.targets, camera)
        : bootstrap(this.geometry, meta.anchor, this.initial.joints, this.initial.targets, camera);
      const state = floats(initialState, [81]);
      first = { seed: this.seed, initial_state: state, state_mask: mask(), action_channel_mask: mask() };
      this.trace = {
        ...this.controller.header,
        protocol: 10,
        model: this.model,
        geometrySha256: geometryDigest(this.geometry),
        sensor: this.frameHeight === 384 ? 'tcanvas_rgb' : 'head_rgb',
        ...(this.blockState && { blockState: true }),
        renderer: this.renderer,
        publicationTicks,
        prompt: this.prompt,
        anchor: meta.anchor,
        initialState: base64(state.data),
        sessionId: '',
        sessionEnded: false,
        blocks: [],
      };
    }
    if (this.stopped) return;
    await this.flushCaptures();
    if (this.stopped) return;
    const trace = this.trace!,
      step = trace.blocks.length,
      frames = this.frames;
    if (frames.length !== (step ? 4 : 1)) throw new Error(`Incomplete ${brandLabel()} observation window`);
    this.status('inferencing');
    if (!step) this.pendingBootstrap = true;
    const prefixAction =
      step && this.blockState
        ? floats(
            this.controller.bootstrap
              ? this.controller.bootstrap('initial_state', this.measured, this.measured, [])
              : blockState(this.geometry, this.measured),
            [1, 81]
          )
        : undefined;
    const message = {
      session_id: this.id ?? null,
      step_id: step,
      prompt: step ? null : this.prompt,
      frames: [frames.map((f) => bytes64(f.jpeg))],
      ...(step
        ? {
            history_action: this.historyAction,
            ...(prefixAction && { prefix_action: prefixAction }),
          }
        : first),
    };
    let transportMs: number | undefined;
    const sent = performance.now();
    const reply = await this.socket.ask(message, (ms) => {
      transportMs = ms;
    });
    // A custom Exchange can omit wire timing and use its request call as the boundary.
    const requestMs = transportMs ?? performance.now() - sent;
    if (reply.type !== 'action')
      throw new Error(`${brandLabel()} returned ` + reply.type + (reply.code ? ' ' + reply.code : ''));
    const id = sessionId(reply.session_id);
    if (this.id !== undefined && this.id !== id) throw new Error(`Mismatched ${brandLabel()} session_id`);
    this.id = id;
    trace.sessionId = String(id);
    this.pendingBootstrap = false;
    if (sessionId(reply.step_id) !== BigInt(step)) throw new Error(`Mismatched ${brandLabel()} step_id`);
    const raw = actionBytes(reply.action),
      action = floatRows(raw, 8, 81);
    if (this.stopped) return;
    this.action = action;
    // The execution ticks are filled in when the reply takes effect.
    const horizon = this.task.horizonTicks;
    trace.blocks.push({
      step,
      startTick: horizon,
      endTick: horizon,
      frames,
      requestMs,
      action: base64(raw),
      ...(this.historyAction ? { historyAction: base64(this.historyAction.data) } : {}),
      ...(prefixAction ? { prefixAction: base64(prefixAction.data) } : {}),
      submitted: [],
    });
    this.frames = [];
    this.status('connected');
    // Run the profile's wait on the simulation clock after accepting the reply.
    const wait = this.controller.wait(step);
    if (wait > 0) {
      await this.coast(this.tick + wait);
      this.stage = 'apply';
    } else {
      await this.apply();
    }
  }
  private coast(until: number) {
    return this.controller.coast(this.actuator, Math.min(until, this.task.horizonTicks));
  }
  // Once the admitted reply executes from this tick, the next request leaves when its block ends.
  private async apply() {
    const block = this.trace!.blocks.at(-1)!;
    const dense = await this.controller.apply(this.actuator, this.trace!, this.action!);
    if (!dense) return;
    block.endTick = this.endTick;
    if (this.endTick + this.controller.wait(block.step + 1) < this.task.horizonTicks) {
      const histRows = this.controller.history
        ? this.controller.history(block.submitted, dense)
        : history(this.geometry, dense);
      this.historyAction = floats(histRows.flat(), [8, 81]);
      this.exposures = this.controller.exposures(block.step, block.startTick);
      this.stage = 'ask';
    } else {
      // The horizon precedes the next admission. Finish the profile's hold or brake.
      this.exposures = [];
      this.stage = 'hold';
    }
  }
  private async captureAsyncFrame() {
    const frame = await this.host.expose({ tcanvas: true });
    if (frame.tick !== this.tick) throw new Error('head_rgb exposure tick mismatch');
    checkJpeg(bytes64(frame.jpeg), this.frameHeight);
    this.frameByTick.set(frame.tick, { tick: frame.tick, jpeg: frame.jpeg });
  }
  private async startAsyncSession(anchor: RemotePolicyTrace['anchor']) {
    this.asyncActive = true;
    this.socketB = await this.connect(this.abort.signal, (error) => {
      this.lost = error;
      if (this.idB !== undefined || this.pendingBootstrapB) this.cleanup = 'unconfirmed';
      this.status('fault');
      if (!this.active && !this.closing) void this.finish().catch(() => {});
    });
    const metaB = serviceMetadata(await this.socketB.greeting);
    if (metaB.frameHeight !== 384 || !metaB.blockState)
      throw new Error('Dual-Phase Async requires matching T-Canvas 448×384 block_state metadata on both sockets');
    if (this.stopped) return;
    await this.captureAsyncFrame();
    const f0 = this.frameByTick.get(0)!;
    const state = floats(blockState(this.geometry, this.initial.joints), [81]);
    this.trace = {
      heldCommand: [...this.initial.joints],
      protocol: 10,
      model: this.model,
      geometrySha256: geometryDigest(this.geometry),
      sensor: 'tcanvas_rgb',
      blockState: true,
      mode: 'async',
      renderer: this.renderer,
      publicationTicks,
      prompt: this.prompt,
      anchor,
      initialState: base64(state.data),
      sessionId: '',
      sessionEnded: false,
      blocks: [],
    };
    if (this.stopped) return;
    this.status('inferencing');
    this.pendingBootstrap = true;
    const message = {
      session_id: null,
      step_id: 0,
      prompt: this.prompt,
      frames: [[bytes64(f0.jpeg)]],
      seed: this.seed,
      initial_state: state,
      state_mask: mask(),
      action_channel_mask: mask(),
    };
    let transportMs: number | undefined;
    const sent = performance.now();
    const reply = await this.socket!.ask(message, (ms) => {
      transportMs = ms;
    });
    const requestMs = transportMs ?? performance.now() - sent;
    if (reply.type !== 'action')
      throw new Error(`${brandLabel()} returned ` + reply.type + (reply.code ? ' ' + reply.code : ''));
    const idA = sessionId(reply.session_id);
    this.id = idA;
    this.trace.sessionId = String(idA);
    this.pendingBootstrap = false;
    this.stepA = 1;
    if (sessionId(reply.step_id) !== 0n) throw new Error(`Mismatched ${brandLabel()} step_id (A)`);
    const raw = actionBytes(reply.action);
    const action = floatRows(raw, 8, 81);
    if (this.stopped) return;
    const knots = jointRows(action).map((row) => admit(this.spec, row));
    // Bootstrap executes knots[0..5] (18 rows = 0.6 s = 360 ticks) with knots[6] as PCHIP slope lookahead.
    const rows = pchipBlock(knots.slice(0, 7), this.initial.joints, undefined)
      .slice(0, 18)
      .map((row) => admit(this.spec, row));
    this.pchipPrev = knots[4];
    this.pchipAt = knots[5];
    this.committedPrefix = [actionRow(this.geometry, knots[4]), actionRow(this.geometry, knots[5])];
    const submitted = await this.submit(rows, publicationTicks * rows.length, 0);
    submitted.forEach((row, i) => this.executedByRow.set(i, row));
    this.trace.blocks.push({
      step: 0,
      startTick: 0,
      endTick: this.endTick,
      frames: [f0],
      requestMs,
      action: base64(raw),
      submitted,
    });
    this.nextCaptureTick = ASYNC_FRAME_STEP_TICKS;
    this.nextTriggerTick = ASYNC_REPLAN_TICKS;
    this.nextPhase = 'B';
    this.status('connected');
  }
  private launchAsyncTrigger() {
    if (this.inFlight || this.stopped || this.endTick >= this.task.horizonTicks) return;
    const phase = this.nextPhase;
    const T = this.tick;
    this.nextTriggerTick += ASYNC_REPLAN_TICKS;
    this.nextPhase = phase === 'A' ? 'B' : 'A';
    const measuredAtT = this.measured.slice();
    const [pref0, pref1] = this.committedPrefix!;
    let step: number;
    let frames: Exposure[];
    let historyAction: ReturnType<typeof floats> | undefined;
    let prefixAction: ReturnType<typeof floats>;
    let message: Record<string, unknown>;
    let socket: Exchange;
    if (phase === 'B' && this.stepB === 0) {
      const fT = this.frameByTick.get(T);
      if (!fT) throw new Error('Missing async bootstrap frame at tick ' + T);
      step = 0;
      frames = [fT];
      this.pendingBootstrapB = true;
      socket = this.socketB!;
      prefixAction = floats([...pref0, ...pref1], [2, 81]);
      message = {
        session_id: null,
        step_id: 0,
        prompt: this.prompt,
        frames: [[bytes64(fT.jpeg)]],
        seed: this.seed,
        initial_state: floats(blockState(this.geometry, measuredAtT), [81]),
        prefix_action: prefixAction,
        state_mask: mask(),
        action_channel_mask: mask(),
      };
    } else {
      step = phase === 'A' ? this.stepA : this.stepB;
      const sid = phase === 'A' ? this.id! : this.idB!;
      socket = phase === 'A' ? this.socket! : this.socketB!;
      frames = [T - 360, T - 240, T - 120, T].map((tk) => {
        const f = this.frameByTick.get(tk);
        if (!f) throw new Error('Missing async frame at tick ' + tk);
        return f;
      });
      const baseRow = (T - ASYNC_BLOCK_TICKS) / publicationTicks;
      const dense24 = Array.from({ length: 24 }, (_, i) => {
        const row = this.executedByRow.get(baseRow + i);
        if (!row) throw new Error('Missing executed history row ' + (baseRow + i));
        return row;
      });
      historyAction = floats(historyAtStride(this.geometry, dense24, 2).flat(), [8, 81]);
      prefixAction = floats([...blockState(this.geometry, measuredAtT), ...pref0, ...pref1], [3, 81]);
      message = {
        session_id: sid,
        step_id: step,
        prompt: null,
        frames: [frames.map((f) => bytes64(f.jpeg))],
        history_action: historyAction,
        prefix_action: prefixAction,
      };
    }
    // Prune frame and executed-row maps older than the longest needed lookback window.
    for (const tk of this.frameByTick.keys()) {
      if (tk < T - ASYNC_BLOCK_TICKS) this.frameByTick.delete(tk);
    }
    const minKeepRow = (T - ASYNC_BLOCK_TICKS - ASYNC_REPLAN_TICKS) / publicationTicks;
    for (const rowIdx of this.executedByRow.keys()) {
      if (rowIdx < minKeepRow) this.executedByRow.delete(rowIdx);
    }
    const sent = performance.now();
    let transportMs: number | undefined;
    const record: AsyncFlight = {
      phase,
      triggerTick: T,
      step,
      frames,
      historyAction,
      prefixAction,
      settled: false,
      promise: socket
        .ask(message, (ms) => {
          transportMs = ms;
        })
        .then((reply) => {
          const requestMs = transportMs ?? performance.now() - sent;
          if (reply.type !== 'action')
            throw new Error(`${brandLabel()} returned ` + reply.type + (reply.code ? ' ' + reply.code : ''));
          const sid = sessionId(reply.session_id);
          if (phase === 'A') {
            if (this.id !== undefined && this.id !== sid) throw new Error(`Mismatched ${brandLabel()} session_id (A)`);
            this.id = sid;
            this.stepA++;
          } else {
            if (this.idB !== undefined && this.idB !== sid) throw new Error(`Mismatched ${brandLabel()} session_id (B)`);
            this.idB = sid;
            this.pendingBootstrapB = false;
            this.stepB++;
          }
          if (sessionId(reply.step_id) !== BigInt(step))
            throw new Error(`Mismatched ${brandLabel()} step_id (${phase})`);
          const raw = actionBytes(reply.action);
          const action = floatRows(raw, 8, 81);
          record.settled = true;
          return { raw, action, requestMs, sessionId: sid };
        })
        .catch((err) => {
          record.settled = true;
          record.error = err;
          throw err;
        }),
    };
    record.promise.catch(() => {});
    this.inFlight = record;
  }
  private async spliceAsync() {
    const flight = this.inFlight;
    this.inFlight = undefined;
    if (!flight) throw new Error('Missing in-flight async reply at splice tick ' + this.tick);
    if (!flight.settled) this.status('inferencing');
    const waitStart = performance.now();
    const res = await flight.promise;
    this.lastSpliceWaitMs = performance.now() - waitStart;
    if (this.stopped) return;
    const knots = jointRows(res.action).map((row) => admit(this.spec, row));
    // knots[0..1] matched the 200 ms committed prefix [T, T+120]; execute knots[2..5] ([T+120, T+360], 12 rows)
    // with knots[6] as C¹ PCHIP lookahead.
    const rows = pchipBlock(knots.slice(2, 7), this.pchipAt!, this.pchipPrev)
      .slice(0, 12)
      .map((row) => admit(this.spec, row));
    this.pchipPrev = knots[4];
    this.pchipAt = knots[5];
    this.committedPrefix = [actionRow(this.geometry, knots[4]), actionRow(this.geometry, knots[5])];
    const startTick = this.tick;
    const startRow = startTick / publicationTicks;
    const submitted = await this.submit(rows, startTick + publicationTicks * rows.length, 0);
    submitted.forEach((row, i) => this.executedByRow.set(startRow + i, row));
    this.trace!.blocks.push({
      step: this.trace!.blocks.length,
      startTick,
      endTick: this.endTick,
      frames: flight.frames,
      requestMs: res.requestMs,
      action: base64(res.raw),
      ...(flight.historyAction ? { historyAction: base64(flight.historyAction.data) } : {}),
      ...(flight.prefixAction ? { prefixAction: base64(flight.prefixAction.data) } : {}),
      submitted,
    });
    this.status('connected');
  }
  private async boundary() {
    if (this.asyncActive) return this.spliceAsync();
    if (this.stage === 'ask') return this.ask();
    if (this.stage === 'apply') return this.apply();
    await this.coast(this.task.horizonTicks);
  }
  advance(count: number, paused: () => boolean = () => false): Promise<void> {
    if (!Number.isSafeInteger(count) || count < 0 || this.active || this.stopped || this.closing)
      return Promise.reject(new Error(`Invalid or concurrent ${brandLabel()} advance`));
    const target = Math.min(this.tick + count, this.task.horizonTicks);
    this.active = this.drive(target, paused).finally(() => {
      this.active = undefined;
    });
    return this.active;
  }
  private async drive(target: number, paused: () => boolean) {
    try {
      while (this.tick < target && !this.stopped && !paused()) {
        if (this.lost) throw this.lost;
        if (this.asyncActive && this.inFlight?.error) throw this.inFlight.error;
        if (this.tick === this.endTick) await this.boundary();
        if (this.lost) throw this.lost;
        if (this.stopped || paused()) break;
        if (
          this.asyncActive &&
          !this.inFlight &&
          this.tick === this.nextTriggerTick &&
          this.endTick < this.task.horizonTicks
        ) {
          this.launchAsyncTrigger();
        }
        const next = this.asyncActive
          ? Math.min(
              target,
              this.endTick,
              this.nextCaptureTick,
              this.endTick < this.task.horizonTicks ? this.nextTriggerTick : Infinity
            )
          : Math.min(target, this.endTick, this.exposures[0] ?? Infinity);
        const sample = await this.host.advance(next - this.tick);
        if (sample.tick > next || (!sample.done && sample.tick !== next))
          throw new Error(`${brandLabel()} and Episode clocks diverged`);
        this.tick = sample.tick;
        this.measured = sample.joints;
        if (sample.done) {
          await this.flushCaptures(true);
          await this.finish();
          return;
        }
        if (this.asyncActive) {
          if (this.tick === this.nextCaptureTick) {
            await this.captureAsyncFrame();
            this.nextCaptureTick += ASYNC_FRAME_STEP_TICKS;
          }
          if (
            this.tick === this.nextTriggerTick &&
            !this.inFlight &&
            this.endTick < this.task.horizonTicks &&
            !this.stopped &&
            !paused()
          ) {
            this.launchAsyncTrigger();
          }
        } else if (this.exposures[0] === this.tick) {
          const options = this.exposeOptions();
          if (this.host.startExpose) {
            const promise = this.host.startExpose(options);
            // The frame is collected when the block ends. One that fails before then is reported there.
            promise.catch(() => {});
            this.pendingCaptures.push({ tick: this.tick, promise });
          } else {
            await this.capture(options);
          }
          this.exposures.shift();
        }
      }
      if (this.pendingCaptures.length) await this.flushCaptures();
      if (this.lost) throw this.lost;
      if (this.tick === this.task.horizonTicks) await this.finish();
    } catch (error) {
      await this.flushCaptures(true);
      await this.finish().catch(() => {});
      if (this.stopped && this.id === undefined && !this.pendingBootstrap && this.cleanup === 'no-session')
        return;
      this.status('fault');
      throw new RemotePolicyFailure(this.tick, this.cleanup, error);
    }
  }
  private finish() {
    return (this.closing ??= (async () => {
      try {
        if (this.trace && this.tick < this.task.horizonTicks) truncateTrace(this.trace, this.tick);
        if (this.inFlight) {
          // A pending phase B bootstrap supplies the session ID needed for end_session.
          // The transport bounds the wait for a reply. Keep cancellation bounded separately.
          const reply = this.inFlight.promise.catch(() => {});
          if (this.stopped) await Promise.race([reply, new Promise((resolve) => setTimeout(resolve, 2000))]);
          else await reply;
          this.inFlight = undefined;
        }
        const hadAnySession =
          this.pendingBootstrap ||
          this.id !== undefined ||
          this.pendingBootstrapB ||
          this.idB !== undefined;
        if (hadAnySession) this.cleanup = 'unconfirmed';
        const endOne = async (sock: Exchange | undefined, sid: bigint | undefined) => {
          if (sid === undefined || !sock) return true;
          const reply = await sock.ask({ type: 'end_session', session_id: sid });
          if (reply.type !== 'session_ended' || sessionId(reply.session_id) !== sid)
            throw new Error('Missing matching session_ended acknowledgement');
          return true;
        };
        const results = await Promise.allSettled([
          endOne(this.socket, this.id),
          endOne(this.socketB, this.idB),
        ]);
        const rejected = results.find((r) => r.status === 'rejected') as PromiseRejectedResult | undefined;
        if (rejected) throw rejected.reason;
        if (this.id !== undefined || this.idB !== undefined) {
          if (this.trace) this.trace.sessionEnded = true;
          this.cleanup = 'session_ended';
        }
        this.status('ended');
      } finally {
        this.socket?.close();
        this.socketB?.close();
      }
    })());
  }
  async cancel() {
    this.stopped = true;
    this.abort.abort();
    if (!this.pendingBootstrap && this.id === undefined) this.socket?.close();
    if (!this.pendingBootstrapB && this.idB === undefined) this.socketB?.close();
    await this.active;
    try {
      await this.finish();
    } catch (error) {
      throw new RemotePolicyFailure(this.tick, this.cleanup, error);
    }
  }
}
