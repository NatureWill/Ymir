import type { Workcell } from '../../sim/contract';
import type { RemotePolicyTrace } from '../../sim/recording';
import type { Geometry } from './controller';
import {
  RemotePolicyRun,
  type Connect,
  type ConnectionState,
  type EpisodeHost,
  type ExposeOptions,
  type RemotePolicyInferenceMode,
} from './run';

export const orchestratorInstructionStyles = ['concise', 'primary_action', 'dense_description'] as const;
export type OrchestratorInstructionStyle = (typeof orchestratorInstructionStyles)[number];

export const verifierStatuses = [
  'in_progress',
  'suspected_stall',
  'stalled',
  'incident',
  'failed',
  'succeeded',
] as const;
export type VerifierStatus = (typeof verifierStatuses)[number];

export type SubtaskStopReason =
  VerifierStatus | 'goal_met' | 'subtask_timeout' | 'horizon_reached' | 'interrupted';

export type OrchestratorPhase =
  'idle' | 'planning' | 'running' | 'verifying' | 'replanning' | 'completed' | 'waiting' | 'paused' | 'error';

export interface VerifierVerdict {
  status: VerifierStatus;
  reportedStatus: VerifierStatus;
  stallDeferred: boolean;
  evidence: string;
  reason: string;
  confidence: number;
  elapsedMs: number;
}

export interface TemporalFrameSample {
  secondsSinceInstruction: number;
  jpegBase64: string;
}

export interface OrchestratorTimelineItem {
  step: number;
  instruction: string;
  expectedOutcome: string;
  plannerReason: string;
  startTick: number;
  endTick?: number;
  startSimS: number;
  endSimS?: number;
  simDurationS?: number;
  actionBlocks: number;
  stopReason?: SubtaskStopReason;
  verifierStatus: VerifierStatus | null;
  verifierEvidence: string;
  verifierReason: string;
  verifierConfidence?: number;
  verifierChecks: number;
}

export interface OrchestratorUsage {
  input: number;
  output: number;
  cacheRead: number;
  cacheWrite: number;
  totalTokens: number;
  cacheHitRate: number;
}

export interface OrchestratorSnapshot {
  phase: OrchestratorPhase;
  originalTask: string;
  model: string;
  turns: number;
  currentStep: number;
  currentInstruction: string;
  currentExpectedOutcome: string;
  currentPlannerReason: string;
  observationMode: 'normal' | 'extended';
  lastVerdict?: VerifierVerdict & {
    simTimeS: number;
    frameCount: number;
  };
  timeline: OrchestratorTimelineItem[];
  usage: OrchestratorUsage;
  finalReason?: string;
  error?: string;
}

export interface SubtaskExecutionOutcome {
  stopReason: SubtaskStopReason;
  startTick: number;
  endTick: number;
  confirmedUntilTick: number;
  simDurationS: number;
  actionBlocks: number;
  sentFrames: number;
  requestMs: number[];
  asyncActive: boolean;
  cleanup: string;
  goalSuccess?: boolean;
  verifierStatus: VerifierStatus | null;
  verifierEvidence: string;
  verifierReason: string;
  verifierConfidence?: number;
  verifierChecks: number;
  settledHeadJpeg: string;
  keyframes: { label: string; simTimeS: number; jpegBase64: string }[];
}

export interface ExecuteRemotePolicySubtaskParams {
  host: EpisodeHost;
  spec: Workcell;
  geometry: Geometry;
  seed: number;
  policyModel: string;
  horizonTicks: number;
  confirmedUntilTick: number;
  connect: Connect;
  renderer?: RemotePolicyTrace['renderer'];
  policyMode?: RemotePolicyInferenceMode;
  instruction: string;
  maxSimS: number;
  verifyIntervalSimS: number;
  sampleIntervalTicks?: number;
  paceSliceMs?: number;
  getState: () =>
    | Promise<{ tick: number; joints: number[]; done: boolean; goalSuccess?: boolean }>
    | { tick: number; joints: number[]; done: boolean; goalSuccess?: boolean };
  captureHeadJpeg: (scale?: number) => Promise<string> | string;
  verify: (req: {
    observationMode: 'normal' | 'extended';
    frames: TemporalFrameSample[];
  }) => Promise<VerifierVerdict>;
  onRunCreated?: (run: RemotePolicyRun) => void;
  onState?: (state: ConnectionState) => void;
  onVerifyStart?: (info: {
    observationMode: 'normal' | 'extended';
    frameCount: number;
    simTimeS: number;
  }) => void;
  onVerdict?: (
    verdict: VerifierVerdict & {
      simTimeS: number;
      frameCount: number;
      observationMode: 'normal' | 'extended';
    }
  ) => void;
  shouldStop?: () => boolean;
  signal?: AbortSignal;
}

const NORMAL_OFFSETS_S = [10.0, 4.0, 2.0, 1.0];
const EXTENDED_OFFSETS_S = [20.0, 12.0, 6.0, 3.0, 1.0];
const EXTENDED_EVERY_CALLS = 3;
export const MIN_STALL_SPAN_S = 12.0;

export function isOrchestratorInstructionStyle(value: unknown): value is OrchestratorInstructionStyle {
  return typeof value === 'string' && (orchestratorInstructionStyles as readonly string[]).includes(value);
}

export function isVerifierStatus(value: unknown): value is VerifierStatus {
  return typeof value === 'string' && (verifierStatuses as readonly string[]).includes(value);
}

export function isStallEligible(
  observationMode: 'normal' | 'extended',
  timesSec: readonly number[]
): boolean {
  if (observationMode !== 'extended' || timesSec.length < 4) return false;
  return timesSec[timesSec.length - 1] - timesSec[0] >= MIN_STALL_SPAN_S;
}

export function normalizeVerifierVerdict(
  raw: {
    status: VerifierStatus;
    evidence: string;
    reason?: string;
    confidence?: number;
  },
  observationMode: 'normal' | 'extended',
  timesSec: readonly number[],
  elapsedMs = 0
): VerifierVerdict {
  const reportedStatus = raw.status;
  let status = reportedStatus;
  let stallDeferred = false;
  if (status === 'stalled' && !isStallEligible(observationMode, timesSec)) {
    status = 'suspected_stall';
    stallDeferred = true;
  }
  const evidence = raw.evidence.trim().slice(0, 400) || reportedStatus;
  const reason = (raw.reason?.trim() || evidence).slice(0, 200);
  const conf =
    typeof raw.confidence === 'number' && Number.isFinite(raw.confidence)
      ? Math.max(0, Math.min(1, raw.confidence))
      : 0.7;
  return {
    status,
    reportedStatus,
    stallDeferred,
    evidence,
    reason,
    confidence: conf,
    elapsedMs: Math.max(0, Math.round(elapsedMs)),
  };
}

export function stripDataUrlPrefix(jpeg: string): string {
  const trimmed = jpeg.trim();
  const idx = trimmed.indexOf('base64,');
  return idx >= 0 ? trimmed.slice(idx + 7) : trimmed;
}

// Alternates normal and extended temporal lookback windows so slow drifts/stalls become visible.
export class SimObservationSchedule {
  mode: 'normal' | 'extended' = 'normal';
  private normalCalls = 0;

  observe(status: VerifierStatus): 'normal' | 'extended' {
    this.normalCalls = this.mode === 'normal' ? this.normalCalls + 1 : 0;
    this.mode =
      status === 'suspected_stall' || this.normalCalls >= EXTENDED_EVERY_CALLS - 1 ? 'extended' : 'normal';
    return this.mode;
  }

  reset() {
    this.mode = 'normal';
    this.normalCalls = 0;
  }
}

interface StoredFrame {
  id: number;
  relSimS: number;
  jpegBase64: string;
}

// Deterministic simulation-time frame buffer for multi-frame Verifier windows.
export class SimTemporalWindow {
  private anchor?: StoredFrame;
  private frames: StoredFrame[] = [];
  private nextId = 1;

  constructor(readonly startSimS: number) {}

  observe(absSimS: number, rawJpeg: string) {
    const relSimS = Math.max(0, Math.round((absSimS - this.startSimS) * 100) / 100);
    const jpegBase64 = stripDataUrlPrefix(rawJpeg);
    if (!jpegBase64) return;
    if (this.frames.length > 0 && Math.abs(this.frames[this.frames.length - 1].relSimS - relSimS) < 0.02) {
      this.frames[this.frames.length - 1] = {
        id: this.nextId++,
        relSimS,
        jpegBase64,
      };
      if (this.frames.length === 1) this.anchor = this.frames[0];
      return;
    }
    const entry: StoredFrame = { id: this.nextId++, relSimS, jpegBase64 };
    if (!this.anchor) this.anchor = entry;
    this.frames.push(entry);
    if (this.frames.length > 96) {
      this.frames.splice(0, this.frames.length - 96);
    }
  }

  select(mode: 'normal' | 'extended' = 'normal'): TemporalFrameSample[] {
    if (!this.anchor || this.frames.length === 0) return [];
    const latest = this.frames[this.frames.length - 1];
    const candidates = [this.anchor, ...this.frames];
    const chosen: StoredFrame[] = [this.anchor];
    const seen = new Set<number>([this.anchor.id]);
    const offsets = mode === 'extended' ? EXTENDED_OFFSETS_S : NORMAL_OFFSETS_S;

    for (const offset of offsets) {
      const target = latest.relSimS - offset;
      if (target <= this.anchor.relSimS + 0.05) continue;
      let best = candidates[0];
      let bestDist = Math.abs(best.relSimS - target);
      for (let i = 1; i < candidates.length; i++) {
        const d = Math.abs(candidates[i].relSimS - target);
        if (d < bestDist) {
          best = candidates[i];
          bestDist = d;
        }
      }
      if (!seen.has(best.id) && best.id !== latest.id) {
        seen.add(best.id);
        chosen.push(best);
      }
    }
    if (!seen.has(latest.id)) {
      chosen.push(latest);
    }
    chosen.sort((a, b) => a.relSimS - b.relSimS);
    return chosen.map((f) => ({
      secondsSinceInstruction: f.relSimS,
      jpegBase64: f.jpegBase64,
    }));
  }

  keyframes(): { label: string; simTimeS: number; jpegBase64: string }[] {
    if (!this.anchor || this.frames.length === 0) return [];
    const latest = this.frames[this.frames.length - 1];
    const out: { label: string; simTimeS: number; jpegBase64: string }[] = [
      { label: 'subtask_start', simTimeS: this.anchor.relSimS, jpegBase64: this.anchor.jpegBase64 },
    ];
    if (latest.id !== this.anchor.id) {
      const midTarget = latest.relSimS * 0.5;
      if (latest.relSimS >= 2.0 && this.frames.length >= 3) {
        let mid = this.frames[0];
        let best = Math.abs(mid.relSimS - midTarget);
        for (const f of this.frames) {
          const d = Math.abs(f.relSimS - midTarget);
          if (d < best) {
            mid = f;
            best = d;
          }
        }
        if (mid.id !== this.anchor.id && mid.id !== latest.id) {
          out.push({ label: 'subtask_mid', simTimeS: mid.relSimS, jpegBase64: mid.jpegBase64 });
        }
      }
      out.push({ label: 'subtask_end', simTimeS: latest.relSimS, jpegBase64: latest.jpegBase64 });
    }
    return out;
  }
}

// Maps a subtask RemotePolicyRun's 0-based ticks onto an outer EpisodeHost at `baseTick`.
export function createOffsetEpisodeHost(
  outer: EpisodeHost,
  baseTick: number,
  onUntil?: (absUntil: number) => void
): EpisodeHost {
  const expose = async (options?: ExposeOptions) => {
    const exp = await outer.expose(options);
    return { ...exp, tick: Math.max(0, exp.tick - baseTick) };
  };
  return {
    async advance(ticks) {
      const sample = await outer.advance(ticks);
      return { ...sample, tick: Math.max(0, sample.tick - baseTick) };
    },
    async append(commands, until) {
      const absUntil = baseTick + until;
      const shifted = commands.map((c) => ({ ...c, tick: c.tick + baseTick }));
      onUntil?.(absUntil);
      await outer.append(shifted, absUntil);
    },
    expose,
    ...(outer.startExpose && {
      async startExpose(options?: ExposeOptions) {
        const exp = await outer.startExpose!(options);
        return { ...exp, tick: Math.max(0, exp.tick - baseTick) };
      },
    }),
  };
}

// Executes one atomic remote-policy subtask continuously while polling background temporal Verifier checks.
export async function executeRemotePolicySubtask(params: ExecuteRemotePolicySubtaskParams): Promise<SubtaskExecutionOutcome> {
  const hz = params.spec.physicsHz;
  let untilTick = params.confirmedUntilTick;
  const aborted = () => Boolean(params.signal?.aborted || params.shouldStop?.());

  let st = await params.getState();
  if (st.tick < untilTick && !st.done && !aborted()) {
    const drain = Math.min(untilTick - st.tick, params.horizonTicks - st.tick);
    if (drain > 0) {
      await params.host.advance(drain);
      st = await params.getState();
    }
  }

  const startTick = st.tick;
  const remainingHorizon = params.horizonTicks - startTick;
  const startSimS = startTick / hz;

  if (aborted() || st.done || st.goalSuccess === true || remainingHorizon < 240) {
    const headJpeg = stripDataUrlPrefix(await params.captureHeadJpeg(2));
    const stopReason: SubtaskStopReason = aborted()
      ? 'interrupted'
      : st.goalSuccess === true
        ? 'goal_met'
        : 'horizon_reached';
    return {
      stopReason,
      startTick,
      endTick: st.tick,
      confirmedUntilTick: Math.max(untilTick, st.tick),
      simDurationS: 0,
      actionBlocks: 0,
      sentFrames: 0,
      requestMs: [],
      asyncActive: false,
      cleanup: 'skipped',
      goalSuccess: st.goalSuccess,
      verifierStatus: null,
      verifierEvidence: '',
      verifierReason: '',
      verifierChecks: 0,
      settledHeadJpeg: headJpeg,
      keyframes: headJpeg ? [{ label: 'subtask_end', simTimeS: 0, jpegBase64: headJpeg }] : [],
    };
  }

  const offsetHost = createOffsetEpisodeHost(params.host, startTick, (absUntil) => {
    untilTick = Math.max(untilTick, absUntil);
  });

  const run = new RemotePolicyRun(
    { prompt: params.instruction, horizonTicks: remainingHorizon },
    params.seed,
    params.policyModel,
    params.spec,
    params.geometry,
    { tick: 0, joints: st.joints, targets: st.joints, objectPoses: [] },
    offsetHost,
    params.connect,
    params.onState,
    params.renderer,
    params.policyMode ?? 'sync'
  );
  params.onRunCreated?.(run);

  const temporal = new SimTemporalWindow(startSimS);
  const schedule = new SimObservationSchedule();
  temporal.observe(startSimS, await params.captureHeadJpeg(1));

  const sampleStrideTicks = params.sampleIntervalTicks ?? Math.max(60, Math.round(hz * 0.4));
  let lastSampleTick = startTick;
  let nextVerifyRelS = params.verifyIntervalSimS;
  let verifierChecks = 0;
  let lastVerdict: VerifierVerdict | undefined;
  let stopReason: SubtaskStopReason = 'subtask_timeout';

  interface InflightVerify {
    settled: boolean;
    mode: 'normal' | 'extended';
    simTimeS: number;
    frameCount: number;
    promise: Promise<void>;
    verdict?: VerifierVerdict;
    error?: unknown;
  }
  let inflight: InflightVerify | undefined;

  try {
    while (true) {
      if (aborted()) {
        stopReason = 'interrupted';
        break;
      }

      const sliceStart = performance.now();
      await run.advance(20, aborted);
      st = await params.getState();
      const relS = (st.tick - startTick) / hz;

      if (st.tick - lastSampleTick >= sampleStrideTicks || st.done) {
        lastSampleTick = st.tick;
        temporal.observe(st.tick / hz, await params.captureHeadJpeg(1));
      }

      if (st.goalSuccess === true) {
        stopReason = 'goal_met';
        break;
      }

      // Bound how far unthrottled simulation can outrun an in-flight Verifier check so fast policy
      // rollouts do not burn extra horizon seconds after a subtask has already succeeded or failed.
      if (
        inflight &&
        !inflight.settled &&
        !aborted() &&
        (relS >= inflight.simTimeS + params.verifyIntervalSimS || relS >= params.maxSimS)
      ) {
        await inflight.promise;
      }

      if (inflight?.settled) {
        const finished = inflight;
        inflight = undefined;
        if (finished.verdict) {
          verifierChecks++;
          lastVerdict = finished.verdict;
          params.onVerdict?.({
            ...finished.verdict,
            simTimeS: finished.simTimeS,
            frameCount: finished.frameCount,
            observationMode: finished.mode,
          });
          if (finished.verdict.status === 'in_progress' || finished.verdict.status === 'suspected_stall') {
            schedule.observe(finished.verdict.status);
            nextVerifyRelS = finished.simTimeS + params.verifyIntervalSimS;
          } else {
            stopReason = finished.verdict.status;
            break;
          }
        } else {
          // Transient verifier error: retry on the next interval without crashing the physical rollout.
          nextVerifyRelS = relS + params.verifyIntervalSimS;
        }
      }

      if (aborted()) {
        stopReason = 'interrupted';
        break;
      }
      if (st.done) {
        stopReason = 'horizon_reached';
        break;
      }
      if (relS >= params.maxSimS) {
        stopReason = 'subtask_timeout';
        break;
      }

      if (!inflight && relS >= nextVerifyRelS) {
        if (st.tick > lastSampleTick) {
          lastSampleTick = st.tick;
          temporal.observe(st.tick / hz, await params.captureHeadJpeg(1));
        }
        const mode = schedule.mode;
        const frames = temporal.select(mode);
        if (frames.length >= 2) {
          const simTimeS = Math.round(relS * 100) / 100;
          const holder: InflightVerify = {
            settled: false,
            mode,
            simTimeS,
            frameCount: frames.length,
            promise: Promise.resolve(),
          };
          params.onVerifyStart?.({ observationMode: mode, frameCount: frames.length, simTimeS });
          holder.promise = params.verify({ observationMode: mode, frames }).then(
            (verdict) => {
              holder.verdict = verdict;
              holder.settled = true;
            },
            (err) => {
              holder.error = err;
              holder.settled = true;
            }
          );
          inflight = holder;
        }
      }

      if (params.paceSliceMs && params.paceSliceMs > 0) {
        const waitMs = Math.max(0, params.paceSliceMs - (performance.now() - sliceStart));
        if (waitMs > 0) await new Promise((resolve) => setTimeout(resolve, waitMs));
      }
    }
  } finally {
    await run.cancel().catch(() => {});
  }

  // Drain any remaining ticks of an already-appended action block so `episode.tick === controller.until`
  // holds for the next subtask's `Episode.append`.
  st = await params.getState();
  if (stopReason !== 'interrupted' && st.tick < untilTick && !st.done) {
    const drain = Math.min(untilTick - st.tick, params.horizonTicks - st.tick);
    if (drain > 0) {
      await params.host.advance(drain);
      st = await params.getState();
    }
  }
  if (st.goalSuccess === true && stopReason !== 'interrupted') {
    stopReason = 'goal_met';
  }

  if (st.tick > lastSampleTick) {
    temporal.observe(st.tick / hz, await params.captureHeadJpeg(1));
  }
  const settledHeadJpeg = stripDataUrlPrefix(await params.captureHeadJpeg(2));
  const simDurationS = Math.max(0, Math.round(((st.tick - startTick) / hz) * 100) / 100);
  const trace = run.trace;

  return {
    stopReason,
    startTick,
    endTick: st.tick,
    confirmedUntilTick: Math.max(untilTick, st.tick),
    simDurationS,
    actionBlocks: trace?.blocks.length ?? 0,
    sentFrames: trace?.blocks.reduce((n, b) => n + b.frames.length, 0) ?? 0,
    requestMs: (trace?.blocks.map((b) => b.requestMs) ?? []).filter((ms): ms is number => ms !== undefined),
    asyncActive: run.asyncActive,
    cleanup: run.cleanup,
    goalSuccess: st.goalSuccess,
    verifierStatus: lastVerdict?.status ?? null,
    verifierEvidence: lastVerdict?.evidence ?? '',
    verifierReason: lastVerdict?.reason ?? '',
    ...(lastVerdict && { verifierConfidence: lastVerdict.confidence }),
    verifierChecks,
    settledHeadJpeg,
    keyframes: temporal.keyframes(),
  };
}
