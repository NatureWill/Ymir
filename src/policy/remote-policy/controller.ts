import { InputError, stationPolicy, type Workcell } from '../../sim/contract';
import type { RemotePolicyBlock, RemotePolicyTrace } from '../../sim/recording';
import { publicationTicks, type Anchor, type trainingGeometry } from './profile';
import { remotePolicyProfile, tracePath } from './registry';
import { tcanvasPchip } from './tcanvas';

export type Geometry = Awaited<ReturnType<typeof trainingGeometry>>;

// A publication at the end tick never reaches the episode.
export function publicationCount(start: number, end: number, offset = 0) {
  return end - start <= offset ? 0 : Math.ceil((end - start) / publicationTicks);
}

export function truncateTrace(trace: RemotePolicyTrace, stopTick: number) {
  const { blocks, entry } = trace;
  // A pending reply uses the original horizon as its provisional start. A coast after a
  // completed block belongs to the reply wait, so it must not extend that block.
  while (blocks.length && blocks.at(-1)!.startTick >= stopTick) blocks.pop();
  const last = blocks.at(-1);
  if (last && last.endTick > stopTick) {
    last.endTick = stopTick;
    last.submitted.length = publicationCount(last.startTick, stopTick);
  }
  if (entry && !last)
    entry.submitted = entry.submitted.slice(0, publicationCount(entry.startTick + publicationTicks, stopTick));
}

// A live run as its controller sees it at the end of a confirmed segment.
export interface Actuator {
  readonly tick: number;
  readonly measured: number[];
  // Appends 30 Hz targets from this tick, the first one `offset` ticks later, until `until` or the horizon.
  // Resolves with the targets after driver admission. No targets hold the last one.
  submit(rows: number[][], until: number, offset?: number): Promise<number[][]>;
}
// A controller profile executes the replies of one session on the simulation clock. The run drives it live, and
// the trace reader replays a recorded session through it.
export interface RemotePolicyController {
  // Trace fields of the profile, written before the session's blocks.
  readonly header: Partial<RemotePolicyTrace>;
  // Index offset within each 3-row 10 Hz slot used when constructing history_action (0 legacy, 2 for rows[2::3]).
  readonly historyStrideOffset?: number;
  // Optional profile-specific bootstrap State81 and rollout history_action81 encoders.
  bootstrap?(anchor: Anchor, measured: number[], held: number[], camera: number[]): number[];
  history?(submitted: number[][], dense: number[][]): number[][];
  // Physics ticks from the end of the previous block, or the start of the run, until reply `step` takes effect.
  wait(step: number): number;
  // Head exposures for the request that follows block `step`, which started at `start`.
  exposures(step: number, start: number): number[];
  // Publishes targets from the end of the latest block until `until`, before the horizon.
  coast(run: Actuator, until: number): Promise<void>;
  // Takes the accepted reply `action` of the latest block into effect at the end of a segment. Resolves with
  // the dispatched rows once the block has started, or with nothing while the run still moves to it.
  apply(run: Actuator, trace: RemotePolicyTrace, action: number[][]): Promise<number[][] | undefined>;
  // The start, dispatched rows and first publication offset of recorded `block`, whose reply took effect at
  // `tick`. Checks what the profile records besides the submitted targets.
  replay(
    block: RemotePolicyBlock,
    action: number[][],
    tick: number,
    horizon: number
  ): { start: number; rows: number[][]; offset: number };
}
export interface ControllerProfile {
  // The controller of a live run from the held command.
  start(spec: Workcell, geometry: Geometry | undefined, held: number[]): RemotePolicyController;
  // Checks the profile fields of a recorded trace and returns the controller that replays it.
  read(trace: RemotePolicyTrace, spec: Workcell, horizon: number): RemotePolicyController;
}
// The controller of the registered profile the station names.
export function stationController(spec: Workcell, geometry: Geometry, held: number[]) {
  return remotePolicyProfile(stationPolicy(spec).profile)!.createController(spec, { geometry, held });
}
// Zero-wait C¹ PCHIP controller for T-Canvas 448×384 checkpoints on nominal-compatible stations.
export function tcanvasController(spec: Workcell, geometry: Geometry, initialJoints: number[]) {
  return tcanvasPchip.start(spec, geometry, initialJoints);
}
// The controller that replays a trace: of the profile the trace names, or of its station's where it names none, as
// a joint PCHIP trace does. T-Canvas traces use sensor 'tcanvas_rgb'.
export function traceController(trace: RemotePolicyTrace, spec: Workcell, horizon: number) {
  if (trace.sensor === 'tcanvas_rgb') return tcanvasPchip.read(trace, spec, horizon);
  const profile = remotePolicyProfile(trace.profile ?? spec.station.controller ?? '');
  if (!profile?.validateTrace)
    throw new InputError(tracePath('profile'), 'Invalid Controller installation or initial HOLD');
  return profile.validateTrace(trace, spec, horizon);
}
