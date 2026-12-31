import { InputError, stationPolicy, type Workcell } from '../../sim/contract';
import type { RemotePolicyTrace } from '../../sim/recording';
import { tracePath } from '../../sim/brand';
import { publicationTicks } from './profile';
import { remotePolicyProfile } from './registry';
import { tcanvasPchip } from './tcanvas';
import type { Geometry } from './types';

export type { Actuator, ControllerProfile, Geometry, RemotePolicyController } from './types';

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
