import { sampleStride, type Command, type Workcell } from '../sim/contract';
import type { Sample } from '../sim/recording';

// Joint groups of the activity timeline: left arm, left hand, right arm, right hand.
export const lanes = 4;
const lane = (joint: Workcell['joints'][number]) =>
  (joint.name.startsWith('l') ? 0 : 2) + (joint.kind === 'hand' ? 1 : 0);
export function activityRows(horizonTicks: number) {
  return Math.ceil(horizonTicks / sampleStride) + 1;
}
export function emptyActivity(horizonTicks: number) {
  return new Float32Array(activityRows(horizonTicks) * lanes).fill(NaN);
}
// Store, for the row of this tick, each group's largest gap between command and measured angle.
export function recordActivity(
  out: Float32Array,
  spec: Workcell,
  tick: number,
  command: number[],
  measured: number[],
  sliding = false
) {
  const maxRow = out.length / lanes - 1;
  const raw = Math.ceil(tick / sampleStride);
  let row: number;
  if (sliding && raw > maxRow) {
    out.copyWithin(0, lanes);
    row = maxRow * lanes;
  } else {
    row = Math.min(raw, maxRow) * lanes;
  }
  out.fill(0, row, row + lanes);
  spec.joints.forEach((joint, i) => {
    const at = row + lane(joint);
    out[at] = Math.max(out[at], Math.abs(command[i] - measured[i]));
  });
}
// A recording already holds the whole run: its samples and the commands issued before each.
export function recordedActivity(spec: Workcell, horizonTicks: number, samples: Sample[], issued: Command[]) {
  const out = emptyActivity(horizonTicks),
    slots = new Map(spec.joints.map((joint, i) => [joint.name, i])),
    command = spec.joints.map((joint) => joint.home);
  let next = 0;
  for (const sample of samples) {
    for (; next < issued.length && issued[next].tick < sample.tick; next++)
      for (const [name, target] of Object.entries(issued[next].targets)) command[slots.get(name)!] = target;
    recordActivity(out, spec, sample.tick, command, sample.joints);
  }
  return out;
}
