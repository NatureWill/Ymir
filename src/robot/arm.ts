import type { Workcell } from '../sim/contract';
import type { Engine, Executor } from './executors';

// Command state of one arm under ROKAE constrained stream tracking. The reference
// segment runs from the previous admitted target to the latest one.
interface ArmTrack {
  slots: number[];
  requested: number[];
  from: number[];
  to: number[];
  since: number;
  q: number[];
  v: number[];
  a: number[];
}
const bound = (value: number, limit: number) => Math.min(limit, Math.max(-limit, value));
// The last link's angular speed: the joint axes in world, three per joint, weighted by their speeds.
// Only correctly rounded arithmetic keeps CLI and browser runs identical.
function angularSpeed(axes: Float64Array, v: number[]) {
  const omega = [0, 1, 2].map((r) => v.reduce((sum, _, i) => sum + axes[3 * i + r] * v[i], 0));
  return Math.sqrt(omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2]);
}
// Driver admission target projector: box saturation, then bounded
// projection onto the coupled half-spaces along the segment from a feasible anchor.
export function targetProjector({
  lowerRad: lower,
  upperRad: upper,
  coupled,
}: Workcell['armTracker']['admission']) {
  const dot = (x: number[], y: number[]) => x.reduce((sum, v, i) => sum + v * y[i], 0);
  const rows = coupled.map(({ coefficients, upperBoundRad }) => {
    const norm = Math.sqrt(dot(coefficients, coefficients));
    return { row: coefficients.map((c) => c / norm), bound: upperBoundRad / norm };
  });
  const box = (q: number[]) => q.map((v, i) => Math.min(Math.max(v, lower[i]), upper[i]));
  const contains = (q: number[]) =>
    q.every((v, i) => lower[i] - 1e-12 <= v && v <= upper[i] + 1e-12) &&
    rows.every(({ row, bound }) => dot(row, q) <= bound + 1e-12);
  // Dykstra's alternating projections onto the box and each half-space.
  const iterate = (start: number[]) => {
    let q = start;
    const correction = Array.from({ length: rows.length + 1 }, () => q.map(() => 0));
    for (let n = 0; n < 128; n++) {
      const before = q;
      for (let k = 0; k <= rows.length; k++) {
        const y = q.map((v, i) => v + correction[k][i]);
        if (k === 0) q = box(y);
        else {
          const { row, bound } = rows[k - 1];
          const excess = Math.max(0, dot(row, y) - bound);
          q = y.map((v, i) => v - excess * row[i]);
        }
        correction[k] = y.map((v, i) => v - q[i]);
      }
      if (Math.max(...q.map((v, i) => Math.abs(v - before[i]))) <= 1e-12 && contains(q)) break;
    }
    return q;
  };
  const center = lower.map((lo, i) => lo / 2 + upper[i] / 2);
  const anchor = rows.length ? iterate(center) : center;
  if (!contains(anchor)) throw new Error('The arm admission envelope has no feasible anchor');
  const joined = lower.map((_, i) => rows.some(({ row }) => row[i] !== 0));
  return (requested: number[]) => {
    const result = box(requested);
    if (contains(result)) return result;
    const delta = iterate(result).map((v, i) => v - anchor[i]);
    let fraction = 1;
    delta.forEach((d, i) => {
      if (d > 0) fraction = Math.min(fraction, (upper[i] - anchor[i]) / d);
      else if (d < 0) fraction = Math.min(fraction, (lower[i] - anchor[i]) / d);
    });
    for (const { row, bound } of rows) {
      const direction = dot(row, delta);
      if (direction > 0) fraction = Math.min(fraction, (bound - dot(row, anchor)) / direction);
    }
    fraction = Math.max(0, fraction);
    // Clamping the rounding at the box keeps admission idempotent, so a replay admits the same targets.
    return result.map((v, i) =>
      joined[i] ? Math.min(upper[i], Math.max(lower[i], anchor[i] + fraction * delta[i])) : v
    );
  };
}
// Both ROKAE arms: admission, the stream tracker and the end-effector angular speed limit.
export class ArmExecutor implements Executor {
  private readonly arms: ArmTrack[];
  // The left then the right arm's joints, in command order.
  private readonly slots: number[];
  private readonly admit: (requested: number[]) => number[];
  constructor(private readonly world: Engine) {
    this.arms = (['left', 'right'] as const).map((side) => this.armChain(side));
    this.slots = this.arms.flatMap((arm) => arm.slots);
    this.admit = targetProjector(world.spec.armTracker.admission);
  }
  reset(initial: number[]) {
    for (const arm of this.arms) {
      const home = arm.slots.map((s) => initial[s]);
      Object.assign(arm, { requested: home, from: home, to: home, since: 0, q: [...home] });
      arm.v.fill(0);
      arm.a.fill(0);
    }
  }
  drive(tick: number, desired: number[], controls: Float64Array, changed?: Record<string, number>) {
    const { spec } = this.world;
    const h = 1 / spec.physicsHz;
    const t = spec.armTracker,
      span = Math.round(t.segmentS * spec.physicsHz),
      wa = 1 / t.responseTimeS,
      da = 2 * t.dampingRatio + 1;
    const goals = this.arms.map((arm) => {
      if (arm.slots.some((slot, j) => desired[slot] !== arm.requested[j])) {
        arm.requested = arm.slots.map((slot) => desired[slot]);
        const admitted = this.admit(arm.requested);
        if (admitted.some((v, j) => v !== arm.to[j])) {
          // As in the driver, a new target restarts the segment of every joint of that arm.
          if (changed)
            admitted.forEach((v, j) => {
              if (v !== arm.to[j]) changed[spec.joints[arm.slots[j]].name] = v;
            });
          arm.from = arm.to;
          arm.to = admitted;
          arm.since = tick;
        }
      }
      const phase = Math.min(1, (tick - arm.since) / span);
      return arm.q.map((q, j) => {
        const reference = arm.from[j] + phase * (arm.to[j] - arm.from[j]),
          rate = phase > 0 && phase < 1 ? (arm.to[j] - arm.from[j]) / (span * h) : 0;
        return bound((rate + wa * (reference - q)) / da, t.velocityRadS[j]);
      });
    });
    const moving = goals.some((goal) => goal.some((v) => v !== 0));
    // Forward kinematics at the command positions of both arms, before this tick moves them.
    let axes: Float64Array | undefined;
    if (moving) {
      const positions = this.arms.flatMap((arm) => arm.q);
      axes = this.world.jointAxes(this.slots, positions);
    }
    this.arms.forEach((arm, side) => {
      const goal = goals[side],
        width = 3 * arm.slots.length;
      // The end-effector angular speed limit scales the whole velocity goal.
      const omega = axes ? angularSpeed(axes.subarray(side * width, side * width + width), goal) : 0;
      if (omega > t.eefAngularVelocityRadS)
        goal.forEach((v, j) => (goal[j] = v * (t.eefAngularVelocityRadS / omega)));
      arm.slots.forEach((slot, j) => {
        const jerk = bound(da * wa * wa * (goal[j] - arm.v[j]) - da * wa * arm.a[j], t.jerkRadS3[j]);
        arm.a[j] = bound(arm.a[j] + h * jerk, t.accelerationRadS2[j]);
        arm.v[j] += h * arm.a[j];
        arm.q[j] += h * arm.v[j];
        controls[slot] = arm.q[j];
      });
    });
  }
  // Angular speed of the left (0) or right (1) arm's last link for joint velocities v at positions q.
  angularSpeed(side: 0 | 1, q: number[], v: number[]) {
    return angularSpeed(this.world.jointAxes(this.arms[side].slots, q), v);
  }
  // The seven hinges of one arm in command order, each an ancestor of the next.
  private armChain(side: 'left' | 'right'): ArmTrack {
    const { spec } = this.world;
    const slots = Array.from({ length: 7 }, (_, i) =>
      spec.joints.findIndex((j) => j.name === `${side}_joint${i + 1}` && j.kind === 'arm')
    );
    if (slots.some((s) => s < 0) || spec.joints.filter((j) => j.kind === 'arm').length !== 14)
      throw new Error(`Expected seven ${side} arm joints`);
    if (!this.world.serialHinges(slots)) throw new Error(`Expected a serial ${side} arm of hinges`);
    const zeros = () => slots.map(() => 0);
    return { slots, requested: [], from: [], to: [], since: 0, q: [], v: zeros(), a: zeros() };
  }
}
