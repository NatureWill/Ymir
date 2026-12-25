import type { Joint, Workcell } from '../sim/contract';
import type { Engine, Executor } from './executors';

type Profile = Workcell['handTracker'];
type Axis = { q: number; v: number; a: number };

// Peak velocity and forward travel while braking at maximum discrete jerk, then acceleration.
// The sums include the current position, matching the hardware joint output limiter.
function canBrake(
  v: number,
  a: number,
  h: number,
  vmax: number,
  amax: number,
  jmax: number,
  position: number,
  bound: number,
  eps: number
) {
  const step = jmax * h;
  const peakTicks = Math.max(0, Math.ceil(a / step) - 1);
  const peakV = v + h * (peakTicks * a - (step * peakTicks * (peakTicks + 1)) / 2);
  if (peakV > vmax + eps) return false;
  if (peakV <= 0) return position <= bound + eps * h;
  let rampTicks = Math.max(0, Math.floor((a + amax) / step));
  const rampV = v + h * (rampTicks * a - (step * rampTicks * (rampTicks + 1)) / 2);
  let tailTicks = 0;
  if (rampV <= 0) {
    const linear = a - step / 2;
    const root = (linear + Math.sqrt(Math.max(0, linear * linear + 2 * jmax * v))) / step;
    rampTicks = Math.max(0, Math.min(rampTicks, Math.floor(root)));
  } else {
    tailTicks = Math.max(0, Math.floor(rampV / (amax * h)));
  }
  const n = rampTicks;
  const distance =
    h * n * v +
    h * h * ((a * n * (n + 1)) / 2 - (step * n * (n + 1) * (n + 2)) / 6) +
    h * (tailTicks * rampV - (amax * h * tailTicks * (tailTicks + 1)) / 2);
  return position + Math.max(0, distance) <= bound + eps * h;
}

const clip = (v: number, lo: number, hi: number) => Math.min(Math.max(v, lo), hi);

function advanceAxis(s: Axis, joint: Joint, ref: number, rate: number, p: Profile, h: number) {
  const { q, v, a } = s;
  if (ref === q && rate === 0 && v === 0 && a === 0) return;
  const w = 1 / p.responseTimeS,
    d = 2 * p.dampingRatio + 1;
  const goal = clip((rate + w * (ref - q)) / d, -p.velocityRadS, p.velocityRadS);
  const jerk = clip(d * w * w * (goal - v) - d * w * a, -p.jerkRadS3, p.jerkRadS3);
  const preferred = q + h * (v + h * clip(a + h * jerk, -p.accelerationRadS2, p.accelerationRadS2));
  // The driver leaves headroom to reconstruct derivatives from the rounded emitted position.
  const vmax = p.velocityRadS * (1 - 1e-7),
    amax = p.accelerationRadS2 * (1 - 1e-7),
    jmax = p.jerkRadS3 * (1 - 1e-7);
  let lo = Math.max(-vmax, v - amax * h, v + (a - jmax * h) * h, (joint.lower - q) / h);
  let hi = Math.min(vmax, v + amax * h, v + (a + jmax * h) * h, (joint.upper - q) / h);
  const safe = (speed: number, sign: number, eps = 0) =>
    canBrake(
      sign * speed,
      sign * ((speed - v) / h),
      h,
      vmax,
      amax,
      jmax,
      sign * (q + h * speed),
      sign > 0 ? joint.upper : -joint.lower,
      eps
    );
  if (lo > hi + 1e-10 || !safe(lo, 1, 1e-8) || !safe(Math.max(lo, hi), -1, 1e-8))
    throw new Error(`Infeasible Wuji output at ${joint.name}`);
  hi = Math.max(lo, hi);
  const requested = (preferred - q) / h;
  // Bisect only when the requested velocity needs braking room at a travel or velocity limit.
  let speed = clip(requested, lo, hi);
  if (!safe(speed, 1) || !safe(speed, -1)) {
    for (const sign of [1, -1]) {
      if (safe(sign > 0 ? hi : lo, sign)) continue;
      let left = lo,
        right = hi;
      for (let i = 0; i < 48; i++) {
        const mid = (left + right) / 2;
        if (safe(mid, sign) === sign > 0) left = mid;
        else right = mid;
      }
      if (sign > 0) hi = left;
      else lo = right;
    }
    if (lo > hi + 1e-10) throw new Error(`Infeasible Wuji braking bounds at ${joint.name}`);
    speed = clip(requested, lo, hi);
  }
  s.q = q + speed * h;
  s.v = (s.q - q) / h;
  s.a = (s.v - v) / h;
  if (
    Math.abs(s.v) > p.velocityRadS ||
    Math.abs(s.a) > p.accelerationRadS2 ||
    Math.abs(s.a - a) / h > p.jerkRadS3
  )
    throw new Error(`Rounded Wuji output exceeds derivative limits at ${joint.name}`);
}

// One Wuji v2 device has a single versioned 20-joint reference and a 250 Hz SDK clock.
// Repeated targets refresh the hardware lease without restarting the reference.
export class WujiHand {
  private from: number[] = [];
  private to: number[] = [];
  private start = 0;
  private end = 0;
  private lastSample = -1;
  readonly axes: Axis[] = [];
  constructor(
    private readonly profile: Profile,
    private readonly joints: Joint[],
    readonly slots: number[],
    private readonly physicsHz: number
  ) {}
  reset(initial: number[]) {
    this.from = this.to = this.slots.map((slot, i) =>
      clip(initial[slot], this.joints[i].lower, this.joints[i].upper)
    );
    this.axes.splice(0, this.axes.length, ...this.to.map((q) => ({ q, v: 0, a: 0 })));
    this.start = this.end = 0;
    this.lastSample = -1;
  }
  drive(tick: number, desired: number[], changed?: Record<string, number>) {
    const hz = this.profile.execution.commandHz;
    const sample = Math.floor((tick * hz) / this.physicsHz);
    const due = sample !== this.lastSample;
    const coincident = sample * this.physicsHz === tick * hz;
    // A sample already due before this physics boundary only sees the previous reference.
    if (due && !coincident) this.emit(sample / hz, 1 / hz);
    if (
      this.slots.some(
        (slot, i) => clip(desired[slot], this.joints[i].lower, this.joints[i].upper) !== this.to[i]
      )
    ) {
      this.from = this.to;
      this.to = this.slots.map((slot, i) => clip(desired[slot], this.joints[i].lower, this.joints[i].upper));
      this.start = Math.max(tick / this.physicsHz, this.end);
      this.end = this.start + this.profile.segmentS;
      if (changed)
        this.to.forEach((q, i) => {
          if (q !== this.from[i]) changed[this.joints[i].name] = q;
        });
    }
    if (due && coincident) this.emit(sample / hz, 1 / hz);
    this.lastSample = sample;
    return due;
  }
  private emit(time: number, h: number) {
    const duration = this.end - this.start;
    const moving = time > this.start && time < this.end;
    const phase = moving ? (time - this.start) / duration : 0;
    this.axes.forEach((axis, i) => {
      const delta = this.to[i] - this.from[i];
      const ref = moving ? this.from[i] + phase * delta : time <= this.start ? this.from[i] : this.to[i];
      advanceAxis(axis, this.joints[i], ref, moving ? delta / duration : 0, this.profile, h);
    });
  }
}

// Each SDK sample sets a hand's position actuators and their paired `<joint>_velocity` inputs together.
class WujiExecutor implements Executor {
  constructor(
    private readonly tracker: WujiHand,
    readonly velocityInputs: number[]
  ) {}
  reset(initial: number[], controls: Float64Array) {
    this.tracker.reset(initial);
    this.emit(controls);
  }
  drive(tick: number, desired: number[], controls: Float64Array, changed?: Record<string, number>) {
    if (this.tracker.drive(tick, desired, changed)) this.emit(controls);
  }
  private emit(controls: Float64Array) {
    this.tracker.axes.forEach((axis, i) => {
      controls[this.tracker.slots[i]] = axis.q;
      controls[this.velocityInputs[i]] = axis.v;
    });
  }
}

// The left and right hands. The MIT servo needs a velocity input on each hinge and a joint torque
// cap at the URDF effort limit.
export function wujiHands(world: Engine) {
  const { spec } = world;
  return (['l_', 'r_'] as const).map((prefix) => {
    const slots = spec.joints.flatMap((j, i) => (j.kind === 'hand' && j.name.startsWith(prefix) ? [i] : []));
    if (slots.length !== 20) throw new Error(`Expected 20 Wuji axes for ${prefix}`);
    const joints = slots.map((i) => spec.joints[i]);
    const velocityInputs = slots.map((i) => {
      const j = spec.joints[i],
        input = world.actuator(j.name + '_velocity'),
        force = world.forceLimit(i);
      if (
        input.index < spec.joints.length ||
        input.slot !== i ||
        input.range[0] !== -spec.handTracker.velocityRadS ||
        input.range[1] !== spec.handTracker.velocityRadS ||
        !force ||
        Math.abs(force[1] - j.effort) > 1e-8 ||
        Math.abs(force[0] + j.effort) > 1e-8
      )
        throw new Error(`Wuji velocity input or joint force limit mismatch: ${j.name}`);
      return input.index;
    });
    return new WujiExecutor(new WujiHand(spec.handTracker, joints, slots, spec.physicsHz), velocityInputs);
  });
}
