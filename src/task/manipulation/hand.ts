import type { DigitRole } from '../../ir/schema';
import { type Vec3, type Workcell } from '../../sim/contract';
import { type LimbPose } from '../../sim/measurement';
import { targetProjector } from '../../robot/arm';
import { DIGITS, grip, hold, pinch } from '../teachers/grip';
import { Limb, add, clamp, cross, dot, mix, scale, sub, turned, unit, type Axes, type Frame } from '../teachers/limb';
import { type GripMode, type GripForce, type ApproachMode, type SpeedProfile, type StopCondition, type StopReason, type TeleopSide } from './action';
import { digits, type Precision } from './action';
import type { Path } from './motion';
import { DEG, rotX, rotY, rotZ } from './motion';

const POINT_TILT: [number, number] = [0.7071, 0.7071];
const POINT_AHEAD: [number, number] = [0.866, -0.5];
// Flat upright blade hand for non-prehensile planar pushing without tipping or wedging under objects.
const BLADE_POSTURE = [20, -25, 10, 5, 4, 0, 8, 6, 4, 0, 8, 6, 4, 0, 8, 6, 4, 0, 8, 6].map((d) => d * DEG);
// Synergy closure range: 0 -> full open (~95/135mm), 2.15 -> 0mm pad-to-pad contact for fine objects.
export const MAX_SYNERGY = 2.15;
const FORCE_SQUEEZE: Record<GripForce, number> = {
  soft: 0.16,
  med: 0.35,
  firm: 0.65,
};
function claspPosture(closure: number[], touched: (number | undefined)[], hand: Limb['hand']) {
  const { spread, wrap, press } = hand.clasp;
  return spread.map((open, i) => {
    const digit = i >> 2,
      met = Math.min(closure[digit], touched[digit] ?? closure[digit]);
    return open + met * (wrap[i] - open) + (closure[digit] - met) * press[i];
  });
}

export class TeleopLimb extends Limb {
  readonly handLimits: Workcell['handTracker'];
  readonly fresh = DIGITS.map(() => false);
  readonly contactsByObject: number[] = [];
  readonly trims = new Map<number, number>();
  readonly digitRoles: [DigitRole, DigitRole, DigitRole, DigitRole, DigitRole] = [
    'active', 'active', 'active', 'active', 'active',
  ];
  coordinated = false;
  path?: Path;
  freezeFingers = false;
  active = false;
  homing = false;
  homePlan?: { startQ: number[]; startFingers: number[]; ticks: number; elapsed: number };
  // Joint-space minimum-jerk glide for large wrist turnovers (e.g. palm-down -> palm-up cup) without Cartesian singularities.
  jointGlide?: { startQ: number[]; goalQ: number[]; ticks: number; elapsed: number };
  moveS = 0;
  mode: GripMode = 'pinch';
  force: GripForce = 'med';
  pressOverride?: number;
  softReleaseRate?: number;
  approach: ApproachMode = 'top';
  profile: SpeedProfile = 'normal';
  targetClosure = 0;
  digitClosure = DIGITS.map(() => 0);
  touched: (number | undefined)[] = DIGITS.map(() => undefined);
  latched = DIGITS.map(() => false);
  streak = DIGITS.map(() => false);
  // Short hold counter so UI per-digit contact badges don't flicker on 1-tick micro-bounces.
  digitHold = DIGITS.map(() => 0);
  digitsContact: [boolean, boolean, boolean, boolean, boolean] = [false, false, false, false, false];
  contact = false;
  held = false;
  gripHold = 0;
  gripLatched = false;
  yawDeg = 0;
  pitchDeg = 0;
  rollDeg = 0;
  goalCenter: Vec3;
  goalAxes: Axes;
  refCenter: Vec3;
  refAxes: Axes;
  measuredCenter: Vec3;
  prevMeasuredCenter: Vec3;
  // Smooth velocity state for trapezoidal/soft-landing trajectories.
  linVel: Vec3 = [0, 0, 0];
  speed = 1;
  syncScale = 1;
  errorM = 0;
  lagM = 0;
  // Guard & convergence state (zero post-hoc rollback; barrier + progress driven).
  until: StopCondition = 'reached';
  guardReach = true;
  guardCollision = true;
  guardStall = true;
  stopOnSlip = false;
  hadHeld = false;
  slipCount = 0;
  stallCount = 0;
  blockedCount = 0;
  reachSatCount = 0;
  bestRemDist = Infinity;
  bestAngDist = Infinity;
  barrierRecent = 0;
  barrierDetail?: string;
  contactResistanceCount = 0;
  contactBaseline: [boolean, boolean, boolean, boolean, boolean] = [false, false, false, false, false];
  contactProbeStreak = DIGITS.map(() => 0);
  moveStartCenter: Vec3;
  pendingRetractM = 0;
  // Optional directional admittance / compliance state for constrained articulated or contact-rich moves.
  compliance?: {
    basis: Axes;
    axes: [boolean, boolean, boolean];
    gain: number;
    maxYieldM: number;
    yielded: Vec3;
  };
  stopReason: StopReason = 'idle';
  stopDetail?: string;
  readonly links: string[];
  readonly jointSlots: number[];
  readonly admitArm: (q: number[]) => number[];
  private readonly pinchFrame: { pose: LimbPose; frame: Frame };
  private readonly tipFrame: { pose: LimbPose; frame: Frame };
  private readonly pointFrame: { pose: LimbPose; frame: Frame };
  private readonly hookFrame: { pose: LimbPose; frame: Frame };
  private readonly bladeFrame: { pose: LimbPose; frame: Frame };
  private toolKind: 'pinch' | 'tip' | 'point' | 'hook' | 'blade' = 'pinch';
  constructor(
    readonly side: TeleopSide,
    spec: Workcell,
    fk: (q: number[]) => LimbPose
  ) {
    super(side, spec, fk);
    this.handLimits = spec.handTracker;
    this.links = DIGITS.map((digit) => this.prefix + digit);
    this.jointSlots = this.names.map((name) => spec.joints.findIndex((j) => j.name === name));
    this.admitArm = targetProjector(spec.armTracker.admission);
    // 1. Tripod / wrap / clasp working frame: midpoint of thumb pad and index/middle pads.
    pinch(this);
    const pinchPose = fk([...this.home.slice(0, 7), ...this.hand.pinch]);
    this.pinchFrame = { pose: pinchPose, frame: this.frame(pinchPose) };
    // 2. Two-finger fine tip pinch working frame: anchored at c = 1.8 where thumb and index pads truly meet head-on.
    {
      const tipClosed = grip([1.8, 1.8, 0, 0, 0], [], false, this.hand);
      const tipPose = fk([...this.home.slice(0, 7), ...tipClosed.slice(0, 8), ...this.hand.point.slice(8)]);
      const [wrist, thumb, index] = tipPose.positions;
      const center = scale(add(thumb, index), 0.5),
        across = unit(sub(index, thumb)),
        arm = sub(wrist, center),
        toward = unit(sub(arm, scale(across, dot(arm, across))));
      this.tipFrame = { pose: tipPose, frame: { center, axes: [across, cross(toward, across), toward] } };
    }
    // 3. Pointing working frame: index fingertip, back of hand tilted 45 deg.
    const pointPose = fk([...this.home.slice(0, 7), ...this.hand.point]);
    const flat = fk([...this.home.slice(0, 7), ...this.hand.point.map(() => 0)]).positions;
    const r = pointPose.rotation;
    const world = (v: Vec3): Vec3 => [0, 1, 2].map((row) => dot(v, r.slice(3 * row, 3 * row + 3) as Vec3)) as Vec3;
    const up = world([0, this.sign * POINT_TILT[1], POINT_TILT[0]]);
    const span = scale(sub(flat[3], flat[2]), this.sign),
      across = unit(sub(span, scale(up, dot(span, up))));
    this.pointFrame = {
      pose: pointPose,
      frame: { center: pointPose.positions[2], axes: [across, cross(up, across), up] },
    };
    // 4. Hook / cup cradle working frame: centered inside the proximal/PIP cradle of the 4 fingers (keeps pinch axes convention).
    {
      const cupPose = fk([...this.home.slice(0, 7), ...this.hand.cup.cup]);
      const [wrist, , index, middle] = cupPose.positions;
      const midF = scale(add(index, middle), 0.5);
      const cradle = add(wrist, scale(sub(midF, wrist), 0.58));
      this.hookFrame = {
        pose: cupPose,
        frame: { center: cradle, axes: this.pinchFrame.frame.axes },
      };
    }
    // 5. Blade pushing working frame: flat palm center, straight fingers along `across`, palm normal along `-toward`.
    {
      const bladePose = fk([...this.home.slice(0, 7), ...BLADE_POSTURE]);
      const [wrist, , index, middle, , pinky] = bladePose.positions;
      const palmCenter = add(wrist, scale(sub(middle, wrist), 0.55));
      const ahead = unit(sub(middle, wrist));
      const span = sub(pinky, index);
      let palmNormal = unit(cross(ahead, span));
      if (dot(palmNormal, [0, -this.sign, 0]) < 0) palmNormal = scale(palmNormal, -1);
      const toward = scale(palmNormal, -1);
      const bladeAcross = unit(sub(ahead, scale(toward, dot(ahead, toward))));
      this.bladeFrame = {
        pose: bladePose,
        frame: { center: palmCenter, axes: [bladeAcross, cross(toward, bladeAcross), toward] },
      };
    }
    const startFrame = this.frame();
    const start = startFrame.center;
    this.goalCenter = [...start];
    this.goalAxes = startFrame.axes;
    this.refCenter = [...start];
    this.refAxes = startFrame.axes;
    this.measuredCenter = [...start];
    this.prevMeasuredCenter = [...start];
    this.moveStartCenter = [...start];
  }
  useTool(kind: 'pinch' | 'tip' | 'point' | 'hook' | 'blade') {
    if (this.toolKind === kind) return;
    this.toolKind = kind;
    const { pose, frame } =
      kind === 'point'
        ? this.pointFrame
        : kind === 'tip'
          ? this.tipFrame
          : kind === 'hook'
            ? this.hookFrame
            : kind === 'blade'
              ? this.bladeFrame
              : this.pinchFrame;
    this.carry(pose, frame);
  }
  toolFor(mode: GripMode): 'pinch' | 'tip' | 'point' | 'hook' | 'blade' {
    if (mode === 'point') return 'point';
    if (mode === 'tip') return 'tip';
    if (mode === 'cup' || mode === 'hook') return 'hook';
    if (mode === 'blade') return 'blade';
    return 'pinch';
  }
  baseAxes(mode = this.mode, approach = this.approach): Axes {
    if (mode === 'point') {
      const c = POINT_AHEAD[0],
        s = this.sign * POINT_AHEAD[1];
      return [
        [-s, c, 0],
        [-c, -s, 0],
        [0, 0, 1],
      ];
    }
    if (mode === 'blade') {
      // Upright blade hand: straight fingers ahead (+X), palm facing inward ([0, -sign, 0]), thumb up.
      const toward: Vec3 = [0, this.sign, 0];
      const across: Vec3 = [1, 0, 0];
      return [across, cross(toward, across), toward];
    }
    if (mode === 'cup') {
      // Palm-up orientation with wrist standing outboard for lifting handles from below.
      const neutral = hold([0, 0, 0], [1, 0, 0], this.sign).axes;
      return turned(rotX(-this.sign * 102 * DEG), neutral);
    }
    if (approach === 'upright') {
      // 0-degree vertical wrist so the hand can reach straight into deep baskets and pots without hitting rims.
      return hold([0, 0, 0], [1, 0, 0], this.sign, 0.14, [0, 1]).axes;
    }
    if (approach === 'side') {
      // Horizontal side-approach wrist for bottles, mug handles, drawer pulls, or lying objects.
      const upright = hold([0, 0, 0], [1, 0, 0], this.sign, 0.14, [0, 1]).axes;
      return turned(rotY(-68 * DEG), upright);
    }
    return hold([0, 0, 0], [1, 0, 0], this.sign).axes;
  }
  axesFor(yawDeg: number, pitchDeg: number, rollDeg: number, mode = this.mode, approach = this.approach): Axes {
    const base = this.baseAxes(mode, approach);
    const rx = rotX(this.sign * rollDeg * DEG);
    const ry = rotY(pitchDeg * DEG);
    const rz = rotZ(yawDeg * DEG);
    return turned(rz, turned(ry, turned(rx, base)));
  }
  isSynergyMode(mode = this.mode) {
    return mode === 'tip' || mode === 'pinch' || mode === 'wrap' || mode === 'clasp';
  }
  activeDigits(mode = this.mode): number[] {
    if (mode === 'tip') return [0, 1];
    if (mode === 'pinch') return [0, 1, 2];
    return [0, 1, 2, 3, 4];
  }
  fingerPosture(closure: number[], touched: (number | undefined)[], mode = this.mode): number[] {
    switch (mode) {
      case 'tip': {
        // Two-finger precision pinch: thumb + index close cleanly to 0mm; middle/ring/pinky tuck safely clear.
        const full = grip([closure[0], closure[1], 0, 0, 0], touched.slice(0, 2), false, this.hand);
        return [...full.slice(0, 8), ...this.hand.point.slice(8)];
      }
      case 'pinch': {
        // Three-finger tripod: thumb, index, middle close independently; ring & pinky follow gently.
        const follow = Math.min(closure[2], 1);
        return grip([closure[0], closure[1], closure[2], follow, follow], touched.slice(0, 3), false, this.hand);
      }
      case 'wrap':
        // Five-finger enveloping grasp: all five digits conform independently to irregular contours.
        return grip(closure, touched, true, this.hand);
      case 'clasp':
        // Wide 145mm five-finger grasp with independent per-digit contour conforming.
        return claspPosture(closure, touched, this.hand);
      case 'point': {
        const c = clamp(closure[1] ?? closure[0] ?? 0, 0, 1);
        const q = [...this.hand.point];
        q[4] += 0.35 * c;
        q[6] += 0.25 * c;
        return q;
      }
      case 'hook': {
        const c = clamp(closure[1] ?? closure[0] ?? 0, 0, 1);
        const q = mix(this.hand.hook.open, this.hand.hook.hook, c);
        // Lock the thumb against the handle as the hook closes past halfway (as in hammer-nail).
        if (c > 0.5) q[0] += 0.28 * ((c - 0.5) / 0.5);
        return q;
      }
      case 'cup': {
        const c = clamp(closure[1] ?? closure[0] ?? 0, 0, 1);
        return mix(this.hand.cup.cup, this.hand.cup.grip, c);
      }
      case 'blade': {
        return [...BLADE_POSTURE];
      }
    }
  }
  resetMotionTrackers(
    until: StopCondition,
    guardReach: boolean,
    guardCollision: boolean,
    guardStall: boolean,
    stopOnSlip: boolean,
  ) {
    this.until = until;
    this.guardReach = guardReach;
    this.guardCollision = guardCollision;
    this.guardStall = guardStall;
    this.stopOnSlip = stopOnSlip;
    this.hadHeld = this.held;
    this.slipCount = 0;
    this.stallCount = 0;
    this.blockedCount = 0;
    this.reachSatCount = 0;
    this.bestRemDist = Infinity;
    this.bestAngDist = Infinity;
    this.barrierRecent = 0;
    this.barrierDetail = undefined;
    this.contactResistanceCount = 0;
    this.contactBaseline = [...this.digitsContact];
    this.contactProbeStreak = DIGITS.map(() => 0);
    this.moveStartCenter = [...this.measuredCenter];
    this.syncScale = 1;
    this.errorM = 0;
    this.compliance = undefined;
    this.jointGlide = undefined;
    this.stopReason = 'moving';
    this.stopDetail = undefined;
  }
  haltAt(center: Vec3, reason: StopReason, detail?: string) {
    const nowAxes = this.frame().axes;
    this.path = undefined;
    this.move = undefined;
    this.moveS = 0;
    this.homing = false;
    this.homePlan = undefined;
    this.jointGlide = undefined;
    this.until = 'reached';
    this.pendingRetractM = 0;
    this.compliance = undefined;
    this.goalCenter = [...center];
    this.goalAxes = nowAxes;
    this.refCenter = [...center];
    this.refAxes = nowAxes;
    this.linVel = [0, 0, 0];
    this.syncScale = 1;
    this.stallCount = 0;
    this.blockedCount = 0;
    this.reachSatCount = 0;
    this.bestRemDist = Infinity;
    this.bestAngDist = Infinity;
    this.barrierRecent = 0;
    this.barrierDetail = undefined;
    this.slipCount = 0;
    this.contactResistanceCount = 0;
    this.stopReason = reason;
    this.stopDetail = detail;
  }
}

export function updateFingers(hand: TeleopLimb, latched: boolean[], dt: number) {
  if (!hand.freezeFingers) adaptGrip(hand, latched, dt);
  for (const [index, value] of hand.trims) hand.q[index] = value;
}

function adaptGrip(hand: TeleopLimb, latched: boolean[], dt: number) {
  if (!hand.isSynergyMode()) {
    hand.streak = DIGITS.map(() => false);
    const rate = 2.0 * dt;
    hand.digitClosure = hand.digitClosure.map((c) => c + clamp(hand.targetClosure - c, -rate, rate));
    hand.q.splice(7, 20, ...hand.fingerPosture(hand.digitClosure, hand.touched));
    return;
  }

  const desiredSynergy = hand.targetClosure * MAX_SYNERGY;
  const active = hand.activeDigits();
  const grasping = hand.targetClosure >= 0.72;

  if (grasping) {
    // Latch each active digit's contact closure once it touches an object for 2 consecutive periods.
    for (const d of active) {
      if (latched[d] && hand.streak[d]) hand.touched[d] ??= hand.digitClosure[d];
      hand.streak[d] = latched[d];
    }
  } else {
    hand.streak = DIGITS.map(() => false);
  }

  // Opposed-contact check: only apply squeeze once BOTH thumb AND at least one opposing finger meet the object.
  // This prevents single-sided contact from pushing light/round/irregular objects away before the other side arrives.
  const opposed =
    hand.touched[0] !== undefined && active.some((d) => d > 0 && hand.touched[d] !== undefined);
  const squeezeAmount = hand.pressOverride ?? FORCE_SQUEEZE[hand.force];
  const closeRate = 1.9 * dt;
  const openRate = 2.2 * dt;

  hand.digitClosure = hand.digitClosure.map((c, d) => {
    if (!active.includes(d)) return 0;
    const met = hand.touched[d];
    if (grasping) {
      let target: number;
      if (met !== undefined) {
        // Hold softly at contact contour until opposed contact forms, then press symmetrically with configured force.
        target = opposed ? met + squeezeAmount : met;
      } else {
        target = desiredSynergy;
      }
      const rate = target >= c ? closeRate : openRate;
      return c + clamp(target - c, -rate, rate);
    }
    // Two-phase gentle release: smoothly ease press back down through `touched[d]` before opening wide.
    const easingPress = met !== undefined && c > met + 0.01 && hand.softReleaseRate !== undefined;
    const stepDown = easingPress ? hand.softReleaseRate! * dt : openRate;
    const next = c + clamp(desiredSynergy - c, -stepDown, closeRate);
    if (met !== undefined && next <= met + 0.01) hand.touched[d] = undefined;
    return next;
  });
  hand.q.splice(7, 20, ...hand.fingerPosture(hand.digitClosure, hand.touched));
}

// A trim owns only the requested joint channels. A subsequent grasp or home restores the base posture.
export function planFingers(hand: TeleopLimb, groups: Precision['fingers'], limited: string[]) {
  const changes = new Map<number, { start: number; delta: number }>();
  let distance = 0;
  for (const group of groups ?? []) for (const digit of group.digits) {
    const d = digits.indexOf(digit);
    const start = 7 + 4 * d;
    const request = [0, 0, 0, 0];
    if (group.curlDelta) {
      // The thumb opposes through its saddle joint. The other digits flex at MCP, PIP and DIP.
      const shape = d === 0 ? [55, 34, 0, 0] : [65, 0, 82, 65];
      for (let j = 0; j < 4; j++) request[j] = group.curlDelta * shape[j];
    }
    request[1] += group.spreadDeg ?? 0;
    request[3] += group.tipDeg ?? 0;
    for (let j = 0; j < 4; j++) {
      if (!request[j]) continue;
      const index = start + j;
      const joint = hand.joints[index];
      const from = hand.q[index], target = from + DEG * request[j];
      const goal = clamp(target, joint.lower, joint.upper);
      if (target !== goal) limited.push(joint.name);
      changes.set(index, { start: from, delta: goal - from });
      distance = Math.max(distance, Math.abs(goal - from));
    }
  }
  return {
    distance,
    changes,
    sample(u: number) {
      for (const [index, change] of changes) {
        const q = change.start + u * change.delta;
        hand.trims.set(index, q);
        hand.q[index] = q;
      }
    },
    errorDeg(q: number[]) {
      let worst = 0;
      for (const [index, change] of changes)
        worst = Math.max(worst, Math.abs(change.start + change.delta - q[index]) / DEG);
      return worst;
    },
  };
}
