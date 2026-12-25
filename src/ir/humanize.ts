import type { Command, Vec3, Workcell } from '../sim/contract';
import { clamp, dot, ease, length, scale, sub, unit, type Limb, type Move, type Pacing } from '../task/teachers/limb';
import type { TeacherContext } from '../task/teachers/source';

// The human style of a teacher: how fast a person moves, the arches a hand draws, an arm that never comes to rest in
// quite the same posture, and a free arm that stays alive. A run opts into it, and a teacher without a profile runs
// none of this. Every value comes from sums, products, quotients, square roots and an integer generator, which round
// the same way in Bun and in a browser. The ranges below are choices of this style, not measurements.

export interface IdlePosture {
  // Where a free arm rests beside its home, in radians: outward and up, clear of the table.
  arm: number[];
  // How far each of its joints sways about that posture, the sway's period in seconds and where in it an episode starts.
  sway: number[];
  periodS: number;
  phase: number;
  // How the fingers differ from their rest.
  hand: number[];
}
export interface HumanProfile {
  // How much longer than the baseline's the movements take, and the wrist speed they aim to stay under.
  readonly pace: number;
  readonly wristMS: number;
  // The joint speeds a movement is slowed to.
  readonly armRadS: number;
  readonly handRadS: number;
  readonly skew: number;
  // What the episode adds to the arm posture the elbow is drawn to.
  readonly elbow: Record<'left' | 'right', number[]>;
  readonly idle: Record<'left' | 'right', IdlePosture>;
  // How long the robot stands still once a script has ended.
  readonly tailS: number;
  readonly horizonS: number;
  // The next number of the episode's sequence in a range.
  range(low: number, high: number): number;
}

// The mulberry32 generator, on 32-bit integers.
function generator(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
// An FNV-1a hash of the seed, the task and where its objects start, to a tenth of a millimeter.
function hash({ seed, task, initial }: Pick<TeacherContext, 'seed' | 'task' | 'initial'>) {
  let h = 2166136261;
  const words = [seed, ...Array.from(task, (c) => c.codePointAt(0)!), ...initial.flat().map((v) => Math.round(v * 1e4))];
  for (const word of words) h = Math.imul(h ^ word, 16777619) >>> 0;
  return h;
}
// The variation of one episode, or nothing for a teacher in the baseline style.
export function humanProfile(context: TeacherContext): HumanProfile | undefined {
  if (context.teacherStyle !== 'human') return;
  const next = generator(hash(context)),
    range = (low: number, high: number) => low + (high - low) * next();
  const elbow = () => [
    range(-0.08, 0.08),
    range(-0.07, 0.05),
    range(-0.08, 0.08),
    range(-0.04, 0.08),
    range(-0.06, 0.06),
    range(-0.04, 0.04),
    range(-0.04, 0.04),
  ];
  // From home a lower second joint takes either wrist outward and a higher fourth raises it. The odd joints mirror.
  const idle = (sign: number): IdlePosture => ({
    arm: [
      sign * range(0, 0.11),
      -range(0.03, 0.2),
      -sign * range(-0.02, 0.14),
      range(0.03, 0.17),
      range(-0.18, 0.18),
      range(-0.11, 0.12),
      range(-0.12, 0.12),
    ],
    sway: [
      sign * range(0.02, 0.042),
      -range(0.035, 0.065),
      -sign * range(0.02, 0.045),
      range(0.012, 0.028),
      range(-0.06, 0.06),
      range(-0.04, 0.04),
      range(-0.05, 0.05),
    ],
    periodS: range(4.5, 7.2),
    phase: range(0, 1),
    hand: Array.from({ length: 20 }, (_, i) => (i < 4 ? range(-0.1, 0.1) : range(-0.13, 0.14))),
  });
  return {
    pace: range(1.03, 1.18),
    wristMS: range(0.25, 0.33),
    armRadS: range(1.42, 1.75),
    handRadS: range(2.45, 2.95),
    skew: range(0.18, 0.34),
    elbow: { left: elbow(), right: elbow() },
    idle: { left: idle(1), right: idle(-1) },
    tailS: range(1.3, 2),
    horizonS: context.horizonTicks / context.spec.physicsHz,
    range,
  };
}
const sideOf = (limb: Limb) => (limb.sign > 0 ? 'left' : 'right');

// A smooth wave of period one between -1 and 1.
export function smoothWave(phase: number) {
  const p = ((phase % 1) + 1) % 1;
  return p < 0.5 ? 2 * ease(2 * p) - 1 : 1 - 2 * ease(2 * p - 1);
}
// The time s of a movement run early by a skew under one: monotonic, and s itself at both ends.
export function warpTime(s: number, skew: number) {
  const t = clamp(s, 0, 1);
  return clamp(t + skew * t * (1 - t), 0, 1);
}

// Whether an episode has no time to spare for a slower movement: a long task, or one past half of its time.
const hurried = ({ horizonS }: HumanProfile, elapsedS: number) => horizonS >= 40 || elapsedS / horizonS > 0.52;
// How much longer a movement takes at this time. The style gives up its pace as the episode's time runs out.
function paceAt({ pace, horizonS }: HumanProfile, elapsedS: number) {
  const most = horizonS >= 40 ? Math.min(pace, 1.03) : pace;
  return most + (1 - most) * ease(clamp((elapsedS / horizonS - 0.28) / 0.3, 0, 1));
}
// The duration of a movement over a distance, from the baseline's. Hands that move together keep one pace, and a
// duration the script states is a least one.
export function humanDuration(
  profile: HumanProfile,
  baselineS: number,
  distanceM: number,
  elapsedS: number,
  { together = false, stated = false } = {}
) {
  const vary = together ? 1 : profile.range(0.95, 1.06),
    seconds = stated ? baselineS : baselineS * paceAt(profile, elapsedS) * vary;
  if (hurried(profile, elapsedS) || distanceM <= 0.03) return seconds;
  // A minimum-jerk movement peaks at 1.875 times its mean speed.
  return Math.max(seconds, Math.min((1.875 * distanceM) / profile.wristMS, 1.45 * baselineS));
}

// The bounds a movement is slowed within at this time. `maxJointRadS`, `maxS` and `most` are the caller's own.
export function pacing(
  profile: HumanProfile,
  elapsedS: number,
  { maxJointRadS = Infinity, maxS, most = 2.8, pullFrom }: { maxJointRadS?: number; maxS?: number; most?: number; pullFrom?: number } = {}
): Pacing {
  const short = hurried(profile, elapsedS);
  return {
    armRadS: short ? maxJointRadS : Math.min(maxJointRadS, profile.armRadS),
    handRadS: short ? 3.8 : profile.handRadS,
    maxS,
    most: short ? 1.3 : most,
    pullFrom,
  };
}

// Shapes a movement: an early peak of speed, one arch over the way in place of a rise, a level and a descent, a bow
// to the side and the episode's elbow. A movement without a height profile follows its line, as a drawer or a tube
// asks for. `chained` says that it continues the last one, `together` that another hand moves with this one, and
// `strict` that the script stated the arc or the duration for a reason, so the clearances stay near the ones it gave.
export function shapeMove(
  profile: HumanProfile,
  limb: Limb,
  move: Move,
  { chained = false, together = false, strict = false } = {}
) {
  const way = sub(move.to.center, move.from.center),
    across = Math.sqrt(way[0] * way[0] + way[1] * way[1]),
    rise = Math.abs(way[2]),
    highest = Math.max(move.from.center[2], move.to.center[2]);
  const skew = together ? profile.skew : clamp(profile.skew + profile.range(-0.05, 0.05), 0.12, 0.38);
  const draw = (share: number) => {
    const elbow = profile.elbow[sideOf(limb)];
    move.posture = move.posture.map((v, j) => v + share * elbow[j]);
  };
  if (move.lead <= 0.01 && move.tail <= 0.01 && move.apex <= highest + 0.004) {
    if (together || chained || length(way) <= 0.01) return;
    move.human = { skew: skew / 2, arched: false, tilt: 0 };
    draw(0.4);
    return;
  }
  let arched = false,
    tilt = 0;
  if (across > 0.02) {
    const { lead, tail } = move,
      lean = clamp(0.8 * (lead - tail), -0.22, 0.22);
    move.lead = together ? 0.15 * lead : strict ? 0.45 * lead : 0;
    // A hand that comes down around an object still arrives above it first, so its fingers do not sweep it.
    move.tail = together ? 0.18 * tail : strict ? 0.45 * tail : tail >= 0.28 ? 0.12 : 0;
    move.apex = Math.max(move.apex, highest) + (together || strict ? 0.006 : profile.range(0.006, 0.018));
    arched = !strict;
    tilt = together ? lean : clamp(lean + profile.range(-0.16, 0.16), -0.28, 0.28);
  }
  if (!strict && !chained && !together && !move.aside && (across > 0.04 || rise > 0.06)) {
    // The bow goes to the arm's own side, and now and then to the other on a level way.
    const outward: Vec3 =
      across > 0.02 ? [-way[1] / across, way[0] / across, 0] : unit([-0.35, limb.sign * 0.94, 0]);
    const own = dot(outward, [0, limb.sign, 0]) < 0 ? -1 : 1,
      flip = rise > 1.1 * across || profile.range(0, 1) < 0.8 ? 1 : -1,
      bow = clamp(across * profile.range(0.08, 0.17), 0.014, 0.038);
    move.aside = {
      axis: scale(outward, own),
      apex: flip * Math.max(bow, rise > across ? clamp(0.22 * rise, 0.018, 0.045) : 0),
      upBy: 0.5,
      downFrom: 0.5,
    };
  }
  if (move.turnBy <= move.lead + 0.08) move.turnBy = Math.min(1, move.lead + 0.25);
  if (length(way) > 0.005) move.human = { skew, arched, tilt };
  if (!together) draw(0.75);
}
// Lets each digit of a finger curve run a little ahead or behind, the thumb first, so the twenty joints do not move in
// lockstep. Both ends stay as they are.
export function shapeFingers(profile: HumanProfile, curve: (s: number) => number[]): (s: number) => number[] {
  const late = [
    profile.range(-0.04, -0.01),
    profile.range(-0.01, 0.02),
    profile.range(0, 0.03),
    profile.range(0.01, 0.045),
    profile.range(0.02, 0.06),
  ];
  return (s) =>
    s <= 0 || s >= 1
      ? curve(s)
      : late.flatMap((by, digit) => curve(clamp(s - 4 * by * s * (1 - s), 0, 1)).slice(4 * digit, 4 * digit + 4));
}

// The share of its speed a closing hand has a time after it starts to close, all of it from a tenth of a second on.
export const onset = (seconds: number) => clamp(seconds / 0.1, 0.25, 1);
// The least time in which the fingers ease from one posture to another within the episode's hand speed.
export const openingS = ({ handRadS }: HumanProfile, from: number[], to: number[]) =>
  (1.875 * Math.max(...from.map((v, i) => Math.abs(to[i] - v)))) / handRadS;

const fingersNear = (limb: Limb, fingers: number[], away: number[], share: number) =>
  fingers.map((v, i) => clamp(v + share * away[i], limb.joints[7 + i].lower, limb.joints[7 + i].upper));
// The joints a limb goes home to, near its home and different in every episode.
export function humanHome(profile: HumanProfile, limb: Limb, fingers = limb.home.slice(7)) {
  const { arm, hand } = profile.idle[sideOf(limb)];
  return [
    ...limb.admit(limb.home.slice(0, 7).map((v, j) => v + 0.85 * arm[j])),
    ...fingersNear(limb, fingers, hand, 1),
  ];
}
// The joints of a free limb at a time: it eases out of its home and then sways. `otherY` is where the other hand works,
// which the shoulder gives way to a little.
export function idleJoints(profile: HumanProfile, limb: Limb, seconds: number, otherY = 0) {
  const { arm, sway, periodS, phase, hand } = profile.idle[sideOf(limb)],
    share = ease(clamp((seconds - 0.35) / 1.8, 0, 1)),
    odd = smoothWave(phase + seconds / periodS),
    even = smoothWave(1.7 * phase + 0.25 + seconds / (1.43 * periodS)),
    give = Math.min(0.035, 0.08 * Math.abs(otherY));
  const yields = [0, -give, 0, 0.7 * give, 0, 0, 0];
  return [
    ...limb.admit(
      limb.home
        .slice(0, 7)
        .map((v, j) => v + share * (0.7 * arm[j] + sway[j] * (j % 2 ? even : odd) + yields[j]))
    ),
    ...fingersNear(limb, limb.home.slice(7), hand, share * (0.65 + 0.35 * even)),
  ];
}

// The arm's acceleration and the hand's speed that the issued targets stay within.
const armRadS2 = 28.5,
  handRadS = 4.1;
// What stands between a teacher in the human style and the robot. It moves the arm the teacher has not used yet, and it
// bounds how fast every target moves and an arm's targets speed up, whichever limb of the teacher commands them. A
// target the bounds held back is caught up with, in later periods too when the teacher asks for nothing more.
export class HumanDrive {
  private readonly slots = new Map<string, number>();
  // The targets last issued, their step from the ones before, and what the teacher last asked for.
  private readonly issued: number[];
  private readonly steps: number[];
  private readonly asked: number[];
  private readonly used = new Set<Limb>();
  private stoodStill = false;
  constructor(
    private readonly profile: HumanProfile,
    private readonly spec: Workcell,
    private readonly limbs: readonly [Limb, Limb],
    // Ticks between two calls of `next`.
    private readonly period: number,
    // The arm's joints may move this fast, below their own limits.
    private readonly armRadS = Infinity
  ) {
    spec.joints.forEach(({ name }, slot) => this.slots.set(name, slot));
    this.issued = spec.joints.map((joint) => joint.home);
    this.asked = [...this.issued];
    this.steps = spec.joints.map(() => 0);
  }
  // The targets to issue for what the teacher asks. Once the teacher holds still, the free arm does too.
  next(tick: number, asked: Command['targets'], still: boolean): Command['targets'] | undefined {
    const targets = { ...asked };
    for (const limb of this.limbs) if (limb.names.some((name) => name in asked)) this.used.add(limb);
    if (!this.stoodStill)
      this.limbs.forEach((limb, i) => {
        if (this.used.has(limb)) return;
        const other = this.limbs[1 - i],
          at = other.names.map((name) => this.issued[this.slots.get(name)!]);
        limb.q = idleJoints(
          this.profile,
          limb,
          tick / this.spec.physicsHz,
          this.used.has(other) ? other.frame(other.fk(at)).center[1] : 0
        );
        limb.issue(targets);
      });
    this.stoodStill = still;
    const bounded: Command['targets'] = {};
    for (const limb of this.limbs) {
      this.bound(limb, limb.names.slice(0, 7), targets, bounded, (slots) => this.armTargets(limb, slots, targets));
      this.bound(limb, limb.names.slice(7), targets, bounded, (slots) => {
        const most = (handRadS * this.period) / this.spec.physicsHz;
        return slots.map((slot) => {
          const goal = targets[this.spec.joints[slot].name] ?? this.asked[slot];
          return this.issued[slot] + clamp(goal - this.issued[slot], -most, most);
        });
      });
    }
    return Object.keys(bounded).length ? bounded : undefined;
  }
  // Issues a group of joints that the teacher asks for, or that has yet to reach what it asked for.
  private bound(
    limb: Limb,
    names: string[],
    targets: Command['targets'],
    into: Command['targets'],
    step: (slots: number[]) => number[]
  ) {
    const slots = names.map((name) => this.slots.get(name)!);
    if (!names.some((name) => name in targets) && slots.every((s) => Math.abs(this.asked[s] - this.issued[s]) < 2e-6)) {
      slots.forEach((s) => (this.steps[s] = 0));
      return;
    }
    step(slots).forEach((value, i) => {
      const slot = slots[i],
        { lower, upper } = this.spec.joints[slot],
        target = clamp(Math.round(value * 1e6) / 1e6, lower, upper);
      this.asked[slot] = targets[names[i]] ?? this.asked[slot];
      this.steps[slot] = target - this.issued[slot];
      this.issued[slot] = target;
      into[names[i]] = target;
    });
    // A target outside the driver's envelope is not reached, and nothing more is asked.
    if (!names.some((name) => name in targets) && slots.every((s) => this.steps[s] === 0))
      slots.forEach((s) => (this.asked[s] = this.issued[s]));
  }
  // Each joint follows the speed of what it is asked for and closes a lag as fast as it can still brake from.
  private armTargets(limb: Limb, slots: number[], targets: Command['targets']) {
    const dt = this.period / this.spec.physicsHz,
      faster = armRadS2 * dt * dt;
    let held = false;
    const reached = slots.map((slot, j) => {
      const goal = targets[this.spec.joints[slot].name] ?? this.asked[slot],
        from = this.issued[slot],
        most = Math.min(0.9 * this.spec.armTracker.velocityRadS[j], this.armRadS) * dt,
        lag = this.asked[slot] - from,
        catchUp = Math.sign(lag) * (Math.sqrt(0.25 * faster * faster + 2 * faster * Math.abs(lag)) - 0.5 * faster),
        step = clamp(
          clamp(goal - this.asked[slot] + catchUp, this.steps[slot] - faster, this.steps[slot] + faster),
          -most,
          most
        );
      held ||= Math.abs(from + step - goal) > 1e-7;
      return from + step;
    });
    return held ? limb.admit(reached) : reached;
  }
}
