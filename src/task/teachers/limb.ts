import { wuji, type Hand } from './hands';
import { targetProjector } from '../../robot/arm';
import type { Joint, Vec3, Workcell } from '../../sim/contract';
import type { LimbPose } from '../../sim/measurement';

// What the teachers share to move an arm and its hand the way a person moves theirs.
// Every value below comes from sums, products, quotients and square roots, which round the same way in
// Bun and in a browser. Trigonometry would let the two hosts issue different targets.
export type Axes = [Vec3, Vec3, Vec3];
// A point and three axes in world. A teacher steers the frame its hand works with: for a pinch, where the
// pads meet, the opposition axis from the thumb to the fingers, a lateral axis, and the direction toward the
// wrist across the opposition.
export interface Frame {
  center: Vec3;
  axes: Axes;
}
export const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const scale = (a: Vec3, k: number): Vec3 => [a[0] * k, a[1] * k, a[2] * k];
export const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
export const length = (a: Vec3) => Math.sqrt(dot(a, a));
export const unit = (a: Vec3) => scale(a, 1 / length(a));
export const mix = (a: number[], b: number[], t: number) => a.map((v, i) => v + t * (b[i] - v));
export const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

// Progress of a point-to-point human reach: the minimum-jerk law, with a bell-shaped speed.
export const ease = (s: number) => s * s * s * (10 - 15 * s + 6 * s * s);
// The fraction of a minimum-jerk movement after which it has covered a given fraction of its path.
export function unease(part: number) {
  let low = 0,
    high = 1;
  for (let i = 0; i < 30; i++) {
    const mid = (low + high) / 2;
    if (ease(mid) < part) low = mid;
    else high = mid;
  }
  return high;
}
// The height profile of a movement between two heights. The hand rises to `apex` over the first `upBy` of
// the movement and comes down from it over the part after `downFrom`. It stands `above` its start when it
// sets off sideways after `lead` of the movement and `over` its goal when it arrives `tail` before the end.
// Within that, it rises as late and descends as early as it can, which keeps the speed in one bell. A `peak`
// above both raises the apex, so that the hand still rises after it sets off and arches over the way.
export function arc(from: number, to: number, lead: number, above: number, tail: number, over: number, peak = -Infinity) {
  const apex = Math.max(from + above, to + over, peak);
  let upBy = 1,
    downFrom = 0;
  while (upBy > 0.2 && (apex - from) * ease(Math.min(1, lead / upBy)) < above) upBy -= 0.05;
  while (downFrom < 1 - tail - 0.025 && (apex - to) * (1 - ease((1 - tail - downFrom) / (1 - downFrom))) < over)
    downFrom += 0.05;
  return { lead, tail, apex, upBy, downFrom };
}
// The rotation from axes a to axes b as a Gibbs vector in world, the axis times the tangent of half the angle.
function gibbs(a: Axes, b: Axes): Vec3 {
  const r = (row: number, col: number) => b[0][row] * a[0][col] + b[1][row] * a[1][col] + b[2][row] * a[2][col];
  const trace = Math.max(1e-3, 1 + r(0, 0) + r(1, 1) + r(2, 2));
  return [(r(2, 1) - r(1, 2)) / trace, (r(0, 2) - r(2, 0)) / trace, (r(1, 0) - r(0, 1)) / trace];
}
// A vector turned by the rotation whose Gibbs vector is rho, the axis times the tangent of half the angle.
export function rotate(rho: Vec3, v: Vec3): Vec3 {
  const turn = cross(rho, v);
  return add(v, scale(add(turn, cross(rho, turn)), 2 / (1 + dot(rho, rho))));
}
// A vector of an object's frame in world, for an object pose given as position, then w, x, y, z orientation.
export function turn(pose: number[], v: Vec3): Vec3 {
  const [, , , w, ...rest] = pose,
    u = rest as Vec3,
    t = scale(cross(u, v), 2);
  return add(add(v, scale(t, w)), cross(u, t));
}
// The axes of an object's frame in world, from its pose given as position, then w, x, y, z orientation.
export function axesOf(pose: number[]): Axes {
  const [w, x, y, z] = pose.slice(3);
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
    [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)],
    [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)],
  ];
}
// Axes turned by a rotation given as the images of the world axes.
export const turned = (trim: Axes, axes: Axes) =>
  axes.map((v) => add(add(scale(trim[0], v[0]), scale(trim[1], v[1])), scale(trim[2], v[2]))) as Axes;
// Solves a symmetric positive definite system in place by elimination with partial pivoting.
function solve(a: number[][], b: number[]) {
  const n = b.length;
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let row = col + 1; row < n; row++) if (Math.abs(a[row][col]) > Math.abs(a[pivot][col])) pivot = row;
    [a[col], a[pivot]] = [a[pivot], a[col]];
    [b[col], b[pivot]] = [b[pivot], b[col]];
    for (let row = col + 1; row < n; row++) {
      const factor = a[row][col] / a[col][col];
      for (let k = col; k < n; k++) a[row][k] -= factor * a[col][k];
      b[row] -= factor * b[col];
    }
  }
  for (let row = n - 1; row >= 0; row--) {
    for (let k = row + 1; k < n; k++) b[row] -= a[row][k] * b[k];
    b[row] /= a[row][row];
  }
  return b;
}


export const radians = (degrees: number[]) => degrees.map((d) => (d * Math.PI) / 180);
// The arm posture the redundant joint is drawn to, the left arm's in the grasps of a Natura-1 route that stacks
// blocks. The right arm mirrors the odd joints.
const ELBOW = radians([77, 68, -58, 82, 64, -6, -4]);

// One movement of the working frame from where it is to a goal.
export interface Move {
  start: number;
  ticks: number;
  from: Frame;
  to: Frame;
  // The fractions of the movement that pass before the hand travels sideways and after it has arrived,
  // and its height profile.
  lead: number;
  tail: number;
  apex: number;
  upBy: number;
  downFrom: number;
  // The fraction of the movement by which the hand has turned to its goal. It starts to turn after `lead`.
  turnBy: number;
  // A horizontal stand-off for a hand that closes in on its goal sideways, palm first. Like the height
  // profile, it grows to `apex` along `axis` over the first `upBy` of the movement and is given up after
  // `downFrom`.
  aside?: { axis: Vec3; apex: number; upBy: number; downFrom: number };
  fingers(s: number): number[];
  // The arm posture the spare degree of freedom is drawn to, and how strongly.
  posture: number[];
  pull: number;
  // How the human style shapes the movement. Without it the movement is the baseline's.
  human?: HumanCurve;
}
// The human style's shape of a movement.
export interface HumanCurve {
  // How early the movement's speed peaks, from 0, the symmetric bell, toward 1: the time s runs as s + skew s (1 - s),
  // a brisk start and a soft landing.
  skew: number;
  // Whether the height follows one parabola over the way, which the hand climbs and descends as it travels, in place
  // of the rise and the descent of the height profile, and how far its top leans toward the start.
  arched: boolean;
  tilt: number;
}
// The bounds within which `Limb.pace` slows a movement.
export interface Pacing {
  armRadS?: number;
  handRadS: number;
  maxS?: number;
  most: number;
  pullFrom?: number;
}
// The pull to a posture at a fraction of a movement that eases from one strength to another over its first quarter.
export const pullAt = (s: number, from: number, to: number) => from + (to - from) * ease(clamp(s / 0.25, 0, 1));
const column = (rotation: number[], c: number): Vec3 => [rotation[c], rotation[3 + c], rotation[6 + c]];
// One arm and its hand as a teacher commands them. The teacher plans on the model at these commanded joints.
export class Limb {
  // Commanded positions of the seven arm joints, then the twenty hand joints.
  q: number[];
  move?: Move;
  readonly names: string[];
  readonly joints: Joint[];
  readonly home: number[];
  // One for the left limb, minus one for the right.
  readonly sign: number;
  readonly prefix: string;
  // The workcell's hand and its grip postures.
  readonly hand: Hand;
  readonly elbow: number[];
  // Projects arm joints into the driver envelope.
  readonly admit: (q: number[]) => number[];
  private readonly admissionBounds: Workcell['armTracker']['admission'];
  // Whether this limb moves in the human style, which a teacher in that style sets. `follow` then holds every joint a
  // limit stopped, the wrist's among them, where it stopped for the rest of the step, which keeps the arm from jerking
  // near a limit.
  human = false;
  // Whether the script has moved this limb together with the other. Its wrist then slides along its limit, as in the
  // baseline: two hands that hold one object between them would otherwise part and drop it.
  paired = false;
  // The arm joints' speed limits in rad/s, and the longest step each takes in an Action period of the human style.
  private readonly speeds: number[];
  private readonly longest: number[];
  // The working frame in the wrist's own axes.
  private tool: Frame = { center: [0, 0, 0], axes: [[1, 0, 0], [0, 1, 0], [0, 0, 1]] };
  // Where the working frame was last asked to stand, and the arm joints that followed it there.
  private aimed?: { frame: Frame; tool: Frame; q: number[] };
  constructor(
    side: 'left' | 'right',
    spec: Workcell,
    readonly fk: (q: number[]) => LimbPose
  ) {
    this.prefix = side === 'left' ? 'l_' : 'r_';
    this.hand = wuji;
    this.sign = side === 'left' ? 1 : -1;
    this.joints = [
      ...spec.joints.filter((j) => j.kind === 'arm' && j.name.startsWith(side)),
      ...spec.joints.filter((j) => j.kind === 'hand' && j.name.startsWith(this.prefix)),
    ];
    this.names = this.joints.map((j) => j.name);
    this.home = this.joints.map((j) => j.home);
    this.q = [...this.home];
    this.elbow = ELBOW.map((v, i) => (i % 2 ? v : this.sign * v));
    this.admissionBounds = spec.armTracker.admission;
    this.admit = targetProjector(spec.armTracker.admission);
    this.speeds = spec.armTracker.velocityRadS;
    this.longest = this.speeds.map((v) => 0.9 * v * spec.handTracker.segmentS);
  }
  // Makes a world frame at a pose the working frame, which the wrist then carries.
  carry(pose: LimbPose, frame: Frame) {
    const local = (v: Vec3): Vec3 => [0, 1, 2].map((c) => dot(v, column(pose.rotation, c))) as Vec3;
    this.tool = { center: local(sub(frame.center, pose.positions[0])), axes: frame.axes.map(local) as Axes };
  }
  // The working frame with the arm joints at q.
  frame(pose = this.fk(this.q)): Frame {
    const world = (v: Vec3): Vec3 =>
      [0, 1, 2].map((r) => dot(v, pose.rotation.slice(3 * r, 3 * r + 3) as Vec3)) as Vec3;
    return { center: add(pose.positions[0], world(this.tool.center)), axes: this.tool.axes.map(world) as Axes };
  }
  // Where a movement of the working frame starts when it continues the last one: where the frame was last asked to
  // stand, or where it is commanded once the arm has been posed another way. Near a joint's limit the commanded
  // frame misses what it is asked, trading the orientation it cannot reach for millimeters of position, and a
  // movement planned from the commanded frame gives up that trade at its start: two hands that hold one object
  // between them then shift it by as much. A movement measured from an object that one hand holds starts from
  // `frame()`, where the hand is.
  start(): Frame {
    const aimed = this.aimed;
    return aimed && aimed.tool === this.tool && aimed.q.every((v, j) => v === this.q[j]) ? aimed.frame : this.frame();
  }
  // Sets the fingers of the current movement for the Action period that starts at this tick and returns
  // where the working frame should stand when that period ends, which is where the tracker's segment ends.
  along(tick: number, period: number): Frame | undefined {
    const move = this.move;
    if (!move) return;
    const s = clamp((tick + period - move.start) / move.ticks, 0, 1);
    if (move.human) return this.alongHuman(move, move.human, s);
    const travel = ease(clamp((s - move.lead) / (1 - move.lead - move.tail), 0, 1));
    const center = add(move.from.center, scale(sub(move.to.center, move.from.center), travel));
    center[2] =
      move.from.center[2] +
      (move.apex - move.from.center[2]) * ease(Math.min(1, s / move.upBy)) -
      (move.apex - move.to.center[2]) * ease(clamp((s - move.downFrom) / (1 - move.downFrom), 0, 1));
    if (move.aside) {
      const { axis, apex, upBy, downFrom } = move.aside,
        off = apex * (ease(Math.min(1, s / upBy)) - ease(clamp((s - downFrom) / (1 - downFrom), 0, 1)));
      center[0] += off * axis[0];
      center[1] += off * axis[1];
    }
    // The hand turns after it has left an object and before it meets one, so its fingers do not sweep.
    const turn = ease(clamp((s - move.lead) / (move.turnBy - move.lead), 0, 1));
    const rho = scale(gibbs(move.from.axes, move.to.axes), turn);
    this.q.splice(7, 20, ...move.fingers(s));
    return { center, axes: move.from.axes.map((axis) => rotate(rho, axis)) as Axes };
  }
  // The reference of a movement in the human style at a fraction of its time.
  private alongHuman(move: Move, { skew, arched, tilt }: HumanCurve, time: number): Frame {
    const s = clamp(time + skew * time * (1 - time), 0, 1);
    const travel = ease(clamp((s - move.lead) / (1 - move.lead - move.tail), 0, 1));
    const center = add(move.from.center, scale(sub(move.to.center, move.from.center), travel));
    const z0 = move.from.center[2],
      z1 = move.to.center[2];
    if (arched) {
      // Where the hand arrives over its goal before the movement ends, the height goes on to the end without the
      // sideways travel, so the fingers come down around the goal.
      const u = move.lead === 0 && move.tail === 0 ? travel : ease(s),
        above = Math.max(0, move.apex - 0.5 * (z0 + z1)),
        apart = Math.abs(z1 - z0);
      const height =
        apart > 0.06 ? Math.min(above, Math.max(0.03, move.apex - Math.max(z0, z1) + 0.35 * apart)) : above;
      center[2] = z0 + (z1 - z0) * u + height * 4 * u * (1 - u) * (1 + tilt * (1 - 2 * u));
    } else
      center[2] =
        z0 +
        (move.apex - z0) * ease(Math.min(1, s / move.upBy)) -
        (move.apex - z1) * ease(clamp((s - move.downFrom) / (1 - move.downFrom), 0, 1));
    if (move.aside) {
      const { axis, apex, upBy, downFrom } = move.aside;
      // A stand-off that ends as it peaks is a bow over the way.
      const off =
        upBy === 0.5 && downFrom === 0.5
          ? apex * 4 * travel * (1 - travel)
          : apex * (ease(Math.min(1, s / upBy)) - ease(clamp((s - downFrom) / (1 - downFrom), 0, 1)));
      center[0] += off * axis[0];
      center[1] += off * axis[1];
    }
    const turn = ease(clamp((s - move.lead) / (move.turnBy - move.lead), 0, 1));
    const rho = scale(gibbs(move.from.axes, move.to.axes), turn);
    this.q.splice(7, 20, ...move.fingers(s));
    return { center, axes: move.from.axes.map((axis) => rotate(rho, axis)) as Axes };
  }
  // Moves the arm's commanded joints so that the working frame takes the reference: damped least squares
  // on position and orientation, with the spare degree of freedom drawn to a posture. A `bounded` step is no longer
  // than the arm's joints can take in an Action period.
  follow(
    reference: Frame,
    posture = this.move?.posture ?? this.elbow,
    pull = this.move?.pull ?? 0.02,
    holdWrist = this.human && !this.paired,
    bounded = false
  ) {
    // An orientation error of one radian weighs as much as 0.1 m.
    const reachM = 0.1,
      damping = 0.02 * 0.02;
    // Joints up to the forearm that their travel or the elbow's bound stopped. The step is solved again without
    // them, because the other joints would otherwise move as if those had followed, and the arm would run away
    // from its goal. The posture still draws them. The two wrist joints share a coupled limit, along which the
    // admission slides them.
    const held = [false, false, false, false, false, false, false];
    const before = this.q.slice(0, 7);
    for (let pass = 0; pass < 3; pass++) {
      const pose = this.fk(this.q),
        now = this.frame(pose);
      const [a, b, c] = now.axes.map((axis, i) => cross(axis, reference.axes[i]));
      const turn = scale(add(add(a, b), c), 0.5 * reachM);
      const error = [...sub(reference.center, now.center), ...turn];
      const full = pose.jacobian(now.center).map((row, r) => (r < 3 ? row : row.map((v) => v * reachM)));
      // In the human style, how far each held joint moved before it stopped, which the others then allow for.
      const moved = [0, 0, 0, 0, 0, 0, 0];
      for (;;) {
        const jacobian = full.map((row) => row.map((v, j) => (held[j] ? 0 : v)));
        const { lowerRad, upperRad, softLowerRad, softUpperRad } = this.admissionBounds;
        const softPush = (j: number) => {
          const sl = softLowerRad?.[j],
            su = softUpperRad?.[j],
            qj = this.q[j];
          if (su != null && qj > su) {
            const band = upperRad[j] - su,
              u = clamp((qj - su) / band, 0, 1);
            return -0.12 * u * u * band;
          }
          if (sl != null && qj < sl) {
            const band = sl - lowerRad[j],
              u = clamp((sl - qj) / band, 0, 1);
            return 0.12 * u * u * band;
          }
          return 0;
        };
        const drift = posture.map((v, j) =>
          held[j] && this.human ? moved[j] : held[j] && j >= 5 ? 0 : pull * (v - this.q[j]) + softPush(j)
        );
        const normal = jacobian.map((a, r) =>
          jacobian.map((b, c) => a.reduce((sum, v, j) => sum + v * b[j], 0) + (r === c ? damping : 0))
        );
        const known = this.human ? full : jacobian;
        const residual = error.map((e, r) => e - known[r].reduce((sum, v, j) => sum + v * drift[j], 0));
        const weights = solve(normal, residual);
        const step = drift.map((d, j) => d + jacobian.reduce((sum, row, r) => sum + row[j] * weights[r], 0));
        const limit = 0.15 / Math.max(0.15, ...step.map(Math.abs));
        const requested = this.q.slice(0, 7).map((v, j) => v + limit * step[j]);
        const admitted = this.admit(requested);
        // The elbow does not bend back past straight. From a nearly straight arm the least squares could
        // otherwise take the backward branch and wind the other joints to their limits.
        admitted[3] = Math.max(admitted[3], Math.min(0, this.q[3]));
        // For a coordinated pose, re-solve with saturated wrist axes held to avoid alternating position and rotation corrections.
        const stopped = admitted.map((v, j) => (j < 5 || holdWrist) && !held[j] && Math.abs(v - requested[j]) > 1e-9);
        if (!stopped.some(Boolean)) {
          this.q.splice(0, 7, ...admitted);
          break;
        }
        stopped.forEach((s, j) => {
          if (s) moved[j] = admitted[j] - this.q[j];
          held[j] ||= s;
        });
      }
    }
    if (bounded) {
      const share = Math.min(1, ...before.map((v, j) => this.longest[j] / Math.max(this.longest[j], Math.abs(this.q[j] - v))));
      if (share < 1) this.q.splice(0, 7, ...before.map((v, j) => v + share * (this.q[j] - v)));
    }
    this.aimed = { frame: reference, tool: this.tool, q: this.q.slice(0, 7) };
  }
  // The ticks a movement takes for no joint to exceed its speed: the ticks it has, or more where rehearsing it on the
  // model from the commanded joints shows a joint that would, up to `most` times as many. `armRadS` bounds the arm's
  // joints below their own limits, `handRadS` bounds the hand's, and `maxS` the duration. `pullFrom` is the pull a
  // movement starts with that comes to its own over the first quarter.
  pace(
    move: Move,
    period: number,
    hz: number,
    { armRadS = Infinity, handRadS, maxS = Infinity, most, pullFrom }: Pacing
  ): number {
    const { q, move: current, aimed } = this,
      dt = period / hz,
      rehearsed = { ...move };
    let peak = 0;
    this.q = [...q];
    this.move = rehearsed;
    for (let tick = move.start; tick < move.start + move.ticks; tick += period) {
      if (pullFrom !== undefined) rehearsed.pull = pullAt((tick + period - move.start) / move.ticks, pullFrom, move.pull);
      const before = [...this.q];
      this.follow(this.along(tick, period)!);
      this.q.forEach((v, j) => {
        const limit = j < 7 ? Math.min(0.84 * this.speeds[j], armRadS) : handRadS;
        peak = Math.max(peak, Math.abs(v - before[j]) / (dt * limit));
      });
    }
    this.q = q;
    this.move = current;
    this.aimed = aimed;
    if (peak <= 1) return move.ticks;
    return Math.max(move.ticks, Limb.ticks(Math.min(maxS, (move.ticks / hz) * Math.min(most, peak) + 0.05), hz, period));
  }
  // The arm posture that puts the working frame at a goal, solved from the posture the arm has now. The arm stays
  // as it is commanded.
  postureAt(goal: Frame) {
    const { q, aimed } = this;
    this.q = [...q];
    for (let i = 0; i < 150; i++) this.follow(goal, this.elbow, 0.02);
    const posture = this.q.slice(0, 7);
    this.q = q;
    this.aimed = aimed;
    return posture;
  }
  // Writes the commanded joints as targets, rounded to a microradian inside each joint's travel.
  issue(targets: Record<string, number>) {
    this.names.forEach((name, i) => {
      const joint = this.joints[i];
      targets[name] = clamp(Math.round(this.q[i] * 1e6) / 1e6, joint.lower, joint.upper);
    });
  }
  // The number of ticks nearest a duration that is a whole number of Action periods.
  static ticks(seconds: number, hz: number, period: number) {
    return Math.round((seconds * hz) / period) * period;
  }
}
