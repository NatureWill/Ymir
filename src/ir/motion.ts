import type { Vec3 } from '../sim/contract';
import {
  humanDuration,
  humanHome,
  onset,
  openingS,
  shapeFingers,
  shapeMove,
  warpTime,
  type HumanProfile,
} from './humanize';
import {
  add,
  arc,
  axesOf,
  clamp,
  cross,
  dot,
  ease,
  length,
  Limb,
  mix,
  rotate,
  scale,
  sub,
  turn,
  turned,
  unease,
  unit,
  type Axes,
  type Frame,
  type Move,
} from '../robot/limb';
import {
  clearanceM,
  closureAt,
  DIGITS,
  faces,
  gaps,
  grip,
  hold,
  hoverM,
  lean,
  pinch,
  preshapeM,
  squeeze,
  synergy,
} from '../robot/grip';
import { wuji } from '../robot/hands';
import { scripted, type Script, type Stage } from './script';
import type { TeacherContext } from './context';
import type { ActionSource, TeacherPhase } from '../sim/controllers/actions';

// Unified deterministic silky IR runtime and motion combinators shared by teacher policies
// and physical skills. Every operation uses sums, products, quotients, and square roots
// (Taylor-series trig) so Bun and browser hosts emit bit-identical joint trajectories.

export type { Axes, Frame, Move, Script, Stage, TeacherPhase };
export {
  add,
  arc,
  axesOf,
  clamp,
  cross,
  dot,
  ease,
  length,
  Limb,
  mix,
  rotate,
  scale,
  sub,
  turn,
  turned,
  unease,
  unit,
  clearanceM,
  closureAt,
  DIGITS,
  faces,
  gaps,
  grip,
  hold,
  hoverM,
  lean,
  pinch,
  preshapeM,
  squeeze,
  synergy,
  wuji,
};

// The middle of a container's interior on its floor, and the height of its rim.
export function interior(stage: Stage, container: string) {
  const pose = stage.object(container).pose,
    axes = axesOf(pose),
    [low, high] = stage.context.entryOf(container).interiorM!;
  const middle = add(
    pose.slice(0, 3) as Vec3,
    add(scale(axes[0], (low[0] + high[0]) / 2), scale(axes[1], (low[1] + high[1]) / 2))
  );
  return { floor: [middle[0], middle[1], pose[2] + low[2]] as Vec3, rim: pose[2] + high[2] };
}
// Whether an object's center lies in a container's interior, below its rim, and off the table.
export function inside(stage: Stage, name: string, container: string) {
  const pose = stage.object(container).pose,
    axes = axesOf(pose),
    object = stage.object(name),
    offset = sub(object.pose.slice(0, 3) as Vec3, pose.slice(0, 3) as Vec3),
    [low, high] = stage.context.entryOf(container).interiorM!;
  return (
    !object.table &&
    [0, 1, 2].every((k) => {
      const along = offset[0] * axes[k][0] + offset[1] * axes[k][1] + offset[2] * axes[k][2];
      return along > low[k] && along < high[k];
    })
  );
}
// Deterministic cosine and sine via 30-term Taylor series (bit-identical across Bun & browser).
export function cosSin(angleRad: number): [number, number] {
  let c = 0;
  let s = 0;
  let term = 1;
  for (let n = 0; n <= 30; n++) {
    const m = n % 4;
    if (m === 0) c += term;
    else if (m === 1) s += term;
    else if (m === 2) c -= term;
    else s -= term;
    term = (term * angleRad) / (n + 1);
  }
  return [c, s];
}

// Rotate vector v around unit axis given precomputed (cos, sin) — pure algebraic, no atan2 needed.
export function rotateCosSin(v: Vec3, axis: Vec3, c: number, s: number): Vec3 {
  const u = unit(axis);
  return add(add(scale(v, c), scale(cross(u, v), s)), scale(u, dot(u, v) * (1 - c)));
}

// Rotate vector v around unit axis by angleRad (Rodrigues formula via Taylor cosSin).
export function rotateAbout(v: Vec3, axis: Vec3, angleRad: number): Vec3 {
  const [c, s] = cosSin(angleRad);
  return rotateCosSin(v, axis, c, s);
}

// Transform a local-frame point into world coordinates using an object pose [x, y, z, qw, qx, qy, qz].
export function toWorld(pose: number[], localPoint: Vec3): Vec3 {
  return add(pose.slice(0, 3) as Vec3, turn(pose, localPoint));
}

// Rotate a 3D Frame around a world pivot point and unit axis by angleRad (optionally keeping fixed axes).
export function orbitFrame(frame: Frame, pivot: Vec3, axis: Vec3, angleRad: number, keepAxes = false): Frame {
  const rel = sub(frame.center, pivot);
  return {
    center: add(pivot, rotateAbout(rel, axis, angleRad)),
    axes: keepAxes
      ? frame.axes
      : [
          rotateAbout(frame.axes[0], axis, angleRad),
          rotateAbout(frame.axes[1], axis, angleRad),
          rotateAbout(frame.axes[2], axis, angleRad),
        ],
  };
}

// Orientation chord distance (2 * sin(theta / 2)) in [0, 2], pure algebraic.
export function chord(a: Axes, b: Axes): number {
  const trace = dot(a[0], b[0]) + dot(a[1], b[1]) + dot(a[2], b[2]);
  return Math.sqrt(Math.max(0, 3 - trace));
}

// First half of minimum-jerk curve: accelerates monotonically from v=0 to peak velocity at s=1.
// Useful for impact strokes (e.g., hammer downswing) that must not decelerate before contact.
export function easeAccel(s: number): number {
  return 2 * ease(0.5 * clamp(s, 0, 1));
}

// --- 1. First-Class Working Frames ---

export interface PointerFrameHandle {
  limb: Limb;
  at(center: Vec3, fingerDir: Vec3, palmNormal: Vec3): Frame;
}

// Configure a limb whose working frame sits on the pointing index fingertip:
// axes = [fingerDir, acrossTowardLittle, palmNormal].
export function createPointerLimb(stage: Stage, side: 'left' | 'right'): PointerFrameHandle {
  const limb = new Limb(
    side,
    stage.spec,
    stage.context.limbOf(['index_finger_tip', 'index_finger_distal', 'middle_finger_tip'])(side),
  );
  const q = [...limb.home.slice(0, 7), ...wuji.point];
  const pose = limb.fk(q);
  const [, tip, distal, middle] = pose.positions;
  const flat = limb.fk([...limb.home.slice(0, 7), ...wuji.point.map(() => 0)]).positions;
  const finger = unit(sub(tip, distal));
  const span = sub(flat[3], flat[1]);
  const across = unit(sub(span, scale(finger, dot(span, finger))));
  let palm = cross(finger, across);
  if (dot(palm, sub(middle, distal)) < 0) palm = scale(palm, -1);
  limb.carry(pose, { center: tip, axes: [finger, across, palm] });
  const handParity = dot(cross(finger, across), palm);
  const at = (center: Vec3, toward: Vec3, facing: Vec3): Frame => {
    const f = unit(toward);
    const p = unit(sub(facing, scale(f, dot(facing, f))));
    return { center, axes: [f, scale(cross(p, f), handParity), p] as Axes };
  };
  return { limb, at };
}

// Temporarily attach a custom world working frame (e.g., cup lip, mallet face, disc bottom)
// to the limb's wrist for the duration of `body`, then restore the previous working frame.
export function* withToolFrame<T>(limb: Limb, worldFrame: Frame, body: () => Script<T>): Script<T> {
  const prevPose = limb.fk(limb.q);
  const prevFrame = limb.frame(prevPose);
  limb.carry(prevPose, worldFrame);
  try {
    return yield* body();
  } finally {
    const restorePose = limb.fk(limb.q);
    // Compute where prevFrame now stands under current wrist pose via rigid transform.
    const dCenter = sub(prevFrame.center, prevPose.positions[0]);
    const localCenter: Vec3 = [0, 1, 2].map((c) =>
      dot(dCenter, [prevPose.rotation[c], prevPose.rotation[3 + c], prevPose.rotation[6 + c]]),
    ) as Vec3;
    const localAxes = prevFrame.axes.map((ax) =>
      [0, 1, 2].map((c) => dot(ax, [prevPose.rotation[c], prevPose.rotation[3 + c], prevPose.rotation[6 + c]])),
    ) as Axes;
    const worldVec = (v: Vec3): Vec3 =>
      [0, 1, 2].map((r) => dot(v, restorePose.rotation.slice(3 * r, 3 * r + 3) as Vec3)) as Vec3;
    limb.carry(restorePose, {
      center: add(restorePose.positions[0], worldVec(localCenter)),
      axes: localAxes.map(worldVec) as Axes,
    });
  }
}

// --- 2. Kinematics-Aware Auto-Timing ---

export interface AutoTimeOptions {
  minS?: number;
  maxS?: number;
  // Linear travel timing: baseS + secPerM * dist
  baseS?: number;
  secPerM?: number;
  // Peak joint angular speed bound (rad/s). Uses lightweight IK lookahead so arm joints never clip.
  maxJointRadS?: number;
  // Peak orientation chord turn rate (rad/s) over `(turnBy - lead)` fraction.
  maxTurnRadS?: number;
  turnBy?: number;
  lead?: number;
  // IK lookahead iteration budget (default 25 for Cartesian preview, 60 for joint-space glide).
  ikIters?: number;
  // Explicit override duration in seconds.
  durationS?: number;
}

// Preview arm IK solution, max joint swing, and pose residual without mutating `limb.q`.
export function previewArmSwing(limb: Limb, to: Frame, posture = limb.elbow, pull = 0.02, iters = 25): {
  q7: number[];
  maxSwing: number;
  posErrM: number;
  rotErr: number;
} {
  const saved = limb.q;
  limb.q = [...saved];
  for (let i = 0; i < iters; i++) limb.follow(to, posture, pull);
  const solvedFrame = limb.frame();
  const q7 = limb.q.slice(0, 7);
  const maxSwing = Math.max(...q7.map((v, j) => Math.abs(v - saved[j])));
  const posErrM = length(sub(to.center, solvedFrame.center));
  const rotErr = chord(to.axes, solvedFrame.axes);
  limb.q = saved;
  return { q7, maxSwing, posErrM, rotErr };
}

// Check whether `limb` can reach `to` within position & orientation chord tolerances.
export function canReach(
  limb: Limb,
  to: Frame,
  tol: { posM?: number; rotChord?: number; iters?: number } = {},
): boolean {
  const { posErrM, rotErr } = previewArmSwing(limb, to, limb.elbow, 0.02, tol.iters ?? 45);
  return posErrM <= (tol.posM ?? 0.005) && rotErr <= (tol.rotChord ?? 0.05);
}

// Compute the measured working frame of `limb` directly from current simulator joint positions.
export function measuredFrame(stage: Stage, limb: Limb): Frame {
  const joints = stage.context.world.joints();
  const q = limb.names.map((name) => joints[stage.spec.joints.findIndex((j) => j.name === name)]);
  return limb.frame(limb.fk(q));
}

// Compute a silky, velocity-safe minimum-jerk duration in seconds for reaching `to`.
export function autoDuration(limb: Limb, from: Frame, to: Frame, opts: AutoTimeOptions = {}): number {
  if (opts.durationS !== undefined) return Math.max(0.05, opts.durationS);
  const dist = length(sub(to.center, from.center));
  const baseS = opts.baseS ?? 0.6;
  const secPerM = opts.secPerM ?? 1.6;
  let dur = Math.max(opts.minS ?? 0.4, baseS + secPerM * dist);
  if (opts.maxJointRadS && opts.maxJointRadS > 0) {
    const { maxSwing } = previewArmSwing(limb, to, limb.elbow, 0.02, opts.ikIters ?? 25);
    // Minimum-jerk peak velocity is 1.875 * delta / T.
    dur = Math.max(dur, (1.875 * maxSwing) / opts.maxJointRadS);
  }
  if (opts.maxTurnRadS && opts.maxTurnRadS > 0) {
    const turnSpan = clamp((opts.turnBy ?? 0.85) - (opts.lead ?? 0), 0.1, 1);
    dur = Math.max(dur, (1.875 * chord(from.axes, to.axes)) / (turnSpan * opts.maxTurnRadS));
  }
  return opts.maxS !== undefined ? Math.min(opts.maxS, dur) : dur;
}

// Simulate a Cartesian `Move` on a cloned arm state to measure true peak arm joint speed along arched/aside paths,
// scaling `ticks` up (bounded by `maxScale`) when mid-arc speeds exceed the tracker limit so the arm never velocity-clips.
function paceMove(
  stage: Stage,
  limb: Limb,
  move: Move,
  limitRadS: number,
  maxS?: number,
  maxScale = 1.4,
  pullRamp?: { from: number; to: number },
): number {
  const savedQ = limb.q;
  const savedMove = limb.move;
  const period = stage.period;
  const dt = period / stage.hz;
  const simMove: Move = { ...move };
  limb.q = [...savedQ];
  limb.move = simMove;
  let fastest = 0;
  for (let tick = simMove.start; tick < simMove.start + simMove.ticks; tick += period) {
    if (pullRamp) {
      const s = clamp((tick + period - simMove.start) / simMove.ticks, 0, 1);
      simMove.pull = pullRamp.from + (pullRamp.to - pullRamp.from) * ease(Math.min(1, s / 0.25));
    }
    const prev = limb.q.slice(0, 7);
    const ref = limb.along(tick, period);
    if (ref) limb.follow(ref);
    for (let j = 0; j < 7; j++) {
      const rate = Math.abs(limb.q[j] - prev[j]) / dt;
      if (rate > fastest) fastest = rate;
    }
  }
  limb.q = savedQ;
  limb.move = savedMove;
  if (fastest <= limitRadS) return move.ticks;
  const scaleFactor = Math.min(maxScale, fastest / limitRadS);
  const scaledS = (move.ticks / stage.hz) * scaleFactor + 0.05;
  return stage.ticks(maxS !== undefined ? Math.min(maxS, scaledS) : scaledS);
}

// --- 3. Silky Motion Primitives (Glide, Orbit, Follow, Home) ---

export interface ArcSpec {
  lead?: number;
  above?: number;
  tail?: number;
  over?: number;
  peak?: number;
}

export interface GlideOptions extends AutoTimeOptions {
  arc?: ArcSpec | ((from: Frame) => ReturnType<typeof arc>);
  aside?: { axis: Vec3; apex: number; upBy: number; downFrom: number };
  // Co-articulated finger trajectory on s in [0, 1]:
  // - function: custom (s) => 20 hand joints
  // - target array: smooth ease from current fingers to target over `fingersBy` (default 0.6)
  // - preshape: two-phase human preshape (open to `wide` by `peakAt`, then close to `ready` by 1.0)
  fingers?:
    | ((s: number) => number[])
    | number[]
    | { wide: number[]; ready: number[]; peakAt?: number };
  fingersBy?: number;
  // Plan in joint space (smooth minimum-jerk over 7 arm joints) instead of Cartesian SE(3).
  space?: 'cartesian' | 'joint';
  // Start from `limb.start()` (chained planned endpoint) to prevent near-limit jumps.
  chained?: boolean;
  // Another hand moves on the same timeline, as `sync` sets it: the human style then varies neither hand's pace.
  together?: boolean;
  posture?: number[];
  pull?: number;
}

function buildFingersCurve(limb: Limb, spec: GlideOptions['fingers'], fingersBy = 0.6): (s: number) => number[] {
  const start = limb.q.slice(7);
  if (!spec) return () => start;
  if (typeof spec === 'function') return spec;
  if (Array.isArray(spec)) {
    const by = clamp(fingersBy, 0.1, 1);
    return (s) => mix(start, spec, ease(Math.min(1, s / by)));
  }
  const peakAt = clamp(spec.peakAt ?? 0.62, 0.2, 0.9);
  return (s) =>
    s < peakAt
      ? mix(start, spec.wide, ease(s / peakAt))
      : mix(spec.wide, spec.ready, ease((s - peakAt) / (1 - peakAt)));
}

export type TargetFrame = Frame | { center: Vec3; axes?: Axes };

// Build a prepared Move object (also used by `sync` to align two hands on one shared timeline).
export function planGlide(stage: Stage, limb: Limb, target: TargetFrame, opts: GlideOptions = {}): {
  ticks: number;
  startMove: (startTick: number, sharedTicks?: number) => void;
  space: 'cartesian' | 'joint';
  jointGoal?: number[];
  jointStart?: number[];
  fingersCurve: (s: number) => number[];
} {
  const from = opts.chained ? limb.start() : limb.frame();
  const to: Frame = { center: target.center, axes: target.axes ?? from.axes };
  const posture = opts.posture ?? limb.elbow;
  const pull = opts.pull ?? 0.02;
  const turnBy = opts.turnBy ?? 0.85;
  const lead = typeof opts.arc === 'function' ? opts.arc(from).lead : opts.arc?.lead ?? 0;
  const { human } = stage;
  if (opts.together) limb.paired = true;
  let durS = autoDuration(limb, from, to, { ...opts, turnBy, lead });
  let fingersCurve = buildFingersCurve(limb, opts.fingers, opts.fingersBy);
  if (human && opts.durationS === undefined) {
    const distanceM = length(sub(to.center, from.center));
    durS = Math.min(opts.maxS ?? Infinity, humanDuration(human, durS, distanceM, stage.seconds, { together: opts.together }));
  }
  if (human && opts.fingers && typeof opts.fingers !== 'function') fingersCurve = shapeFingers(human, fingersCurve);
  const ticks = stage.ticks(durS);

  if (opts.space === 'joint') {
    const jointStart = limb.q.slice(0, 7);
    const { q7: jointGoal } = previewArmSwing(limb, to, posture, pull, opts.ikIters ?? 60);
    return {
      ticks,
      space: 'joint',
      jointStart,
      jointGoal,
      fingersCurve,
      startMove: (startTick, sharedTicks) => {
        const total = sharedTicks ?? ticks;
        limb.move = undefined;
        stage.work(limb, {
          before: (tick) => {
            const time = clamp((tick + stage.period - startTick) / total, 0, 1);
            const s = human ? warpTime(time, human.skew) : time;
            const u = ease(s);
            for (let j = 0; j < 7; j++) limb.q[j] = jointStart[j] + (jointGoal[j] - jointStart[j]) * u;
            limb.q.splice(7, 20, ...fingersCurve(s));
          },
        });
      },
    };
  }

  const profile =
    typeof opts.arc === 'function'
      ? opts.arc(from)
      : arc(
          from.center[2],
          to.center[2],
          opts.arc?.lead ?? 0,
          opts.arc?.above ?? 0,
          opts.arc?.tail ?? 0,
          opts.arc?.over ?? 0,
          opts.arc?.peak ?? -Infinity,
        );

  const baseMove: Move = {
    start: stage.tick,
    ticks,
    from,
    to,
    ...profile,
    turnBy,
    ...(opts.aside && { aside: opts.aside }),
    fingers: fingersCurve,
    posture,
    pull,
  };
  const pullRamp = pull > 0.02 ? { from: 0.02, to: pull } : undefined;
  if (human)
    shapeMove(human, limb, baseMove, {
      chained: opts.chained,
      together: opts.together,
      strict: typeof opts.arc === 'function' || opts.durationS !== undefined,
    });
  const pacedTicks =
    opts.durationS !== undefined
      ? ticks
      : human
        ? stage.paced(human, limb, baseMove, { maxJointRadS: opts.maxJointRadS, maxS: opts.maxS, pullFrom: pullRamp?.from })
        : opts.maxJointRadS && opts.maxJointRadS >= 2.4
          ? paceMove(stage, limb, baseMove, opts.maxJointRadS, opts.maxS, 1.4, pullRamp)
          : ticks;

  return {
    ticks: pacedTicks,
    space: 'cartesian',
    fingersCurve,
    startMove: (startTick, sharedTicks) => {
      const total = sharedTicks ?? pacedTicks;
      const move: Move = {
        ...baseMove,
        start: startTick,
        ticks: total,
        pull: pullRamp ? pullRamp.from : pull,
      };
      limb.move = move;
      stage.work(
        limb,
        pullRamp
          ? {
              before: (tick) => {
                const s = clamp((tick + stage.period - startTick) / total, 0, 1);
                move.pull = pullRamp.from + (pullRamp.to - pullRamp.from) * ease(Math.min(1, s / 0.3));
              },
            }
          : {},
      );
    },
  };
}

// Silky point-to-point movement with kinematics-aware auto-timing, arc envelope, and co-articulated fingers.
export function* glide(stage: Stage, limb: Limb, to: TargetFrame, opts: GlideOptions = {}): Script {
  const plan = planGlide(stage, limb, to, opts);
  const startTick = stage.tick;
  plan.startMove(startTick);
  try {
    if (plan.space === 'joint') {
      const end = startTick + plan.ticks + stage.period;
      while (stage.tick < end) yield;
      return;
    }
    yield* stage.arrived(limb);
  } finally {
    limb.move = undefined;
    stage.work(limb);
  }
}

// Follow an arbitrary parametric SE(3) path `path(s)` for s in [0, 1] over `durationS`.
export function* follow(
  stage: Stage,
  limb: Limb,
  path: (s: number) => Frame,
  durationS: number,
  opts: { easeMode?: 'full' | 'accel' | 'linear'; posture?: number[]; pull?: number; fingers?: (s: number) => number[] } = {},
): Script {
  const since = stage.tick;
  const ticks = stage.ticks(Math.max(0.05, durationS));
  const posture = opts.posture ?? limb.elbow;
  const pull = opts.pull ?? 0.02;
  const curve =
    opts.easeMode === 'linear' ? (s: number) => s : opts.easeMode === 'accel' ? easeAccel : ease;
  limb.move = undefined;
  stage.work(limb, {
    before: (tick) => {
      const s = clamp((tick + stage.period - since) / ticks, 0, 1);
      if (opts.fingers) limb.q.splice(7, 20, ...opts.fingers(s));
      limb.follow(path(curve(s)), posture, pull, undefined, limb.human);
    },
  });
  try {
    while (stage.tick < since + ticks + stage.period) yield;
  } finally {
    stage.work(limb);
  }
}

// Rotate the limb's working frame smoothly around a world pivot and axis by `angleRad`.
// Unifies hinged lids, doors, pouring around a cup lip, hammer swings, and levers.
export function* orbit(
  stage: Stage,
  limb: Limb,
  opts: {
    pivot: Vec3;
    axis: Vec3;
    angleRad: number;
    keepAxes?: boolean;
    durationS?: number;
    maxRateRadS?: number;
    easeMode?: 'full' | 'accel' | 'linear';
    chained?: boolean;
    posture?: number[];
    pull?: number;
    fingers?: (s: number) => number[];
  },
): Script {
  const start = opts.chained ? limb.start() : limb.frame();
  const uAxis = unit(opts.axis);
  const absA = Math.abs(opts.angleRad);
  const durS =
    opts.durationS ??
    Math.max(0.25, opts.maxRateRadS ? (1.875 * absA) / opts.maxRateRadS : 0.4 + 0.9 * absA);
  yield* follow(
    stage,
    limb,
    (u) => orbitFrame(start, opts.pivot, uAxis, opts.angleRad * u, opts.keepAxes === true),
    durS,
    { easeMode: opts.easeMode, posture: opts.posture, pull: opts.pull, fingers: opts.fingers },
  );
}

export interface HomeOptions {
  clearZ?: number;
  durationS?: number;
  maxJointRadS?: number;
  maxTurnRadS?: number;
  space?: 'cartesian' | 'joint';
  lead?: number;
  tail?: number;
  over?: number;
  aside?: { axis: Vec3; apex: number; upBy: number; downFrom: number };
  // Target finger posture at home (defaults to `limb.home.slice(7)`).
  fingers?: number[];
}

// Compute the duration for returning `limb` home (shared by `home` and `syncHome`).
function homeDurationS(limb: Limb, opts: HomeOptions): number {
  if (opts.durationS !== undefined) return Math.max(0.05, opts.durationS);
  const from = limb.frame();
  const to = limb.frame(limb.fk(limb.home));
  let dur = 0.9 + 1.8 * length(sub(to.center, from.center));
  const jointLimit = opts.maxJointRadS ?? 2.45;
  if (jointLimit > 0) {
    const swing = Math.max(...limb.q.slice(0, 7).map((v, j) => Math.abs(v - limb.home[j])));
    dur = Math.max(dur, (1.875 * swing) / jointLimit);
  }
  if (opts.maxTurnRadS && opts.maxTurnRadS > 0) {
    const turnSpan = clamp(1 - (opts.lead ?? 0.22), 0.1, 1);
    dur = Math.max(dur, (1.875 * chord(from.axes, to.axes)) / (turnSpan * opts.maxTurnRadS));
  }
  return dur;
}

// Smoothly lift clear and unwind a limb back to its home posture and resting fingers.
export function* home(stage: Stage, limb: Limb, opts: HomeOptions = {}): Script {
  const { human } = stage;
  const targetHomeQ = human
    ? humanHome(human, limb, opts.fingers)
    : [...limb.home.slice(0, 7), ...(opts.fingers ?? limb.home.slice(7))];
  const homeArm = targetHomeQ.slice(0, 7);
  const homeFingers = targetHomeQ.slice(7);
  const from = limb.frame();
  const to = limb.frame(limb.fk(human ? targetHomeQ : limb.home));
  const startFingers = limb.q.slice(7);
  let durS = homeDurationS(limb, opts);
  if (human)
    durS = humanDuration(human, durS, length(sub(to.center, from.center)), stage.seconds, {
      stated: opts.durationS !== undefined,
    });
  let ticks = stage.ticks(durS);
  const startTick = stage.tick;

  if (opts.space === 'joint') {
    const startQ = limb.q.slice(0, 7);
    limb.move = undefined;
    const end = startTick + ticks;
    stage.work(limb, {
      before: (tick) => {
        const time = clamp((tick + stage.period - startTick) / ticks, 0, 1);
        const s = human ? warpTime(time, human.skew) : time;
        const u = ease(s);
        for (let j = 0; j < 7; j++) limb.q[j] = startQ[j] + (homeArm[j] - startQ[j]) * u;
        limb.q.splice(7, 20, ...mix(startFingers, homeFingers, ease(Math.min(1, s / 0.7))));
      },
      after: (tick) => {
        if (tick >= end) limb.q = [...targetHomeQ];
      },
    });
    try {
      while (stage.tick < end + stage.period) yield;
    } finally {
      stage.rest(limb);
    }
    return;
  }

  const above = opts.clearZ !== undefined ? Math.max(0.02, opts.clearZ - from.center[2]) : 0.03;
  const pullRamp = { from: 0, to: 0.08 };
  const move: Move = {
    start: startTick,
    ticks,
    from,
    to,
    ...arc(from.center[2], to.center[2], opts.lead ?? 0.22, above, opts.tail ?? 0, opts.over ?? 0),
    turnBy: 1,
    ...(opts.aside && { aside: opts.aside }),
    fingers: (s) => mix(startFingers, homeFingers, ease(Math.min(1, s / 0.7))),
    posture: homeArm,
    pull: pullRamp.from,
  };
  if (human) {
    move.fingers = shapeFingers(human, move.fingers);
    shapeMove(human, limb, move);
    if (opts.durationS === undefined)
      ticks = move.ticks = stage.paced(human, limb, { ...move, pull: pullRamp.to }, {
        maxJointRadS: opts.maxJointRadS,
        most: 2.5,
        pullFrom: pullRamp.from,
      });
  } else if (opts.durationS === undefined) {
    const jointLimit = Math.max(opts.maxJointRadS ?? 0, 2.45);
    ticks = move.ticks = paceMove(stage, limb, move, jointLimit, undefined, 1.35, pullRamp);
  }
  limb.move = move;
  const end = move.start + move.ticks;
  stage.work(limb, {
    before: (tick) => {
      const s = clamp((tick + stage.period - startTick) / move.ticks, 0, 1);
      move.pull = pullRamp.from + (pullRamp.to - pullRamp.from) * ease(Math.min(1, s / 0.25));
    },
    after: (tick) => {
      const s = clamp((tick + stage.period - startTick) / move.ticks, 0, 1);
      if (s > 0.82) {
        const blend = ease(clamp((s - 0.82) / 0.18, 0, 1));
        for (let j = 0; j < 7; j++) limb.q[j] += (homeArm[j] - limb.q[j]) * blend;
      }
      if (tick >= end) limb.q = [...targetHomeQ];
    },
  });
  try {
    while (stage.tick < end + stage.period) yield;
  } finally {
    stage.rest(limb);
  }
}

// Synchronize returning multiple limbs home on one shared timeline.
export function* syncHome(stage: Stage, limbs: Limb[], opts: HomeOptions = {}): Script {
  const sharedDurationS = Math.max(...limbs.map((l) => homeDurationS(l, opts)));
  yield* par(...limbs.map((l) => home(stage, l, { ...opts, durationS: sharedDurationS })));
}

// --- 4. Tactile Primitives (Per-Digit Contact-Latched Squeeze & Two-Stage Soft Release) ---

export type HandSynergyFn = (closure: number[], met: (number | undefined)[]) => number[];

export interface ConformState {
  closure: number[];
  met: (number | undefined)[];
  around: boolean;
  synergy?: HandSynergyFn;
}

export interface ConformResult {
  held: boolean;
  state: ConformState;
}

// Close each selected digit independently along a grasp synergy until its own pad touches
// `object` for 2 consecutive decisions, latch `met[d]`, then press `+press` past first contact.
export function* conform(
  stage: Stage,
  limb: Limb,
  opts: {
    object: string;
    startClosure?: number[];
    digits?: boolean[];
    // Scalar or per-digit press past first contact (defaults to grip.squeeze = 0.3).
    press?: number | number[];
    maxClosure?: number;
    ratePerS?: number;
    timeoutS?: number;
    around?: boolean;
    // Optional custom synergy mapper (e.g., 3-finger tucked ring/pinky or wide clasp).
    synergy?: HandSynergyFn;
    // 'live' (default): require live opposing contact on final tick; 'latched': succeed once thumb + opposing digit latched & pressed.
    holdMode?: 'live' | 'latched';
  },
): Script<ConformResult> {
  const since = stage.tick;
  const dt = stage.period / stage.hz;
  const around = opts.around ?? true;
  const pressVec =
    typeof opts.press === 'number'
      ? DIGITS.map(() => opts.press as number)
      : opts.press ?? DIGITS.map(() => squeeze);
  const maxClosure = opts.maxClosure ?? 1.5;
  const { human } = stage;
  const rate = (opts.ratePerS ?? 2.0) * (human ? 0.78 : 1);
  const holdMode = opts.holdMode ?? 'live';
  const timeoutTicks = stage.hz * (opts.timeoutS ?? 1.5) * (human ? 1.25 : 1);
  const activeDigits = opts.digits ?? DIGITS.map(() => true);
  const closure = opts.startClosure ? [...opts.startClosure] : DIGITS.map(() => 0);
  const ready = [...closure];
  const met: (number | undefined)[] = [];
  const streak = DIGITS.map(() => false);
  const limit = (d: number) => (activeDigits[d] ? (met[d] ?? maxClosure - pressVec[d]) + pressVec[d] : ready[d]);
  const postureOf: HandSynergyFn = opts.synergy ?? ((c, m) => grip(c, m, around, limb.hand));

  stage.work(limb, {
    before: (tick) => {
      const speed = human ? rate * onset((tick + stage.period - since) / stage.hz) : rate;
      for (let d = 0; d < 5; d++) closure[d] = Math.min(closure[d] + speed * dt, limit(d));
      limb.q.splice(7, 20, ...postureOf(closure, met));
    },
  });

  try {
    for (;;) {
      yield;
      const touched = stage.touched(limb, opts.object);
      for (let d = 0; d < 5; d++) {
        if (touched[d] && streak[d]) met[d] ??= closure[d];
        streak[d] = touched[d];
      }
      const holds =
        holdMode === 'latched'
          ? met[0] !== undefined && met.slice(1).some((m) => m !== undefined)
          : touched[0] && touched.slice(1).some(Boolean);
      if (closure.every((c, d) => c >= limit(d)) && met[0] !== undefined && holds) {
        return { held: true, state: { closure, met, around, synergy: opts.synergy } };
      }
      if (stage.tick - since > timeoutTicks) {
        return { held: false, state: { closure, met, around, synergy: opts.synergy } };
      }
    }
  } finally {
    stage.work(limb);
  }
}

// Two-stage soft release: first ease finger press back to first-contact `met[d]` over `easeS`
// so no digit flicks the object, then open monotonically to `min(closure[d], openTo[d])` over `openS`.
export function* unpress(
  stage: Stage,
  limb: Limb,
  state: ConformState,
  opts: {
    easeS?: number;
    openS?: number;
    openTo?: number | number[];
    synergy?: HandSynergyFn;
    clearObject?: { name: string; timeoutS?: number; limbOnly?: boolean };
  } = {},
): Script {
  const easeS = opts.easeS ?? 0.15;
  const openS = opts.openS ?? 0.25;
  const startClosure = [...state.closure];
  const relaxed = startClosure.map((c, d) => (state.met[d] !== undefined ? Math.min(c, state.met[d]!) : c));
  const rawOpen =
    typeof opts.openTo === 'number'
      ? DIGITS.map(() => opts.openTo as number)
      : opts.openTo ?? DIGITS.map(() => 0);
  const targetOpen = rawOpen.map((v, d) => Math.min(relaxed[d], v));
  const postureOf: HandSynergyFn = opts.synergy ?? state.synergy ?? ((c, m) => grip(c, m, state.around, limb.hand));

  try {
    if (easeS > 0) {
      const startTick = stage.tick;
      const ticks = stage.ticks(easeS);
      stage.work(limb, {
        before: (tick) => {
          const u = ease(clamp((tick + stage.period - startTick) / ticks, 0, 1));
          const cur = mix(startClosure, relaxed, u);
          limb.q.splice(7, 20, ...postureOf(cur, state.met));
        },
      });
      while (stage.tick < startTick + ticks + stage.period) yield;
    }

    if (openS > 0) {
      const startTick = stage.tick;
      const openQ = postureOf(targetOpen, []);
      const fromQ = limb.q.slice(7);
      const ticks = stage.ticks(stage.human ? Math.max(1.3 * openS, openingS(stage.human, fromQ, openQ)) : openS);
      stage.work(limb, {
        before: (tick) => {
          const u = ease(clamp((tick + stage.period - startTick) / ticks, 0, 1));
          limb.q.splice(7, 20, ...mix(fromQ, openQ, u));
        },
      });
      while (stage.tick < startTick + ticks + stage.period) yield;
    }
    stage.work(limb);
    if (opts.clearObject) {
      const { name, timeoutS = 0.5, limbOnly = true } = opts.clearObject;
      yield* stage.until(
        () =>
          limbOnly
            ? !stage.object(name).robot.some((g) => g.startsWith(limb.prefix))
            : !stage.object(name).robot.length,
        timeoutS,
      );
    }
  } finally {
    stage.work(limb);
  }
}

// --- 5. Continuous Closed-Loop Servo Laws ---

// Run a continuous 30 Hz / 60 Hz closed-loop law until `step` returns a defined value or timeout expires.
export function* servo<T>(
  stage: Stage,
  limb: Limb,
  step: (elapsedS: number, dtS: number) => { frame?: Frame; fingers?: number[]; done?: T },
  opts: { timeoutS?: number; posture?: number[]; pull?: number; fallback?: T } = {},
): Script<T | undefined> {
  const since = stage.tick;
  const dtS = stage.period / stage.hz;
  const timeoutTicks = opts.timeoutS !== undefined ? stage.hz * opts.timeoutS : Infinity;
  const posture = opts.posture ?? limb.elbow;
  const pull = opts.pull ?? 0.02;
  let result: T | undefined;
  let finished = false;
  limb.move = undefined;

  stage.work(limb, {
    before: (tick) => {
      if (finished) return;
      const elapsedS = (tick - since) / stage.hz;
      const out = step(elapsedS, dtS);
      if (out.fingers) limb.q.splice(7, 20, ...out.fingers);
      if (out.frame) limb.follow(out.frame, posture, pull, undefined, limb.human);
      if (out.done !== undefined) {
        result = out.done;
        finished = true;
      }
    },
  });

  try {
    while (!finished && stage.tick - since < timeoutTicks) yield;
  } finally {
    stage.work(limb);
  }
  return finished ? result : opts.fallback;
}

// Lower smoothly at `speedMS` (default 40 mm/s) with optional XY steering or spiral search until `stopWhen()`.
export function* descendUntil(
  stage: Stage,
  limb: Limb,
  opts: {
    speedMS?: number;
    maxDepthM?: number;
    chained?: boolean;
    // If true, clamp Z at maxDepthM and keep waiting for `stopWhen()` until `timeoutS` instead of exiting immediately.
    holdAtDepth?: boolean;
    steerXY?: () => [number, number] | undefined;
    spiral?: { radiusM: number; freqHz: number };
    stopWhen: () => boolean;
    timeoutS?: number;
  },
): Script<boolean> {
  const speed = opts.speedMS ?? 0.04;
  const maxDepth = opts.maxDepthM ?? 0.15;
  const origin = opts.chained ? limb.start() : limb.frame();
  let z = origin.center[2];
  let cx = origin.center[0];
  let cy = origin.center[1];
  const ok = yield* servo<boolean>(
    stage,
    limb,
    (elapsedS, dtS) => {
      if (opts.stopWhen()) return { done: true };
      const nextZ = z - speed * dtS;
      if (origin.center[2] - nextZ > maxDepth) {
        if (!opts.holdAtDepth) return { done: false };
        z = origin.center[2] - maxDepth;
      } else {
        z = nextZ;
      }
      const steer = opts.steerXY?.();
      if (steer) {
        cx += clamp(steer[0], -0.004, 0.004);
        cy += clamp(steer[1], -0.004, 0.004);
      }
      let sx = 0;
      let sy = 0;
      if (opts.spiral) {
        const ramp = clamp(elapsedS / 0.8, 0, 1);
        const angle = 2 * Math.PI * opts.spiral.freqHz * elapsedS;
        const [c, s] = cosSin(angle % (2 * Math.PI));
        sx = opts.spiral.radiusM * ramp * c;
        sy = opts.spiral.radiusM * ramp * s;
      }
      return { frame: { center: [cx + sx, cy + sy, z], axes: origin.axes } };
    },
    { timeoutS: opts.timeoutS ?? maxDepth / Math.max(0.005, speed) + 1.0, fallback: false },
  );
  return ok === true;
}

// --- 6. Structured Concurrency, Synchronization & Guards ---

// Hold current commanded pose cleanly for `seconds`.
export function* dwell(stage: Stage, seconds: number): Script {
  if (seconds <= 0) return;
  const end = stage.tick + stage.hz * seconds;
  while (stage.tick < end) yield;
}

// Wait until arm tracking lag settles within `tolM` (default 5 mm) or `timeoutS` elapses.
export function* settle(stage: Stage, limb: Limb, tolM = 0.005, timeoutS = 0.3): Script<boolean> {
  return yield* stage.until(() => stage.lag(limb) < tolM, timeoutS);
}

// Stateful debounced opposing-contact loss guard for `race(...)`: returns true once thumb + opposing finger
// contact with `object` has been absent for `maxLost` consecutive decisions.
export function lostGrasp(stage: Stage, limb: Limb, object: string, maxLost = 6): () => boolean {
  let lost = 0;
  return () => {
    const touched = stage.touched(limb, object);
    if (touched[0] && touched.slice(1).some(Boolean)) lost = 0;
    else lost++;
    return lost >= maxLost;
  };
}

type ScriptValue<S> = S extends Script<infer T> ? T : never;

// Run 2+ task coroutines side by side until all finish, returning a tuple of their return values.
export function* par<T extends readonly Script<unknown>[]>(
  ...tasks: T
): Script<{ [K in keyof T]: ScriptValue<T[K]> }> {
  const done = tasks.map(() => false);
  const values = new Array<unknown>(tasks.length);
  try {
    for (;;) {
      let remaining = 0;
      for (let i = 0; i < tasks.length; i++) {
        if (!done[i]) {
          const step = tasks[i].next();
          if (step.done) {
            done[i] = true;
            values[i] = step.value;
          } else {
            remaining++;
          }
        }
      }
      if (remaining === 0) return values as { [K in keyof T]: ScriptValue<T[K]> };
      yield;
    }
  } finally {
    for (let i = 0; i < tasks.length; i++) {
      if (!done[i]) tasks[i].return?.(undefined);
    }
  }
}

// Run a body coroutine guarded by a predicate checked every decision tick.
// Immediately aborts AND runs inner `finally` cleanup (`body.return?.()`) if `guard()` becomes true.
export function* race<T>(
  body: Script<T>,
  guard: () => boolean,
): Script<{ aborted: true } | { aborted: false; value: T }> {
  let finished = false;
  try {
    for (;;) {
      if (guard()) {
        body.return?.(undefined as unknown as T);
        finished = true;
        return { aborted: true };
      }
      const step = body.next();
      if (step.done) {
        finished = true;
        return { aborted: false, value: step.value };
      }
      yield;
    }
  } finally {
    if (!finished) body.return?.(undefined as unknown as T);
  }
}

// Synchronize two or more limbs onto ONE shared timeline (start tick + max duration).
export function* sync(
  stage: Stage,
  moves: { limb: Limb; to: TargetFrame; opts?: GlideOptions }[],
): Script {
  const plans = moves.map((m) => ({ limb: m.limb, plan: planGlide(stage, m.limb, m.to, { ...m.opts, together: true }) }));
  const sharedTicks = Math.max(...plans.map((p) => p.plan.ticks));
  const startTick = stage.tick;
  for (const { plan } of plans) plan.startMove(startTick, sharedTicks);
  const end = startTick + sharedTicks + stage.period;
  try {
    while (stage.tick < end) yield;
  } finally {
    for (const { limb } of plans) {
      limb.move = undefined;
      stage.work(limb);
    }
  }
}

// Retry an attempt up to `maxAttempts` times with an optional recovery routine between failures.
export function* retry(
  maxAttempts: number,
  attempt: (index: number) => Script<boolean>,
  recover?: (index: number) => Script<void>,
): Script<boolean> {
  for (let i = 0; i < maxAttempts; i++) {
    if (yield* attempt(i)) return true;
    if (recover && i + 1 < maxAttempts) yield* recover(i);
  }
  return false;
}

// Named step helper with automatic phase/telemetry recording.
export function step<T>(
  stage: Stage,
  name: string,
  phase: TeacherPhase,
  body: Script<T>,
  notes?: (result: T) => Record<string, unknown>,
): Script<T> {
  return stage.step(name, phase, body, notes);
}

// A script that stands still for a moment in its last posture, as the human style ends one, within the episode's time.
function* thenStill(stage: Stage, human: HumanProfile, script: Script<unknown>): Script<unknown> {
  const out = yield* script;
  stage.finished = true;
  yield* dwell(stage, Math.min(human.tailS, human.horizonS - stage.seconds - 0.1));
  return out;
}

// Wrap a unified IR coroutine program directly as a deterministic Ymir ActionSource (Teacher),
// with optional synchronous constructor-time goal/context validation.
export function irTeacher(
  script: (stage: Stage) => Script<unknown>,
  validate?: (context: TeacherContext) => void,
): (context: TeacherContext) => ActionSource {
  const factory = scripted((stage) =>
    stage.human ? thenStill(stage, stage.human, script(stage)) : script(stage),
  );
  if (!validate) return factory;
  return (context: TeacherContext) => {
    validate(context);
    return factory(context);
  };
}
