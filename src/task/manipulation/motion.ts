import { type Vec3 } from '../../sim/contract';
import { add, clamp, cross, dot, ease, length, scale, sub, turned, type Axes, type Frame } from '../teachers/limb';
import type { LimbPose } from '../../sim/measurement';
import type { TeleopLimb } from './hand';
import { type ManipulationIntent, type SpeedProfile } from './action';

export const DEG = Math.PI / 180;
export const PROFILE_PARAMS: Record<
  SpeedProfile,
  { vMax: number; aMax: number; wMax: number; alphaMax: number; arcSpeed: number; stallM: number }
> = {
  creep: { vMax: 0.032, aMax: 0.28, wMax: 28, alphaMax: 160, arcSpeed: 0.38, stallM: 0.028 },
  slow: { vMax: 0.09, aMax: 0.68, wMax: 60, alphaMax: 320, arcSpeed: 0.68, stallM: 0.038 },
  normal: { vMax: 0.24, aMax: 1.65, wMax: 125, alphaMax: 620, arcSpeed: 1.0, stallM: 0.05 },
  fast: { vMax: 0.46, aMax: 3.0, wMax: 205, alphaMax: 920, arcSpeed: 1.55, stallM: 0.068 },
};

export const rotX = (rad: number): Axes => {
  const c = Math.cos(rad),
    s = Math.sin(rad);
  return [
    [1, 0, 0],
    [0, c, s],
    [0, -s, c],
  ];
};
export const rotY = (rad: number): Axes => {
  const c = Math.cos(rad),
    s = Math.sin(rad);
  return [
    [c, 0, -s],
    [0, 1, 0],
    [s, 0, c],
  ];
};
export const rotZ = (rad: number): Axes => {
  const c = Math.cos(rad),
    s = Math.sin(rad);
  return [
    [c, s, 0],
    [-s, c, 0],
    [0, 0, 1],
  ];
};

export function wrapYaw(deg: number) {
  let d = (((deg + 180) % 360) + 360) % 360 - 180;
  if (d === -180 && deg > 0) d = 180;
  return d;
}

export function axesAngleRad(from: Axes, to: Axes) {
  const r00 = to[0][0] * from[0][0] + to[1][0] * from[1][0] + to[2][0] * from[2][0];
  const r11 = to[0][1] * from[0][1] + to[1][1] * from[1][1] + to[2][1] * from[2][1];
  const r22 = to[0][2] * from[0][2] + to[1][2] * from[1][2] + to[2][2] * from[2][2];
  return Math.acos(clamp((r00 + r11 + r22 - 1) * 0.5, -1, 1));
}
export function stepAxes(from: Axes, to: Axes, maxRad: number): Axes {
  const r = (row: number, col: number) =>
    to[0][row] * from[0][col] + to[1][row] * from[1][col] + to[2][row] * from[2][col];
  const angle = Math.acos(clamp((r(0, 0) + r(1, 1) + r(2, 2) - 1) * 0.5, -1, 1));
  if (angle <= maxRad || angle < 1e-6) return to;
  const axis: Vec3 = [r(2, 1) - r(1, 2), r(0, 2) - r(2, 0), r(1, 0) - r(0, 1)];
  // For a half turn the skew part vanishes. The longest column of R + I still gives the axis.
  if (length(axis) < 1e-6) {
    const i = [0, 1, 2].reduce((a, b) => r(a, a) >= r(b, b) ? a : b);
    const column = [r(0, i), r(1, i), r(2, i)] as Vec3;
    column[i] += 1;
    axis.splice(0, 3, ...scale(column, dot(column, axis) < 0 ? -1 : 1));
  }
  const norm = length(axis);
  const rho = scale(axis, Math.tan(maxRad * 0.5) / norm);
  const k = 2 / (1 + dot(rho, rho));
  const rot = (v: Vec3) => {
    const t = cross(rho, v);
    return add(v, scale(add(t, cross(rho, t)), k));
  };
  return from.map(rot) as Axes;
}

export const local = (axes: Axes, v: Vec3) => axes.map(a => dot(a, v)) as Vec3;
export const world = (axes: Axes, v: Vec3) =>
  add(add(scale(axes[0], v[0]), scale(axes[1], v[1])), scale(axes[2], v[2]));
export const at = (f: Frame, offset: Vec3) => add(f.center, world(f.axes, offset));

export interface Path {
  digitsOnly: boolean;
  requestedCenter: Vec3;
  periods: number;
  progress: number;
  fingers?: (phase: number) => void;
  offset: Vec3;
  sample: (phase: number) => Frame;
}

type PoseAction = Extract<ManipulationIntent, { type: 'nudge' | 'orient' }>;

// Start from one joint sample. A moving pivot and a local orientation define the whole pose.
export function posePath(hand: TeleopLimb, action: PoseAction, pose: LimbPose, camera: Axes) {
  const start = hand.frame(pose);
  const r = pose.rotation;
  const wrist = [0, 1, 2].map(i => [r[i], r[i + 3], r[i + 6]]) as Axes;
  const zero: Vec3 = [0, 0, 0];
  const delta = action.type === 'nudge' ? action.deltaM ?? zero : zero;
  const basis = action.type === 'nudge' && action.frame;
  const travel = basis === 'camera' ? world(camera, delta) : basis === 'hand' ? world(start.axes, delta) : delta;
  const w = action.wrist;
  let offset: Vec3 = [0, 0, -(action.pivotOffsetM ?? 0)];
  let angle = 0;
  let rotation = (_u: number) => start.axes;
  if (w) {
    if (w.pivot !== 'grip') {
      const point = add(pose.positions[0], world(wrist, Array.isArray(w.pivot) ? w.pivot as Vec3 : zero));
      offset = local(start.axes, sub(point, start.center));
    }
    // In the mirrored wrist frames the fingers extend along -Z and the thumb lies on +X.
    const x = -hand.sign * (w.bendDeg ?? 0) * DEG;
    const y = (w.swayDeg ?? 0) * DEG;
    const z = hand.sign * (w.twistDeg ?? 0) * DEG;
    const tool = start.axes.map(a => local(wrist, a)) as Axes;
    angle = Math.abs(x) + Math.abs(y) + Math.abs(z);
    rotation = u => turned(turned(wrist, turned(rotZ(z * u), turned(rotX(x * u), rotY(y * u)))), tool);
  } else if (action.type === 'orient' || action.deltaYawDeg || action.deltaPitchDeg || action.deltaRollDeg) {
    const goal = hand.goalAxes;
    angle = axesAngleRad(start.axes, goal);
    rotation = u => stepAxes(start.axes, goal, angle * u);
  }
  const point = at(start, offset);
  const sample = (u: number): Frame => {
    const axes = rotation(u);
    return { center: sub(add(point, scale(travel, u)), world(axes, offset)), axes };
  };
  return { start, sample, travel, offset, angle };
}

export function planMotion(
  hand: TeleopLimb, action: PoseAction, pose: LimbPose, camera: Axes, dt: number,
  constrain: (center: Vec3) => Vec3,
): Path {
  const { start, sample, travel, offset, angle } = posePath(hand, action, pose, camera);
  // Maxima of the first and second derivatives of the quintic time law. Include centripetal acceleration.
  const p = PROFILE_PARAMS[hand.profile];
  const distance = length(travel) + length(offset) * angle;
  const speed = hand.speed;
  const duration = Math.max(
    0.35, 1.875 * distance / (p.vMax * speed), 1.875 * angle / (p.wMax * DEG * speed),
    Math.sqrt((5.78 * distance + 1.875 ** 2 * angle ** 2 * length(offset)) / (p.aMax * speed)),
    Math.sqrt((5.78 * angle + 1.875 ** 2 * angle ** 2) / (p.alphaMax * DEG * speed)),
  );
  const digitsOnly = Boolean(action.fingers && !angle && length(travel) === 0);
  const end = digitsOnly ? hand.frame() : sample(1);
  hand.goalCenter = digitsOnly ? end.center : constrain(end.center);
  hand.goalAxes = end.axes;
  hand.refCenter = start.center;
  hand.refAxes = start.axes;
  return {
    digitsOnly, requestedCenter: end.center, periods: Math.ceil(duration / dt), progress: 0, offset,
    // The pivot can carry the tool outside the workspace even with both endpoints inside.
    sample(u) {
      const frame = sample(u);
      return { center: constrain(frame.center), axes: frame.axes };
    },
  };
}

export function advancePath(path: Path) {
  path.progress = Math.min(path.periods, path.progress + 1);
  return path.sample(ease(path.progress / path.periods));
}
