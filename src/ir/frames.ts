import type { Vec3 } from '../sim/contract';
import { add, clamp, cross, dot, length, scale, type Axes, type Frame } from '../robot/limb';
import type { SpeedProfile } from './intent';

// The algebra of a hand's axes and the limits of each speed profile, which the IR compiler and the manipulation
// runtime plan their motions with.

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

// A planned motion of one hand: the frame at each phase of it, and how far it has advanced.
export interface Path {
  digitsOnly: boolean;
  requestedCenter: Vec3;
  periods: number;
  progress: number;
  fingers?: (phase: number) => void;
  offset: Vec3;
  sample: (phase: number) => Frame;
}
