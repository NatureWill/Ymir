import { type Vec3 } from '../../sim/contract';
import { add, ease, length, scale, sub, turned, type Axes, type Frame } from '../../robot/limb';
import type { LimbPose } from '../../sim/measurement';
import type { TeleopLimb } from '../../ir/hand';
import { DEG, PROFILE_PARAMS, at, axesAngleRad, local, rotX, rotY, rotZ, stepAxes, world, type Path } from '../../ir/frames';
import { type ManipulationIntent } from './action';

// The axes algebra and the speed profiles live with the IR. They are stated again here beside the paths the
// manipulation runtime plans from them.
export * from '../../ir/frames';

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
