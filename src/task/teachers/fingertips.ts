import type { Vec3 } from '../../sim/contract';
import { DIGITS } from './grip';
import { add, clamp, cross, dot, scale, sub, type Limb } from './limb';
import type { Stage } from './script';

// The position gain of the hand's joints in the robot description, in newton meters per radian.
const STIFFNESS = 2;

// Finger postures from fingertip positions and forces, both given in the hand's working frame. The kinematics are the
// simulator's own and the rest is sums, products and quotients, so Bun and a browser solve the same postures.
export function fingertips(stage: Stage, limb: Limb) {
  const tips = stage.context.limbOf(DIGITS.map((digit) => digit + '_tip'))(limb.sign > 0 ? 'left' : 'right');
  const arm = limb.home.slice(0, 7);
  const frame = limb.frame(limb.fk([...arm, ...limb.home.slice(7)]));
  const turned = (v: Vec3) =>
    add(add(scale(frame.axes[0], v[0]), scale(frame.axes[1], v[1])), scale(frame.axes[2], v[2]));
  const tip = (hand: number[], digit: number) => tips([...arm, ...hand]).positions[digit + 1];
  // How a fingertip moves with each of its digit's four joints.
  const slopes = (hand: number[], digit: number, from: Vec3) =>
    [0, 1, 2, 3].map((k) => {
      const moved = [...hand];
      moved[4 * digit + k] += 1e-3;
      return scale(sub(tip(moved, digit), from), 1e3);
    });
  return {
    // The twenty joints that put the tips of the first digits at points, thumb first. A digit has a joint to spare
    // and stays near the posture it is given. The solution is the one downhill from that posture, so it has to be a
    // grasp like the one asked for: from the hand's straight home the thumb runs into its limits and misses.
    reach(points: Vec3[], near: number[]) {
      const hand = [...near];
      points.forEach((point, digit) => {
        const goal = add(frame.center, turned(point));
        for (let i = 0; i < 40; i++) {
          const at = tip(hand, digit),
            slope = slopes(hand, digit, at),
            drift = slope.map((_, k) => 0.05 * (near[4 * digit + k] - hand[4 * digit + k]));
          // Damped least squares over the three directions of the fingertip.
          const rest = slope.reduce((e, s, k) => sub(e, scale(s, drift[k])), sub(goal, at));
          const m = [0, 1, 2].map((r) =>
            [0, 1, 2].map((c) => slope.reduce((sum, s) => sum + s[r] * s[c], 0) + (r === c ? 1e-6 : 0))
          ) as [Vec3, Vec3, Vec3];
          const yz = cross(m[1], m[2]),
            zx = cross(m[2], m[0]),
            xy = cross(m[0], m[1]);
          const w = scale(add(add(scale(yz, rest[0]), scale(zx, rest[1])), scale(xy, rest[2])), 1 / dot(m[0], yz));
          slope.forEach((s, k) => {
            const j = 4 * digit + k,
              joint = limb.joints[7 + j];
            hand[j] = clamp(hand[j] + clamp(drift[k] + dot(s, w), -0.2, 0.2), joint.lower + 0.02, joint.upper - 0.02);
          });
        }
      });
      return hand;
    },
    // What the joints of a digit add to a posture for its tip to push with a force, in newtons. Each joint is a
    // spring, so its command leads the touch by the torque the force asks of it, and the digit stays where it is.
    lead(hand: number[], forces: Vec3[]) {
      const more = hand.map(() => 0);
      forces.forEach((force, digit) => {
        const pushed = turned(force);
        slopes(hand, digit, tip(hand, digit)).forEach((s, k) => (more[4 * digit + k] = dot(s, pushed) / STIFFNESS));
      });
      return more;
    },
  };
}
