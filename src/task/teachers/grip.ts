import type { Vec3 } from '../../sim/contract';
import type { Hand } from './hands';
import { add, clamp, cross, dot, Limb, scale, sub, unit, type Frame } from './limb';

// The precision grip the teachers take objects with from above: the thumb pad against the finger pads.
// Every value comes from sums, products, quotients and square roots, which round the same way in Bun and
// in a browser.

// The digits, in the order of their closures.
export const DIGITS = ['thumb', 'index_finger', 'middle_finger', 'ring_finger', 'pinky'];
// The posture of a hand at a closure of each of the five digits along its synergy. `touched` holds the closure
// at which a digit met the object, if it has. With `around`, the ring and little finger close onto the
// object too.
export const grip = (closure: number[], touched: (number | undefined)[], around: boolean, hand: Hand) => {
  const closed = around ? hand.around : hand.pinch;
  return hand.open.map((open, i) => {
    const digit = i >> 2,
      met = Math.min(closure[digit], touched[digit] ?? closure[digit]);
    return open + met * (closed[i] - open) + (closure[digit] - met) * hand.press[i];
  });
};
// The hand posture at a closure of the thumb, index and middle finger, as the stack teacher pinches. The ring and
// little finger follow the middle one as far as the pinch posture, touch nothing and leave the pressing to the
// other three.
export const synergy = (closure: number[], touched: (number | undefined)[], hand: Hand) => {
  const follow = Math.min(closure[2], 1);
  return grip([closure[0], closure[1], closure[2], follow, follow], touched.slice(0, 3), false, hand);
};

// The clearance on each side of the object when the reach ends, beyond the hand's `padM`, and how much wider than
// the object the hand opens on the way.
export const clearanceM = 0.008,
  preshapeM = 0.04;
// How far past its first touch each digit closes along the synergy to press on the object.
export const squeeze = 0.3;
// Height above its seat at which an object carried in the stack teacher's pinch is meant to stop before it is
// lowered. The object creeps down between the pads on the way and the arm overshoots the end of its descent, which
// use up most of it.
export const hoverM = 0.02;
// Lean of the wrist away from the vertical toward the hand's own side: sine and cosine of about 28 degrees.
export const lean: [number, number] = [0.47, 0.8827];


// Makes the frame where the thumb pad meets the index and middle pads when the hand closes the limb's working
// frame: the center of that pinch, the opposition axis from the thumb to the fingers, a lateral axis, and the
// direction toward the wrist across the opposition. The wrist carries it, so opening the fingers leaves it in
// place. The limb's kinematics report the wrist, then the thumb, index and middle fingertips.
export function pinch(limb: Limb) {
  const pose = limb.fk([...limb.home.slice(0, 7), ...limb.hand.pinch]),
    [wrist, thumb, index, middle] = pose.positions;
  const fingers = scale(add(index, middle), 0.5),
    center = scale(add(thumb, fingers), 0.5),
    across = unit(sub(fingers, thumb)),
    arm = sub(wrist, center),
    toward = unit(sub(arm, scale(across, dot(arm, across))));
  limb.carry(pose, { center, axes: [across, cross(toward, across), toward] });
}
// How far the finger pads stand from the thumb pad along the opposition axis at each closure of the synergy,
// in steps of a twentieth.
export function gaps(limb: Limb) {
  return Array.from({ length: 31 }, (_, i) => {
    const closure = [i / 20, i / 20, i / 20, i / 20, i / 20];
    const pose = limb.fk([...limb.home.slice(0, 7), ...grip(closure, [], false, limb.hand)]),
      [, thumb, index, middle] = pose.positions;
    return dot(sub(scale(add(index, middle), 0.5), thumb), limb.frame(pose).axes[0]);
  });
}
// The closure at which the pads stand `distance` apart.
export function closureAt(gap: number[], distance: number) {
  let i = 0;
  while (i < gap.length - 2 && gap[i + 1] > distance) i++;
  return clamp((i + (gap[i] - distance) / (gap[i] - gap[i + 1])) / 20, 0, (gap.length - 1) / 20);
}
// Where the pinch holds an object across the horizontal direction `normal`, which points away from the robot:
// the wrist leans to the hand's side, and the opposition axis rises toward the fingers, by `rise` per unit across,
// which brings the pads to one height on the two faces of a block. `leaning` gives the lean as its sine and cosine.
export function hold(center: Vec3, normal: Vec3, sign: number, rise = 0.14, leaning = lean): Frame {
  const side = scale(cross([0, 0, 1], normal), sign);
  const up = unit(add(scale(side, leaning[0]), [0, 0, leaning[1]]));
  const across = unit(add(normal, scale(up, rise))),
    toward = unit(sub(up, scale(across, dot(up, across))));
  return { center, axes: [across, cross(toward, across), toward] };
}
// The horizontal face normal of a resting box that points most nearly along world x, and the box's half
// extents along that normal and along its axis that points up.
export function faces(pose: number[], bounds: [Vec3, Vec3]) {
  const [w, x, y, z] = pose.slice(3);
  const axes: Vec3[] = [
    [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
    [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)],
    [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)],
  ];
  const forward = [0, 1, 2].reduce((best, i) => (Math.abs(axes[i][0]) > Math.abs(axes[best][0]) ? i : best), 0),
    up = [0, 1, 2].reduce((best, i) => (Math.abs(axes[i][2]) > Math.abs(axes[best][2]) ? i : best), 0);
  const sign = axes[forward][0] < 0 ? -1 : 1;
  const half = (i: number) => (bounds[1][i] - bounds[0][i]) / 2;
  return {
    normal: unit([sign * axes[forward][0], sign * axes[forward][1], 0]),
    halfWidth: half(forward),
    halfHeight: half(up),
  };
}

