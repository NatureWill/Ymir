import type { Measurement, ObjectState } from '../measurement';
import { index, restHeight, type Rule } from './rule';

export interface StackGoal {
  type: 'stack@1';
  objects: string[];
  // The objects list the tower from bottom to top, and the tower must match that order.
  ordered?: boolean;
  // The one object the tower must stand on, whatever the order of the others.
  bottom?: string;
  // How far the own +z axis of each object may lean from the vertical. Without it an object may lie in the tower.
  uprightRad?: number;
  // How far apart the centers of two objects adjacent in height may stand along the table. Without it an object
  // that rests on the one below may hang over its edge.
  maxOffsetM?: number;
}
// Positions in the goal's list from the lowest center to the highest. Equal heights keep the goal order.
function levels(objects: ObjectState[]) {
  return objects.map((_, i) => i).sort((a, b) => objects[a].pose[2] - objects[b].pose[2]);
}
// The largest horizontal distance between the centers of two objects adjacent in height.
function stackOffset(objects: ObjectState[]) {
  const order = levels(objects);
  return Math.max(
    ...order.slice(1).map((top, level) => {
      const [x, y] = objects[top].pose,
        [u, v] = objects[order[level]].pose;
      return Math.hypot(u - x, v - y);
    })
  );
}
// The named objects rest in one tower, released by the robot. An ordered goal also needs the tower in
// the goal's order and reports how many levels from the bottom follow it.
// The angle between an object's +z axis and the world vertical, from its orientation w, x, y, z.
const tilt = (pose: number[]) => Math.acos(Math.max(-1, Math.min(1, 1 - 2 * (pose[4] * pose[4] + pose[5] * pose[5]))));
export const stack: Rule<StackGoal, 'stackOffsetM' | 'stableTicks', 'orderedLevels' | 'tiltRad'> = {
  names: 'objects',
  minObjects: 2,
  metrics: { stackOffsetM: 'number', stableTicks: 'tick', orderedLevels: 'count?', tiltRad: 'number?' },
  check(goal) {
    if (goal.bottom !== undefined && !goal.objects.includes(goal.bottom))
      return ['/success/bottom', 'Name one of the objects of the tower'];
  },
  start(goal, scene) {
    const { spec } = scene,
      slots = goal.objects.map((name) => index(scene, name)),
      catalog = slots.map((slot) => scene.objects[slot].catalog);
    // Whether the goal's object i rests on the table, or on its object `below`, at the height their
    // bounds give.
    function rests(m: Measurement, i: number, below?: number) {
      const o = m.objects[slots[i]];
      if (below === undefined)
        return o.table && Math.abs(o.pose[2] - scene.tableTopM - restHeight(catalog[i])) < 0.002;
      return (
        o.touching.includes(slots[below]) &&
        !o.table &&
        Math.abs(
          o.pose[2] -
            m.objects[slots[below]].pose[2] -
            (restHeight(catalog[i]) + catalog[below].boundsM[1][2])
        ) < 0.003
      );
    }
    // Levels from the bottom that hold the goal's objects in its order.
    function orderedLevels(m: Measurement) {
      const wrong = slots.findIndex((_, i) => !rests(m, i, i ? i - 1 : undefined));
      return wrong < 0 ? slots.length : wrong;
    }
    let state: 'apart' | 'misordered' | 'leaning' | 'off_center' | 'held' | 'moving' | 'resting' = 'apart',
      stableTicks = 0;
    return {
      observe(tick, m) {
        const objects = slots.map((slot) => m.objects[slot]),
          order = levels(objects);
        // The lowest rests on the table and each other one on the object below.
        const stacked = order.every((i, level) => rests(m, i, level ? order[level - 1] : undefined));
        const still = objects.every((o) => o.linearSpeed < 0.01 && o.angularSpeed < 0.1);
        state = !stacked
          ? 'apart'
          : (goal.ordered && orderedLevels(m) < slots.length) ||
              (goal.bottom !== undefined && goal.objects[order[0]] !== goal.bottom)
            ? 'misordered'
            : goal.uprightRad !== undefined && objects.some((o) => tilt(o.pose) > goal.uprightRad!)
              ? 'leaning'
              : goal.maxOffsetM !== undefined && stackOffset(objects) > goal.maxOffsetM
                ? 'off_center'
                : objects.some((o) => o.robot.length)
              ? 'held'
              : still
                ? 'resting'
                : 'moving';
        stableTicks = state === 'resting' ? stableTicks + Number(tick > 0) : 0;
      },
      summary(m) {
        const reason =
          stableTicks >= spec.physicsHz / 10
            ? 'stacked_at_rest'
            : state === 'apart'
              ? 'not_stacked'
              : state === 'misordered'
                ? 'stacked_wrong_order'
                : state === 'leaning'
                  ? 'stacked_not_upright'
                  : state === 'off_center'
                    ? 'stacked_off_center'
                : state === 'held'
                  ? 'stack_held_by_robot'
                  : 'stack_not_at_rest';
        return {
          success: reason === 'stacked_at_rest',
          reason,
          metrics: {
            stackOffsetM: stackOffset(slots.map((slot) => m.objects[slot])),
            stableTicks,
            ...(goal.ordered && { orderedLevels: orderedLevels(m) }),
            ...(goal.uprightRad !== undefined && { tiltRad: Math.max(...slots.map((slot) => tilt(m.objects[slot].pose))) }),
          },
        };
      },
    };
  },
};
