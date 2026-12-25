import { index, Support, type Rule } from './rule';

export interface PushGoal {
  type: 'push@1';
  object: string;
  minTravelM: number;
}
// After table support, robot contact moves the object at least minTravelM, and it comes to rest.
export const push: Rule<PushGoal, 'travelM' | 'pushM' | 'firstTableTick' | 'stableTicks'> = {
  names: 'object',
  metrics: { travelM: 'number', pushM: 'number', firstTableTick: 'tick?', stableTicks: 'tick' },
  start(goal, scene) {
    const slot = index(scene, goal.object),
      support = new Support(slot, scene);
    // The object's position before the robot first touched it.
    let origin: number[] | undefined,
      supported = false,
      previous: number[] = scene.objects[slot].initial;
    return {
      observe(tick, m) {
        const o = m.objects[slot];
        support.observe(tick, m);
        if (o.robot.length && !origin) {
          origin = previous;
          supported = support.firstTableTick !== null && support.firstTableTick < tick;
        }
        previous = o.pose;
      },
      summary(m) {
        const [x, y] = m.objects[slot].pose;
        const pushM = origin ? Math.hypot(x - origin[0], y - origin[1]) : 0;
        const reason = !support.settled(m)
          ? 'not_settled_on_table'
          : !supported
            ? 'no_supported_robot_contact'
            : pushM >= goal.minTravelM
              ? 'pushed_on_table'
              : 'insufficient_push';
        return {
          success: reason === 'pushed_on_table',
          reason,
          metrics: {
            travelM: support.travelM(m),
            pushM,
            firstTableTick: support.firstTableTick,
            stableTicks: support.stableTicks,
          },
        };
      },
    };
  },
};
