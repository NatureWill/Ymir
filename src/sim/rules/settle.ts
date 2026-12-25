import { index, restHeight, Support, type Rule } from './rule';

export interface SettleGoal {
  type: 'settle@1';
  object: string;
}
// The object falls at least 2 cm and comes to rest on the table.
export const settle: Rule<SettleGoal, 'travelM' | 'fallM' | 'firstTableTick' | 'stableTicks'> = {
  names: 'object',
  metrics: { travelM: 'number', fallM: 'number', firstTableTick: 'tick?', stableTicks: 'tick' },
  start(goal, scene) {
    const slot = index(scene, goal.object),
      support = new Support(slot, scene),
      { spec } = scene,
      { initial, catalog } = scene.objects[slot];
    let airborne = false;
    return {
      observe(tick, m) {
        const o = m.objects[slot];
        support.observe(tick, m);
        airborne ||= !o.table && o.pose[2] > scene.tableTopM + restHeight(catalog) + 0.02;
      },
      summary(m) {
        const fallM = initial[2] - m.objects[slot].pose[2];
        const reason = !support.settled(m)
          ? 'not_settled_on_table'
          : airborne && fallM >= 0.02
            ? 'settled_after_fall'
            : 'no_measured_fall';
        return {
          success: reason === 'settled_after_fall',
          reason,
          metrics: {
            travelM: support.travelM(m),
            fallM,
            firstTableTick: support.firstTableTick,
            stableTicks: support.stableTicks,
          },
        };
      },
    };
  },
};
