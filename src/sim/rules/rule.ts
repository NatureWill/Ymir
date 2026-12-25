import type { Vec3, Workcell } from '../contract';
import type { Measurement } from '../measurement';

// How a recording reader checks a metric: a finite length or ratio, a tick within the run, such a tick
// or null, or a count of objects, a count of events up to one per tick or a finite number that only some
// goals of the rule report.
export type MetricKind = 'number' | 'tick' | 'tick?' | 'count?' | 'events?' | 'number?';
// The declared objects of one episode, in task order, with their catalog entries and start positions.
export interface Scene {
  spec: Workcell;
  // The top of the environment's work surface.
  tableTopM: number;
  objects: { name: string; catalog: Workcell['objects'][number]; initial: Vec3 }[];
}
export interface Verdict<M extends string, O extends string = never> {
  success: boolean;
  reason: string;
  metrics: Record<M, number | null> & Partial<Record<O, number>>;
}
export interface RuleScorer<M extends string, O extends string = never> {
  observe(tick: number, m: Measurement): void;
  summary(m: Measurement): Verdict<M, O>;
}
// A success rule. Its goal names the objects it scores in `object`, which defaults to the first declared
// object, or in `objects`, which defaults to all of them. The first one named is the primary object that
// the teacher and the workbench follow. Fixed markers are never scored objects. Metrics in O are counts
// or numbers the result omits when the goal does not ask for them.
export interface Rule<G, M extends string, O extends string = never> {
  names: 'object' | 'objects';
  minObjects?: number;
  // Values that resolution gives goal fields the task omits.
  defaults?: Partial<G>;
  metrics: Record<M, MetricKind> & Record<O, 'count?' | 'events?' | 'number?'>;
  // Checks the goal's other fields against the catalog entries of the declared objects, in task
  // order, and returns the field and message of the first problem.
  check?(goal: G, declared: Workcell['objects']): [field: string, message: string] | undefined;
  start(goal: G, scene: Scene): RuleScorer<M, O>;
}
// Which hand a robot geom of a measurement belongs to, and whether it is of the palm, a finger or a fingertip. A
// geom of an arm belongs to none.
const hands = new WeakMap<Workcell, Map<string, { side: 'left' | 'right'; of: 'palm' | 'finger' | 'tip' }>>();
export function handOf(spec: Workcell, geom: string) {
  let known = hands.get(spec);
  if (!known) {
    known = new Map();
    for (const side of ['left', 'right'] as const) {
      const { palm, fingers, tips } = spec.hands[side];
      for (const name of palm) known.set(name, { side, of: 'palm' });
      for (const name of fingers) known.set(name, { side, of: tips.includes(name) ? 'tip' : 'finger' });
    }
    hands.set(spec, known);
  }
  return known.get(geom);
}
export function index(scene: Scene, name: string) {
  return scene.objects.findIndex((o) => o.name === name);
}
const cross = (u: number[], v: number[]) => [
  u[1] * v[2] - u[2] * v[1],
  u[2] * v[0] - u[0] * v[2],
  u[0] * v[1] - u[1] * v[0],
];
// A world point in the frame of a pose given as position, then w, x, y, z orientation.
export function local(pose: number[], point: number[]) {
  const [x, y, z, w, ...axis] = pose,
    d = [point[0] - x, point[1] - y, point[2] - z],
    u = axis.map((v) => -v),
    t = cross(u, d).map((v) => 2 * v),
    ut = cross(u, t);
  return d.map((v, i) => v + w * t[i] + ut[i]);
}
// Height of an object's origin above a flat support it rests on upright.
export function restHeight(catalog: Scene['objects'][number]['catalog']) {
  return -catalog.boundsM[0][2];
}
// Rest judged by motion over the rest window instead of by the speed at each tick: the objects in `slots` are
// still once each has stayed within `positionM` of where it stands now, and turned less than `turnRad` from how
// it stands now, at every tick of the last tenth of a second. An object vibrating in place in a wedged pile or
// cup passes, and one that slides or rolls does not. A rule that adopts it observes every tick.
export class Stillness {
  private readonly window: number;
  // The poses of the last window + 1 ticks, the oldest first.
  private readonly poses: number[][][] = [];
  constructor(
    private readonly slots: number[],
    spec: Workcell,
    private readonly positionM = 0.001,
    private readonly turnRad = 0.01
  ) {
    this.window = spec.physicsHz / 10;
  }
  observe(tick: number, m: Measurement) {
    if (tick === 0) this.poses.length = 0;
    this.poses.push(this.slots.map((slot) => m.objects[slot].pose.slice(0, 7)));
    if (this.poses.length > this.window + 1) this.poses.shift();
  }
  // Whether every object has been still over the whole window.
  still() {
    if (this.poses.length <= this.window) return false;
    const now = this.poses[this.poses.length - 1];
    return this.poses.every((then) =>
      then.every((p, i) => {
        const q = now[i],
          [dx, dy, dz] = [p[0] - q[0], p[1] - q[1], p[2] - q[2]],
          d = Math.sqrt(dx * dx + dy * dy + dz * dz),
          c = Math.min(1, Math.abs(p[3] * q[3] + p[4] * q[4] + p[5] * q[5] + p[6] * q[6]));
        // Twice the sine of half the angle between the two orientations, which is the angle for small turns.
        return d < this.positionM && 2 * Math.sqrt(1 - c * c) < this.turnRad;
      })
    );
  }
}
// Table support and rest of one object, as settle@1 and push@1 measure them.
export class Support {
  firstTableTick: number | null = null;
  stableTicks = 0;
  constructor(
    private readonly slot: number,
    private readonly scene: Scene
  ) {}
  observe(tick: number, m: Measurement) {
    const o = m.objects[this.slot];
    if (o.table && this.firstTableTick === null) this.firstTableTick = tick;
    const resting = o.table && o.linearSpeed < 0.01 && o.angularSpeed < 0.1;
    this.stableTicks = resting ? this.stableTicks + Number(tick > 0) : 0;
  }
  // At rest on the table for 0.1 s, upright within 2 mm of its resting height.
  settled(m: Measurement) {
    const { spec, objects } = this.scene;
    return (
      this.stableTicks >= spec.physicsHz / 10 &&
      Math.abs(m.objects[this.slot].pose[2] - this.scene.tableTopM - restHeight(objects[this.slot].catalog)) < 0.002
    );
  }
  travelM(m: Measurement) {
    const [x, y] = m.objects[this.slot].pose,
      [u, v] = this.scene.objects[this.slot].initial;
    return Math.hypot(x - u, y - v);
  }
}
