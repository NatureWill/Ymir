import type { Physics } from '../physics/mujoco';
import type { Measurement } from './measurement';
import type { Recording, Result } from './recording';

// Plays back a recording from another engine on the world instead of re-simulating it. The clock advances in
// physics ticks. The world follows the recorded sample at or before the current tick, with the contacts recorded at
// that sample, so it stands where the other engine measured it. Speeds are not recorded and read 0.
export class Playback {
  tick = 0;
  measured!: Measurement;
  readonly horizonTicks: number;
  // A playback runs no policy, so it reports no teacher phase.
  readonly controller: { phase?: undefined } = {};
  // The index of the sample the world follows.
  private shown = -1;
  // The admitted joint targets in effect, from the recorded commands before the current tick.
  private readonly command: number[];
  private readonly slots: Map<string, number>;
  private issuedNext = 0;
  constructor(
    readonly world: Physics,
    readonly source: Recording
  ) {
    const { scene } = source.spec;
    this.horizonTicks = source.spec.horizonTicks;
    // The scene and the start place what the recording does not move: the table, fixed objects and markers.
    world.scene(scene.ground, scene.objects.map((o) => o.name), source.gloveGrip);
    world.reset(scene.objects);
    this.command = world.spec.joints.map((j) => j.home);
    this.slots = new Map(world.spec.joints.map((j, i) => [j.name, i]));
    this.follow();
  }
  get done() {
    return this.tick === this.horizonTicks;
  }
  advance(count: number) {
    if (!Number.isSafeInteger(count) || count < 0) throw new Error('Expected a nonnegative tick count');
    this.tick = Math.min(this.tick + count, this.horizonTicks);
    const { issued } = this.source;
    for (; this.issuedNext < issued.length && issued[this.issuedNext].tick < this.tick; this.issuedNext++)
      for (const [name, target] of Object.entries(issued[this.issuedNext].targets))
        this.command[this.slots.get(name)!] = target;
    this.follow();
  }
  private follow() {
    const { samples, sampleStride, contacts } = this.source;
    // Samples fall every stride ticks, and on the final tick.
    const index = this.done ? samples.length - 1 : Math.floor(this.tick / sampleStride);
    if (index === this.shown) return;
    this.shown = index;
    const sample = samples[index];
    let contact = contacts[0];
    for (const event of contacts) if (event.tick <= sample.tick) contact = event;
    this.measured = {
      objects: sample.objectPoses.map((pose, k) => {
        const { table, robot, touching, robotParts } = contact.objects[k],
          joints = sample.objectJoints?.[k],
          rupture = sample.objectRupture?.[k];
        return {
          pose: [...pose],
          linearSpeed: 0,
          angularSpeed: 0,
          table,
          robot: [...robot],
          touching: [...touching],
          ...(robotParts && { robotParts: [...robotParts] }),
          ...(joints?.length && { joints: [...joints], jointVelocities: joints.map(() => 0) }),
          ...(rupture?.length && { rupture: [...rupture] }),
        };
      }),
    };
    this.world.follow(sample.joints, this.measured);
  }
  // The recorded sample the world follows, at the current tick.
  sample() {
    return { ...this.source.samples[this.shown], tick: this.tick };
  }
  commanded() {
    return [...this.command];
  }
  // The recorded result at the end. Before it the recording holds no verdict: this reports no success and none of
  // the rule's metrics, only the robot contacts recorded up to the followed sample.
  result(): Result {
    if (this.done) return this.source.result;
    const { spec, contacts, samples } = this.source,
      until = samples[this.shown].tick,
      links = new Set<string>();
    let firstRobotTick: number | null = null;
    for (const event of contacts) {
      if (event.tick > until) break;
      for (const { robot } of event.objects) {
        if (robot.length) firstRobotTick ??= event.tick;
        robot.forEach((name) => links.add(name));
      }
    }
    return {
      task: spec.task,
      seed: spec.seed,
      tick: this.tick,
      success: false,
      reason: 'undecided',
      firstRobotTick,
      robotGeoms: [...links].sort(),
      finalObjectPoses: this.measured.objects.map((o) => [...o.pose]),
    };
  }
  // A playback reproduces no run of its own: its recording is the source.
  recording() {
    return this.source;
  }
}
