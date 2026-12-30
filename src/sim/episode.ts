import {
  base64,
  checkCommands,
  checkedHorizon,
  horizonRange,
  isRemotePolicy,
  policies,
  sampleStride,
  type Command,
  type PolicyProfile,
  type Vec3,
} from './contract';
import { AppendedActions, type ActionSource } from './controllers/actions';
import { brandLabel } from '../policy/remote-policy/registry';
import type { Dynamics } from '../physics/backend';
import { checkGripEngine, type GloveGrip } from '../physics/glove-grip';
import type { Physics } from '../physics/mujoco';
import { Executors } from '../robot/executors';
import type { Measurement } from './measurement';
import { recordingFormat, traceField, type ContactEvent, type RemotePolicyTrace, type Recording, type Result, type Sample } from './recording';
import type { Goal } from './rules';
import type { Outcome } from './scoring';
import type { EpisodeSpec } from './spec';

// What judges an episode from its measurements.
export interface Judge {
  observe(tick: number, measured: Measurement): void;
  summary(measured: Measurement): Outcome;
}
export type EndAfterSuccessOptions = { settleTicks: number; waitForIdle?: boolean };
export interface EpisodeOptions {
  endAfterSuccess?: EndAfterSuccessOptions;
  // Builds the controller once the world holds the episode's scene, which a controller may read as it is made.
  controller: (world: Physics, initial: Vec3[]) => ActionSource;
  // What the recording names the controller by. A remote policy run also keeps the measured joints of every tick.
  policy: PolicyProfile;
  // Builds what judges the episode, by the goal the recording names. An episode without them runs and reports no
  // verdict.
  judge?: (initial: Vec3[]) => Judge;
  goal?: Goal;
  // Keeps the issued targets, the samples and the contact timeline for a recording.
  capture?: boolean;
  // Runs without stopping at a time limit (for interactive sandbox teleoperation).
  unlimited?: boolean;
  // The session trace of the remote policy run a replay reproduces.
  trace?: RemotePolicyTrace;
  // The engine that integrates the episode, when it is not the world itself. It is opened on the world's package.
  dynamics?: Dynamics;
  // The grip of the hands, in place of the package's. Only the world itself integrates with one.
  gloveGrip?: GloveGrip;
}
// One episode on fixed ticks: each tick the controller issues targets, the robot's executors turn them into actuator
// commands, the engine steps, and the measurement goes to the judge and the recording. It runs what its spec states
// and knows no task.
export class Episode {
  tick = 0;
  measured: Measurement;
  horizonTicks: number;
  readonly judge?: Judge;
  readonly policy: PolicyProfile;
  private readonly endAfterSuccess?: EndAfterSuccessOptions;
  private firstSuccessTick?: number;
  private readonly goal?: Goal;
  private readonly provenance?: RemotePolicyTrace;
  private readonly gloveGrip?: GloveGrip;
  // Start positions of the objects.
  readonly initial: Vec3[];
  readonly capture: boolean;
  readonly unlimited: boolean;
  // Called after each sample tick, for observers that follow a run without changing it.
  onSample?: () => void;
  // Where a bench sets it: the wall time of each stage of the ticks advanced so far, in milliseconds. The stages are
  // the controller and the drivers, the engine's step, the measurement, and the judge with the recording.
  stageMs?: [number, number, number, number];
  readonly controller: ActionSource;
  // The engine that integrates the state. The world holds the model the controllers, the executors and the view
  // read, and follows this engine's measured state when the two differ.
  readonly dynamics: Dynamics;
  // The robot's drivers between the desired targets and the actuators.
  private readonly executors: Executors;
  private desired: number[];
  private readonly slots: Map<string, number>;
  private samples: Sample[] = [];
  private issued: Command[] = [];
  private contacts: ContactEvent[] = [];
  private measurements?: DataView<ArrayBuffer>;
  private previousContact = '';
  constructor(
    readonly world: Physics,
    readonly spec: EpisodeSpec,
    options: EpisodeOptions
  ) {
    const { dynamics = world, capture = false, unlimited = false, policy } = options;
    this.unlimited = unlimited;
    this.endAfterSuccess = options.endAfterSuccess;
    if (
      this.endAfterSuccess &&
      (!Number.isSafeInteger(this.endAfterSuccess.settleTicks) || this.endAfterSuccess.settleTicks < 0)
    )
      throw new Error('Expected a nonnegative settle tick count');
    this.horizonTicks = unlimited ? horizonRange.maximum : checkedHorizon(spec.horizonTicks);
    this.policy = policy;
    this.goal = options.goal;
    this.provenance = options.trace;
    this.dynamics = dynamics;
    this.gloveGrip = options.gloveGrip;
    if (dynamics !== world) checkGripEngine(this.gloveGrip, dynamics.backend.id);
    this.capture = capture;
    const { ground, objects } = spec.scene;
    // The controllers below read the model of the episode's scene: each object under its own name, an instance of
    // the catalog object it names as its asset.
    world.scene(ground, objects, this.gloveGrip);
    if (dynamics !== world) dynamics.scene(ground, objects);
    if (capture && isRemotePolicy(policy))
      this.measurements = new DataView(new ArrayBuffer((this.horizonTicks + 1) * world.spec.joints.length * 8));
    this.initial = objects.map((o) => o.positionM);
    this.controller = options.controller(world, this.initial);
    this.executors = new Executors(world);
    // The robot starts at home, at rest.
    const joints = world.spec.joints.map((j) => j.home),
      controls = this.executors.reset(joints);
    world.reset(objects, controls);
    if (dynamics !== world) dynamics.reset(objects, controls);
    this.desired = joints;
    this.slots = new Map(world.spec.joints.map((j, i) => [j.name, i]));
    this.judge = options.judge?.(this.initial);
    this.measured = this.measure();
    this.observe();
  }
  private measure() {
    const measured = this.dynamics.measure();
    if (this.dynamics === this.world) return measured;
    // The world follows the engine, and its bodies then give what the engine's measurement leaves to them.
    this.world.follow(this.dynamics.joints(), measured);
    return this.world.situate(measured);
  }
  get done() {
    return !this.unlimited && this.tick === this.horizonTicks;
  }
  append(commands: Command[], until: number) {
    if (
      !(this.controller instanceof AppendedActions) ||
      this.tick !== this.controller.until ||
      !Number.isSafeInteger(until) ||
      until > this.horizonTicks
    )
      throw new Error(`Invalid ${brandLabel()} action boundary`);
    checkCommands(commands, until, this.world.spec);
    this.controller.append(commands, until);
  }
  private control() {
    const targets = this.controller.next(this.tick, this.measured);
    if (targets) {
      for (const [name, target] of Object.entries(targets)) this.desired[this.slots.get(name)!] = target;
    }
    // A recording's `issued` keeps the targets as the drivers admitted them, so a replay drives them again.
    const changed: Record<string, number> | undefined = this.capture ? {} : undefined;
    this.dynamics.actuate(this.executors.drive(this.tick, this.desired, changed));
    if (changed && Object.keys(changed).length) this.issued.push({ tick: this.tick, targets: changed });
  }
  private observe() {
    if (this.measured.objects.some((o) => ![...o.pose, o.linearSpeed, o.angularSpeed].every(Number.isFinite)))
      throw new Error(`Nonfinite physics at tick ${this.tick}`);
    this.judge?.observe(this.tick, this.measured);
    if (!this.capture) return;
    if (this.measurements) {
      const offset = this.tick * this.world.spec.joints.length;
      this.dynamics.joints().forEach((q, j) => this.measurements!.setFloat64((offset + j) * 8, q, true));
    }
    const event = {
      objects: this.measured.objects.map(({ table, robot, touching, robotParts }) => ({
        table,
        robot,
        touching,
        ...(robotParts && { robotParts }),
      })),
    };
    const key = JSON.stringify(event);
    if (key !== this.previousContact) {
      this.contacts.push({ tick: this.tick, ...event });
      this.previousContact = key;
    }
    if (this.tick % sampleStride === 0 || this.done) {
      this.samples.push(this.sample());
      this.onSample?.();
    }
  }
  advance(count: number) {
    if (!Number.isSafeInteger(count) || count < 0) throw new Error('Expected a nonnegative tick count');
    const end = this.unlimited ? this.tick + count : Math.min(this.tick + count, this.horizonTicks);
    if (this.controller instanceof AppendedActions && end > this.controller.until)
      throw new Error('Advance exceeds the confirmed action block');
    const stages = this.stageMs;
    while (this.tick < end) {
      const t0 = stages ? performance.now() : 0;
      this.control();
      const t1 = stages ? performance.now() : 0;
      this.dynamics.step(++this.tick);
      const t2 = stages ? performance.now() : 0;
      this.measured = this.measure();
      const t3 = stages ? performance.now() : 0;
      this.observe();
      if (!this.unlimited && this.judge && this.endAfterSuccess && this.tick >= 1) {
        if (this.firstSuccessTick === undefined && this.judge.summary(this.measured).success)
          this.firstSuccessTick = this.tick;
        if (
          this.firstSuccessTick !== undefined &&
          this.tick >= this.firstSuccessTick + this.endAfterSuccess.settleTicks &&
          (!this.endAfterSuccess.waitForIdle || this.controller.phase === undefined || this.controller.phase === 'hold')
        ) {
          this.end();
          break;
        }
      }
      if (stages) {
        stages[0] += t1 - t0;
        stages[1] += t2 - t1;
        stages[2] += t3 - t2;
        stages[3] += performance.now() - t3;
      }
    }
    if (this.done) this.dynamics.checkWarnings();
  }
  // Ends the episode at the current tick, as an evaluator ends it at the first success. The recording then carries
  // this tick as its run time limit, so that a replay stops where the run stopped.
  end() {
    if (this.done) return;
    this.horizonTicks = checkedHorizon(this.tick);
    if (this.capture && this.samples.at(-1)?.tick !== this.tick) {
      this.samples.push(this.sample());
      this.onSample?.();
    }
    this.dynamics.checkWarnings();
  }
  sample(): Sample {
    return {
      tick: this.tick,
      joints: this.dynamics.joints(),
      targets: this.dynamics.actuatorTargets(),
      objectPoses: this.measured.objects.map((o) => [...o.pose]),
      // Only an episode with moving parts records their joints, so other recordings keep their form.
      ...(this.measured.objects.some((o) => o.joints) && {
        objectJoints: this.measured.objects.map((o) => [...(o.joints ?? [])]),
      }),
      // Likewise only an episode with a seam records how far it is severed.
      ...(this.measured.objects.some((o) => o.rupture) && {
        objectRupture: this.measured.objects.map((o) => [...(o.rupture ?? [])]),
      }),
    };
  }
  // The controller's current joint command, before driver admission and the trackers.
  commanded() {
    return [...this.desired];
  }  // What the episode has come to: the judge's verdict, where it has one.
  result(): Result {
    return {
      task: this.spec.task,
      seed: this.spec.seed,
      tick: this.tick,
      ...this.judge?.summary(this.measured),
    };
  }
  // Non-destructive recording snapshot up to the current tick, for exporting an unlimited sandbox session
  // or a multi-subtask / early-completed orchestrated run (`asActions` keeps exact issued targets for bit-for-bit replay).
  snapshot(trace = this.provenance, asActions = false): Recording {
    if (!this.capture) throw new Error('Recording requires a captured episode');
    if (this.tick < 1 || this.tick > horizonRange.maximum)
      throw new Error(`Recording requires between 1 and ${horizonRange.maximum} ticks`);
    if (!asActions && isRemotePolicy(this.policy) && !trace?.sessionEnded)
      throw new Error('Recording requires session_ended');
    const samples =
      this.samples.at(-1)?.tick === this.tick ? [...this.samples] : [...this.samples, this.sample()];
    const includeTrace = !asActions && Boolean(trace && this.measurements);
    return {
      format: recordingFormat(),
      ...(this.dynamics !== this.world && { physics: this.dynamics.backend }),
      ...(this.gloveGrip && { gloveGrip: this.gloveGrip }),
      ...(includeTrace && trace && this.measurements
        ? {
            ...traceField(trace),
            measuredJoints: {
              dtype: '<f8' as const,
              shape: [this.tick + 1, this.world.spec.joints.length] as [number, number],
              data: base64(new Uint8Array(this.measurements.buffer, 0, (this.tick + 1) * this.world.spec.joints.length * 8)),
            },
          }
        : {}),
      policy: asActions ? policies.actions : this.policy,
      workcell: this.world.spec,
      spec: { ...this.spec, horizonTicks: this.tick },
      ...(this.goal && { goal: this.goal }),
      sampleStride,
      issued: this.issued.filter((c) => c.tick < this.tick),
      samples,
      contacts: [...this.contacts],
      result: this.result(),
    };
  }
  recording(trace = this.provenance): Recording {
    if (!this.done || !this.capture) throw new Error('Recording requires a completed captured episode');
    if (isRemotePolicy(this.policy) && !trace?.sessionEnded) throw new Error('Recording requires session_ended');
    return {
      format: recordingFormat(),
      ...(this.dynamics !== this.world && { physics: this.dynamics.backend }),
      ...(this.gloveGrip && { gloveGrip: this.gloveGrip }),
      ...(trace && this.measurements
        ? {
            ...traceField(trace),
            measuredJoints: {
              dtype: '<f8' as const,
              shape: [this.tick + 1, this.world.spec.joints.length] as [number, number],
              data: base64(new Uint8Array(this.measurements.buffer, 0, (this.tick + 1) * this.world.spec.joints.length * 8)),
            },
          }
        : {}),
      policy: this.policy,
      workcell: this.world.spec,
      // An episode ended early ran to the tick it ended at.
      spec: { ...this.spec, horizonTicks: this.horizonTicks },
      ...(this.goal && { goal: this.goal }),
      sampleStride,
      issued: this.issued,
      samples: this.samples,
      contacts: this.contacts,
      result: this.result(),
    };
  }
}
