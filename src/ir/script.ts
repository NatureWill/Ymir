import type { Command, Vec3, Workcell } from '../sim/contract';
import type { Measurement, ObjectState } from '../sim/measurement';
import { DIGITS, pinch } from '../robot/grip';
import { HumanDrive, humanProfile, pacing, type HumanProfile } from './humanize';
import { length, Limb, sub, type Move } from '../robot/limb';
import type { TeacherContext } from './context';
import type { ActionSource, TeacherPhase } from '../sim/controllers/actions';

// A teacher written as a script: a generator that runs to its next `yield` at each decision of the teacher and
// reads the tick and the measurement of that decision from its stage. It commands the two limbs through the
// movements and finger postures it gives them. A script yields a value of T when it ends.
export type Script<T = void> = Generator<void, T, void>;
// One named part of a script as it ran: the ticks it began and ended at, how it ended, and what it noted.
export interface Step {
  name: string;
  phase: TeacherPhase;
  from: number;
  to?: number;
  outcome?: string;
  [note: string]: unknown;
}
// What a limb does each Action period beside following its movement: a step sets the fingers before the arm
// follows, or settles the limb after it.
interface Drive {
  before?(tick: number): void;
  after?(tick: number): void;
}

// What a script works on: the two limbs, the latest decision's tick and measurement, the scene's objects by name,
// and the record of its steps.
export class Stage {
  readonly hz: number;
  // Ticks between two decisions of the script, and between two targets a limb issues.
  readonly stride: number;
  readonly period: number;
  readonly left: Limb;
  readonly right: Limb;
  // The episode's variation when the teacher works in the human style, and nothing in the baseline's.
  readonly human?: HumanProfile;
  // Whether the script has done its work and only stands still.
  finished = false;
  readonly steps: Step[] = [];
  phase: TeacherPhase = 'wait';
  tick = 0;
  measured!: Measurement;
  // The limbs that issue targets, and what each does beside following its movement.
  readonly working = new Map<Limb, Drive>();
  // For each limb and object, the digits that touched the object since the last decision and up to the one before.
  private latched = new Map<string, boolean[]>();
  private touches = new Map<string, boolean[]>();
  // The robot geoms that touched the table at a decision of the step that runs.
  private onTable = new Set<string>();
  private readonly slots = new Map<string, number>();
  constructor(readonly context: TeacherContext) {
    const { spec, pinching, decisionHz } = context;
    this.hz = spec.physicsHz;
    this.stride = spec.physicsHz / decisionHz;
    this.period = Math.round(spec.handTracker.segmentS * spec.physicsHz);
    // Each limb's working frame is its pinch: where the thumb pad meets the index and middle pads.
    this.left = new Limb('left', spec, pinching('left'));
    this.right = new Limb('right', spec, pinching('right'));
    pinch(this.left);
    pinch(this.right);
    this.human = humanProfile(context);
    this.left.human = this.right.human = this.human !== undefined;
    spec.joints.forEach((joint, slot) => this.slots.set(joint.name, slot));
  }
  // How far a limb's working frame stands, at the measured joints, from where it is commanded: the arm lags, or
  // something stops it.
  lag(limb: Limb) {
    const joints = this.context.world.joints(),
      measured = limb.names.map((name) => joints[this.slots.get(name)!]);
    return length(sub(limb.frame(limb.fk(measured)).center, limb.frame().center));
  }
  get spec(): Workcell {
    return this.context.spec;
  }
  get limbs() {
    return [this.left, this.right];
  }
  // An object's measured state, its bounds in its own frame, and its catalog entry.
  object(name: string): ObjectState {
    return this.measured.objects[this.context.slotOf(name)];
  }
  boundsOf(name: string): [Vec3, Vec3] {
    return this.context.entryOf(name).boundsM;
  }
  // The limb on an object's side of the robot.
  near(name: string): Limb {
    return this.object(name).pose[1] >= 0 ? this.left : this.right;
  }
  still(name: string, speedMS = 0.03, turnRadS = 0.3) {
    const object = this.object(name);
    return object.linearSpeed < speedMS && object.angularSpeed < turnRadS;
  }
  // The digits of a limb, thumb first, that touched an object between the last two decisions.
  touched(limb: Limb, name: string): boolean[] {
    return this.touches.get(limb.prefix + name) ?? DIGITS.map(() => false);
  }
  // The whole number of Action periods nearest a duration, in ticks.
  ticks(seconds: number) {
    return Limb.ticks(seconds, this.hz, this.period);
  }
  get seconds() {
    return this.tick / this.hz;
  }
  // The ticks a movement takes in the human style, slowed until no joint exceeds the episode's speeds.
  paced(human: HumanProfile, limb: Limb, move: Move, bounds?: Parameters<typeof pacing>[2]) {
    return limb.pace(move, this.period, this.hz, pacing(human, this.seconds, bounds));
  }
  // Has a limb issue targets from now on, with what it does each period beside following its movement.
  work(limb: Limb, drive: Drive = {}) {
    limb.human = this.human !== undefined;
    this.working.set(limb, drive);
  }
  rest(limb: Limb) {
    limb.move = undefined;
    this.working.delete(limb);
  }
  // Waits until a condition holds, for at most a duration. Returns whether it came to hold.
  *until(holds: () => boolean, seconds: number): Script<boolean> {
    const end = this.tick + seconds * this.hz;
    while (!holds()) {
      if (this.tick >= end) return false;
      yield;
    }
    return true;
  }
  // Waits until a limb's movement has ended and the tracker has taken its last target.
  *arrived(limb: Limb): Script {
    while (limb.move && this.tick < limb.move.start + limb.move.ticks + this.period) yield;
    limb.move = undefined;
  }
  // Runs a part of the script under a name and records how it went: `done` or `failed` for a part that answers
  // yes or no, or the word the part ends with. `notes` adds what the part measured when it ended.
  // A step that ran the robot onto the table lists the geoms that touched it under `onTable`.
  *step<T>(name: string, phase: TeacherPhase, body: Script<T>, notes?: (result: T) => Record<string, unknown>): Script<T> {
    const record: Step = { name, phase, from: this.tick };
    this.steps.push(record);
    this.phase = phase;
    this.onTable = new Set();
    const result = yield* body;
    record.to = this.tick;
    record.outcome = typeof result === 'string' ? result : result === false ? 'failed' : 'done';
    if (this.onTable.size) record.onTable = [...this.onTable].sort();
    Object.assign(record, notes?.(result));
    return result;
  }
  // Takes one tick's measurement: the contacts of every tick count, between the decisions as at them.
  observe(tick: number, measured: Measurement) {
    this.tick = tick;
    this.measured = measured;
    for (const limb of this.limbs)
      this.context.names.forEach((name, slot) => {
        const robot = measured.objects[slot].robot;
        if (!robot.length) return;
        const key = limb.prefix + name,
          latched = this.latched.get(key) ?? DIGITS.map(() => false);
        DIGITS.forEach((digit, d) => (latched[d] ||= robot.some((geom) => geom.startsWith(limb.prefix + digit))));
        this.latched.set(key, latched);
      });
  }
  // Hands the contacts since the last decision to the decision that starts now.
  decide() {
    this.touches = this.latched;
    this.latched = new Map();
    for (const contact of this.context.world.robotContacts())
      if (contact.endsWith(' touches the table')) this.onTable.add(contact.slice(0, -' touches the table'.length));
  }
}

// The action source of a script: it resumes the script at each decision and has the working limbs issue their
// targets each Action period.
export class ScriptedTeacher implements ActionSource {
  readonly stage: Stage;
  private readonly run: Script<unknown>;
  private ended = false;
  private readonly drive?: HumanDrive;
  constructor(context: TeacherContext, script: (stage: Stage) => Script<unknown>) {
    this.stage = new Stage(context);
    this.run = script(this.stage);
    const { human, left, right, period } = this.stage;
    if (human) this.drive = new HumanDrive(human, context.spec, [left, right], period);
  }
  get phase() {
    return this.stage.phase;
  }
  // The steps of the script so far, for a run's result.
  get steps() {
    return this.stage.steps;
  }
  next(tick: number, measured: Measurement): Command['targets'] | undefined {
    const stage = this.stage;
    stage.observe(tick, measured);
    if (tick % stage.stride !== 0) return;
    stage.decide();
    if (!this.ended && this.run.next().done) {
      this.ended = true;
      stage.phase = 'hold';
    }
    if (tick % stage.period !== 0 || (!stage.working.size && !this.drive)) return;
    const targets: Command['targets'] = {};
    for (const [limb, drive] of stage.working) {
      drive.before?.(tick);
      const reference = limb.along(tick, stage.period);
      if (reference) limb.follow(reference, undefined, undefined, undefined, limb.human);
      drive.after?.(tick);
      limb.issue(targets);
    }
    if (this.drive) return this.drive.next(tick, targets, stage.finished || this.ended);
    return targets;
  }
}
// A teacher from a script, for `addTaskTeacher`.
export const scripted =
  (script: (stage: Stage) => Script<unknown>) =>
  (context: TeacherContext): ActionSource =>
    new ScriptedTeacher(context, script);
