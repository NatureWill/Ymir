import { InputError, type Command, type Vec3, type Workcell } from '../../sim/contract';
import type { LimbPose, Measurement, ObjectState } from '../../sim/measurement';
import {
  add,
  arc,
  clamp,
  cross,
  dot,
  ease,
  length,
  Limb,
  mix,
  radians,
  scale,
  sub,
  unit,
  type Axes,
  type Frame,
  type Move,
} from '../../robot/limb';
import {
  closureAt,
  clearanceM,
  DIGITS,
  faces,
  gaps,
  hold,
  hoverM,
  pinch,
  preshapeM,
  squeeze,
  synergy,
} from '../../robot/grip';
import {
  HumanDrive,
  humanDuration,
  humanHome,
  humanProfile,
  pacing,
  shapeFingers,
  shapeMove,
  type HumanProfile,
} from '../../ir/humanize';
import type { ActionSource, TeacherContext } from './source';
import type { TeacherPhase } from './teacher';

// Every value below comes from sums, products, quotients and square roots, which round the same way in
// Bun and in a browser. Trigonometry would let the two hosts issue different targets.

type Stage = 'idle' | 'reach' | 'grasp' | 'carry' | 'place' | 'release' | 'retract';
interface Job {
  // Declared positions of the block to place and of the one it goes on.
  block: number;
  below: number;
  hand: Hand;
  tries: number;
  // Whether the block has been lowered toward the tower, and whether the hand has let go of it there.
  placing: boolean;
  done: boolean;
}
class Hand extends Limb {
  stage: Stage = 'idle';
  since = 0;
  job?: Job;
  // Closure of the thumb, index and middle finger along the synergy, and where each first touched.
  closure = [0, 0, 0];
  touched: (number | undefined)[] = [];
  // Whether each digit touched the block since the last decision.
  latched = [false, false, false];
  streak = [false, false, false];
  // Decisions in a row without the block between the thumb and a finger.
  lost = 0;
  // Whether the hand is letting go of a block it missed or lost.
  failed = false;
  released = false;
  goal?: Frame;
  // The lowest the pinch may go while placing.
  floor = 0;
  // The joints a withdrawal ends at.
  rest: number[];
  readonly links: string[];
  constructor(side: 'left' | 'right', spec: Workcell, fk: (q: number[]) => LimbPose) {
    super(side, spec, fk);
    this.links = DIGITS.slice(0, 3).map((digit) => this.prefix + digit);
    this.rest = [...this.home.slice(0, 7), ...this.hand.rest];
    pinch(this);
  }
}

// Stacks the goal's blocks into one tower with both hands. Each hand moves the way a person's does: a
// minimum-jerk reach that comes down on the block from above, fingers that open wider than the block on
// the way and close as the hand slows, a thumb, index and middle pinch whose digits each close until they
// meet the block, and a release once the block touches the one below. It reads block poses and contacts
// and plans on the model at its own commanded joints.
export class StackTeacher implements ActionSource {
  phase: TeacherPhase = 'wait';
  private readonly hands: Hand[];
  private jobs?: Job[];
  private readonly stride: number;
  private readonly period: number;
  private readonly hz: number;
  // Pad gap against closure of the grasp synergy, in steps of a twentieth.
  private readonly aperture: number[];
  private readonly drivenBy?: HumanDrive;
  constructor(
    spec: Workcell,
    limb: (side: 'left' | 'right') => (q: number[]) => LimbPose,
    // Declared positions of the goal's blocks, from the bottom of the tower when the goal orders them.
    private readonly slots: number[],
    private readonly ordered: boolean,
    private readonly bounds: [Vec3, Vec3][],
    decisionHz: number,
    private readonly human?: HumanProfile
  ) {
    this.hz = spec.physicsHz;
    this.stride = spec.physicsHz / decisionHz;
    // One target per Action period, as the hardware stream publishes them. Faster targets would queue in
    // the hand's reference.
    this.period = Math.round(spec.handTracker.segmentS * spec.physicsHz);
    const [left, right] = (['left', 'right'] as const).map((side) => new Hand(side, spec, limb(side)));
    this.hands = [left, right];
    if (human) {
      this.drivenBy = new HumanDrive(human, spec, [left, right], this.period);
      for (const hand of this.hands) {
        hand.human = true;
        hand.rest = humanHome(human, hand, hand.hand.rest);
      }
    }
    const [hand] = this.hands;
    this.aperture = gaps(hand);
  }
  private closureAt(distance: number) {
    return closureAt(this.aperture, distance);
  }
  next(tick: number, measured: Measurement): Command['targets'] | undefined {
    for (const hand of this.hands) {
      if (!hand.job || hand.stage === 'idle' || hand.stage === 'retract') continue;
      const { robot } = measured.objects[hand.job.block];
      hand.links.forEach((link, d) => (hand.latched[d] ||= robot.some((name) => name.startsWith(link))));
    }
    if (tick % this.stride !== 0) return;
    this.decide(tick, measured);
    if (tick % this.period !== 0) return;
    const targets: Command['targets'] = {};
    for (const hand of this.hands) this.drive(hand, tick, measured, targets);
    if (this.drivenBy) return this.drivenBy.next(tick, targets, this.phase === 'hold');
    return Object.keys(targets).length ? targets : undefined;
  }
  // Sets a hand's movement, which the human style shapes and slows.
  private move(hand: Hand, move: Move) {
    const { human, hz, period } = this;
    hand.move = move;
    if (!human) return;
    const at = move.start / hz;
    move.ticks = this.ticks(humanDuration(human, move.ticks / hz, length(sub(move.to.center, move.from.center)), at));
    move.fingers = shapeFingers(human, move.fingers);
    shapeMove(human, hand, move);
    move.ticks = hand.pace(move, period, hz, pacing(human, at));
  }
  private enter(hand: Hand, stage: Stage, tick: number) {
    hand.stage = stage;
    hand.since = tick;
    hand.lost = 0;
    if (stage !== 'release') hand.failed = hand.released = false;
    if (stage !== 'idle') this.phase = stage;
  }
  // The tower from the bottom, and which hand moves each block onto it.
  private plan(measured: Measurement) {
    const at = (slot: number) => measured.objects[slot].pose;
    let order = this.slots;
    if (!this.ordered) {
      // The block nearest the middle of the table stays as the base, and the nearest of the others goes first.
      const base = order.reduce((best, slot) => (Math.abs(at(slot)[1]) < Math.abs(at(best)[1]) ? slot : best));
      const far = (slot: number) => Math.abs(at(slot)[1] - at(base)[1]);
      order = [base, ...order.filter((slot) => slot !== base).sort((a, b) => far(a) - far(b))];
    }
    const base = at(order[0]);
    return order.slice(1).map((block, i): Job => ({
      block,
      below: order[i],
      // A block is taken by the hand on its side of the tower.
      hand: this.hands[at(block)[1] >= base[1] ? 0 : 1],
      tries: 0,
      placing: false,
      done: false,
    }));
  }
  private bound(slot: number) {
    return this.bounds[this.slots.indexOf(slot)];
  }
  // Where the pinch holds a resting block: across the two faces that look along the table's depth, with
  // the pads on the upper half of the faces and the wrist leaning to the hand's side.
  private grasp(hand: Hand, block: ObjectState, slot: number): Frame {
    const { normal } = faces(block.pose, this.bound(slot));
    return hold([block.pose[0], block.pose[1], block.pose[2] - 0.007], normal, hand.sign);
  }
  private reach(hand: Hand, job: Job, tick: number, measured: Measurement) {
    const block = measured.objects[job.block];
    const from = hand.frame(),
      to = this.grasp(hand, block, job.block);
    const { halfWidth } = faces(block.pose, this.bound(job.block));
    const ready = this.closureAt(2 * halfWidth + hand.hand.padM + 2 * clearanceM),
      wide = this.closureAt(2 * halfWidth + hand.hand.padM + preshapeM);
    const start = hand.q.slice(7);
    const open = synergy([wide, wide, wide], [], hand.hand);
    const lifted = hand.stage === 'release';
    hand.job = job;
    hand.closure = [ready, ready, ready];
    hand.touched = [];
    this.move(hand, {
      start: tick,
      // Farther reaches take longer, as a person's do: at 2.4 s a meter the wrist stays under 1 m/s on a reach across
      // half the table, where 1.6 s a meter took it to 1.2 m/s.
      ticks: this.ticks(0.85 + 2.4 * length(sub(to.center, from.center))),
      from,
      to,
      // The fingers pass over the block's top edge and come down its faces.
      ...arc(from.center[2], to.center[2], lifted ? 0.2 : 0, lifted ? 0.03 : 0, 0.3, 0.025),
      // The forearm turns through most of the reach, slowly enough for the arm's joints.
      turnBy: 0.85,
      // The hand opens to its widest about two thirds of the way and closes around the block as it slows.
      fingers: (s) =>
        s < 0.62
          ? mix(start, open, ease(s / 0.62))
          : synergy(hand.closure.map((c) => wide + (c - wide) * ease((s - 0.62) / 0.38)), [], hand.hand),
      posture: hand.elbow,
      pull: 0.02,
    });
    this.enter(hand, 'reach', tick);
  }
  private retract(hand: Hand, tick: number) {
    const from = hand.frame(),
      to = hand.frame(hand.fk(hand.rest));
    const start = hand.q.slice(7);
    this.move(hand, {
      start: tick,
      ticks: this.ticks(0.75 + 2.4 * length(sub(to.center, from.center))),
      from,
      to,
      ...arc(from.center[2], to.center[2], 0.2, 0.03, 0, 0),
      turnBy: 1,
      fingers: (s) => mix(start, hand.rest.slice(7), ease(s)),
      posture: hand.rest.slice(0, 7),
      pull: 0.08,
    });
    this.enter(hand, 'retract', tick);
  }
  private ticks(seconds: number) {
    return Limb.ticks(seconds, this.hz, this.period);
  }
  // Where the tower seats the job's block: centered on the block below, resting on its top.
  private seat(job: Job, measured: Measurement): Vec3 {
    const below = measured.objects[job.below],
      block = measured.objects[job.block];
    return [
      below.pose[0],
      below.pose[1],
      below.pose[2] +
        faces(below.pose, this.bound(job.below)).halfHeight +
        faces(block.pose, this.bound(job.block)).halfHeight,
    ];
  }
  private decide(tick: number, measured: Measurement) {
    if (!this.jobs) {
      const still = this.slots.every((slot) => {
        const o = measured.objects[slot];
        return o.table && o.linearSpeed < 0.03 && o.angularSpeed < 0.3;
      });
      if (!still) return;
      this.jobs = this.plan(measured);
    }
    const jobs = this.jobs;
    for (const hand of this.hands) this.advance(hand, tick, measured);
    // A hand sets out for its block once the block before it is on its way down to the tower.
    const next = jobs.findIndex((job) => !job.done && job.hand.job !== job);
    if (next >= 0 && (next === 0 || jobs[next - 1].placing || jobs[next - 1].done)) {
      const job = jobs[next],
        block = measured.objects[job.block];
      const free = job.hand.stage === 'idle' || (job.hand.stage === 'release' && job.hand.released);
      if (free && job.tries < 3 && block.linearSpeed < 0.03 && block.angularSpeed < 0.3) {
        job.tries++;
        this.reach(job.hand, job, tick, measured);
      }
    }
    // A hand with no block to fetch right away leaves the tower to the other one.
    for (const hand of this.hands) if (hand.stage === 'release' && hand.released) this.retract(hand, tick);
    if (this.hands.every((hand) => hand.stage === 'idle')) this.phase = 'hold';
  }
  private advance(hand: Hand, tick: number, measured: Measurement) {
    const job = hand.job,
      move = hand.move;
    const latched = hand.latched;
    hand.latched = [false, false, false];
    if (hand.stage === 'idle' || !job) return;
    const ended = move !== undefined && tick >= move.start + move.ticks + this.period;
    const block = measured.objects[job.block];
    const held = latched[0] && latched[1] && latched[2];
    hand.lost = latched[0] && (latched[1] || latched[2]) ? 0 : hand.lost + 1;
    switch (hand.stage) {
      case 'reach':
        if (ended) {
          hand.move = undefined;
          this.enter(hand, 'grasp', tick);
        }
        return;
      case 'grasp': {
        // Each digit closes until it meets the block, then presses a little further.
        // A touch counts once it lasts from one decision to the next.
        latched.forEach((touch, d) => {
          if (touch && hand.streak[d]) hand.touched[d] ??= hand.closure[d];
          hand.streak[d] = touch;
        });
        const pressed = [0, 1, 2].every(
          (d) => hand.touched[d] === undefined || hand.closure[d] >= hand.touched[d]! + squeeze
        );
        // The other hand has to be well on its way out of the tower before this one sets off for it.
        const clear = this.hands.every(
          (other) =>
            other === hand ||
            !['carry', 'place', 'release', 'retract'].includes(other.stage) ||
            (other.stage === 'retract' && (!other.move || tick > other.move.start + other.move.ticks / 2))
        );
        if (held && pressed && hand.touched[0] !== undefined && clear) this.carry(hand, job, tick, measured);
        else if (tick - hand.since > this.hz * 1.5 && !held) this.abandon(hand, job, tick);
        break;
      }
      case 'carry':
        if (hand.lost > 6) this.abandon(hand, job, tick);
        else if (ended) {
          hand.goal = { center: [...move!.to.center], axes: move!.to.axes };
          hand.floor = hand.goal.center[2] - hoverM - 0.006;
          hand.move = undefined;
          job.placing = true;
          this.enter(hand, 'place', tick);
        }
        break;
      case 'place':
        if (hand.lost > 6) this.abandon(hand, job, tick);
        else if (block.touching.includes(job.below) || hand.goal!.center[2] <= hand.floor) {
          hand.goal = undefined;
          this.enter(hand, 'release', tick);
        }
        break;
      case 'release':
        // The job is done once the open hand no longer touches the block it placed.
        if (tick - hand.since >= this.hz * 0.3 && (hand.failed || !block.robot.length)) {
          job.done = !hand.failed;
          hand.released = true;
        }
        break;
      case 'retract':
        if (ended) {
          hand.move = undefined;
          hand.q = [...hand.rest];
        }
        break;
    }
  }
  // Lifts the held block, carries it over the tower and lowers it to just above its seat.
  private carry(hand: Hand, job: Job, tick: number, measured: Measurement) {
    const block = measured.objects[job.block],
      from = hand.frame();
    const seat = this.seat(job, measured);
    // The hand turns about the vertical by the angle between the faces of the two blocks, which squares
    // the carried block with the one below.
    const here = faces(block.pose, this.bound(job.block)).normal,
      there = faces(measured.objects[job.below].pose, this.bound(job.below)).normal;
    const cos = dot(here, there),
      sin = cross(here, there)[2];
    const turned = from.axes.map(
      ([x, y, z]): Vec3 => [cos * x - sin * y, sin * x + cos * y, z]
    );
    const fingers = hand.q.slice(7);
    const travel = sub([seat[0], seat[1], seat[2] + hoverM], block.pose.slice(0, 3) as Vec3);
    this.move(hand, {
      start: tick,
      ticks: this.ticks(0.9 + 2.4 * length(travel)),
      from,
      // The hand moves by what the block still has to travel, whatever its place in the grasp.
      to: { center: add(from.center, travel), axes: turned as Axes },
      ...arc(from.center[2], from.center[2] + travel[2], 0.15, 0.012, 0.25, 0.03),
      turnBy: 0.75,
      fingers: () => fingers,
      posture: hand.elbow,
      pull: 0.02,
    });
    this.enter(hand, 'carry', tick);
  }
  // Opens the hand on a block that was missed or lost. The hand then withdraws, and the block is reached
  // for again once it rests.
  private abandon(hand: Hand, job: Job, tick: number) {
    job.placing = false;
    hand.failed = true;
    hand.move = hand.goal = undefined;
    this.enter(hand, 'release', tick);
  }
  // Issues one hand's joint targets for the Action period that starts at this tick.
  private drive(hand: Hand, tick: number, measured: Measurement, targets: Record<string, number>) {
    const { stage, move, job } = hand;
    if (stage === 'idle') return;
    const dt = this.period / this.hz;
    let reference: Frame | undefined;
    if (move) {
      reference = hand.along(tick, this.period);
    } else if (stage === 'grasp') {
      // The pads close at about 100 mm/s.
      hand.closure = hand.closure.map((c, d) => Math.min(c + 2 * dt, (hand.touched[d] ?? 1.5 - squeeze) + squeeze));
      hand.q.splice(7, 20, ...synergy(hand.closure, hand.touched, hand.hand));
    } else if (stage === 'place' && hand.goal && job) {
      // Lowers the block at 40 mm/s while steering its measured center onto the seat.
      const block = measured.objects[job.block].pose,
        seat = this.seat(job, measured);
      const goal = hand.goal.center;
      goal[0] += clamp(0.2 * (seat[0] - block[0]), -0.002, 0.002);
      goal[1] += clamp(0.2 * (seat[1] - block[1]), -0.002, 0.002);
      goal[2] -= 0.04 * dt;
      reference = hand.goal;
    } else if (stage === 'release' && job) {
      const { halfWidth } = faces(measured.objects[job.block].pose, this.bound(job.block));
      const wide = this.closureAt(2 * halfWidth + hand.hand.padM + 0.03);
      const s = ease(clamp((tick + this.period - hand.since) / (0.25 * this.hz), 0, 1));
      // The digits first ease their press, then open along the synergy.
      hand.q.splice(7, 20, ...synergy(hand.closure.map((c) => c + s * (Math.min(c, wide) - c)), hand.touched, hand.hand));
    }
    if (reference) hand.follow(reference, undefined, undefined, undefined, hand.human);
    hand.issue(targets);
    // The arm ends a withdrawal exactly at home.
    if (stage === 'retract' && !move) {
      hand.job = undefined;
      this.enter(hand, 'idle', tick);
    }
  }
}

export function stackTeacher(context: TeacherContext) {
  const { goal, spec, pinching, slotOf, entryOf, decisionHz } = context;
  if (goal.type !== 'stack@1') throw new InputError('/policy', 'This teacher performs a stack@1 goal');
  const { objects, ordered } = goal;
  return new StackTeacher(
    spec,
    pinching,
    objects.map(slotOf),
    ordered === true,
    objects.map((name) => entryOf(name).boundsM),
    decisionHz,
    humanProfile(context)
  );
}
