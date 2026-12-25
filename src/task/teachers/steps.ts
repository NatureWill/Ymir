import type { Vec3 } from '../../sim/contract';
import { closureAt, clearanceM, DIGITS, faces, gaps, grip, hold, preshapeM, squeeze } from './grip';
import { onset, openingS } from '../../ir/humanize';
import { add, arc, axesOf, clamp, ease, length, Limb, mix, pullAt, scale, sub, type Frame, type Move } from './limb';
import type { Script, Stage } from './script';

// The steps a script takes an object with from above and sets it down: each is a part of a script that commands
// one limb and ends on what the script measures, a movement's end, a touch or a time limit. Every value comes from
// sums, products, quotients and square roots, which round the same way in Bun and in a browser.

// How far below the object's top the pinch closes, how high above where it closes the pinch stands when the hand
// arrives over the object, and how far the object's top has to lie below where the pinch starts.
const depthM = 0.04,
  overM = depthM + 0.02,
  sweepM = 0.1;

// The middle of a container's interior on its floor, and the height of its rim.
export function interior(stage: Stage, container: string) {
  const pose = stage.object(container).pose,
    axes = axesOf(pose),
    [low, high] = stage.context.entryOf(container).interiorM!;
  const middle = add(
    pose.slice(0, 3) as Vec3,
    add(scale(axes[0], (low[0] + high[0]) / 2), scale(axes[1], (low[1] + high[1]) / 2))
  );
  return { floor: [middle[0], middle[1], pose[2] + low[2]] as Vec3, rim: pose[2] + high[2] };
}
// Whether an object's center lies in a container's interior, below its rim, and off the table.
export function inside(stage: Stage, name: string, container: string) {
  const pose = stage.object(container).pose,
    axes = axesOf(pose),
    object = stage.object(name),
    offset = sub(object.pose.slice(0, 3) as Vec3, pose.slice(0, 3) as Vec3),
    [low, high] = stage.context.entryOf(container).interiorM!;
  return (
    !object.table &&
    [0, 1, 2].every((k) => {
      const along = offset[0] * axes[k][0] + offset[1] * axes[k][1] + offset[2] * axes[k][2];
      return along > low[k] && along < high[k];
    })
  );
}
// Where a carried object's bottom stands when the hand lets it go into a container, and the height its bottom
// clears on the way. The hand stays out of the container: over a deep one the bottom stands above the rim, since
// the forearm of a hand that reaches across would come down onto the near wall, and over a shallow one just below
// the rim or above the floor.
export function dropInto(stage: Stage, container: string, overRimM = 0.08) {
  const { floor, rim } = interior(stage, container),
    bottom = rim - floor[2] > 0.08 ? rim + 0.05 : Math.max(floor[2] + 0.015, rim - 0.01);
  return { bottomAt: [floor[0], floor[1], bottom] as Vec3, clearZ: rim + overRimM };
}

// One limb's precision grip from above: the thumb pad against the finger pads, with the ring and little finger
// closing around the object too. The steps keep the grip's state between them: how far each digit has closed and
// where it met the object.
export class Pinch {
  private closure = DIGITS.map(() => 0);
  private met: (number | undefined)[] = [];
  // Decisions in a row without the object between the thumb and a finger.
  private lost = 0;
  private readonly gap: number[];
  constructor(
    readonly stage: Stage,
    readonly limb: Limb
  ) {
    this.gap = gaps(limb);
  }
  // Whether the object is between the thumb and a finger: both touched it since the last decision.
  holds(name: string) {
    const touched = this.stage.touched(this.limb, name);
    return touched[0] && touched.slice(1).some(Boolean);
  }
  // Whether the pinch spans the object and can come down over it from where the hand stands.
  fits(name: string) {
    const { limb, stage } = this,
      pose = stage.object(name).pose,
      { halfWidth, halfHeight } = faces(pose, stage.boundsOf(name));
    return (
      2 * halfWidth + limb.hand.padM + 2 * clearanceM <= this.gap[0] &&
      pose[2] + halfHeight + sweepM <= limb.frame().center[2]
    );
  }
  // Brings the open hand down over the object, the pads a small clearance from its two faces. `shift` moves where
  // the pinch closes from the object's middle, in world, and `lean` is the sine and cosine of how far the wrist
  // leans from the vertical toward the hand's own side, about 28 degrees unless given, or away from it when the
  // sine is negative.
  reach(name: string, options: { shift?: Vec3; lean?: [number, number] } = {}): Script {
    return this.stage.step(`reach ${name}`, 'reach', this.reaching(name, options), () => ({
      offM: this.offset(name),
      lagM: this.stage.lag(this.limb),
    }));
  }
  private *reaching(name: string, { shift = [0, 0, 0], lean }: { shift?: Vec3; lean?: [number, number] }): Script {
    const { limb, stage } = this,
      pose = stage.object(name).pose,
      { normal, halfWidth, halfHeight } = faces(pose, stage.boundsOf(name));
    const from = limb.frame(),
      to = hold(
        add([pose[0], pose[1], pose[2] + halfHeight - Math.min(depthM, halfHeight + 0.006)], shift),
        normal,
        limb.sign,
        undefined,
        lean
      );
    const { padM } = limb.hand;
    const ready = closureAt(this.gap, 2 * halfWidth + padM + 2 * clearanceM),
      wide = closureAt(this.gap, 2 * halfWidth + padM + preshapeM);
    const start = limb.q.slice(7);
    const open = grip(
      DIGITS.map(() => wide),
      [],
      true,
      limb.hand
    );
    // A hand that starts too low to come down over the object rises first.
    const rise = Math.max(0, pose[2] + halfHeight + sweepM - from.center[2]);
    this.closure = DIGITS.map(() => ready);
    this.met = [];
    this.lost = 0;
    limb.move = {
      start: stage.tick,
      ticks: stage.ticks(0.85 + 1.6 * length(sub(to.center, from.center))),
      from,
      to,
      // The hand comes down over the object and lowers its fingers around it.
      ...arc(from.center[2], to.center[2], rise > 0 ? 0.3 : 0, rise, 0.3, overM),
      turnBy: 0.85,
      // The hand opens wider than the object on the way and closes to a small clearance as it arrives.
      fingers: (s) =>
        s < 0.62
          ? mix(start, open, ease(s / 0.62))
          : grip(
              this.closure.map((c) => wide + (c - wide) * ease((s - 0.62) / 0.38)),
              [],
              true,
              limb.hand
            ),
      posture: limb.elbow,
      pull: 0.02,
    };
    if (stage.human) limb.move.ticks = stage.paced(stage.human, limb, limb.move);
    stage.work(limb);
    yield* stage.arrived(limb);
  }
  // Closes each digit until it has met the object at two decisions in a row, then presses. Answers whether the
  // object is held when all digits have pressed, within a second and a half. `digits` names the ones that close,
  // thumb first, all five unless given: the thumb and one finger alone hold an object on a line it can swing about.
  // `most` is the closure along the synergy that a digit which meets nothing closes to, 1.5 unless given, where
  // the pads have not yet met on an object narrower than about 25 mm, as the cap of a tube.
  close(name: string, { digits = DIGITS.map(() => true), most = 1.5 }: { digits?: boolean[]; most?: number } = {}): Script<boolean> {
    return this.stage.step(`close on ${name}`, 'grasp', this.closing(name, digits, most), () => ({
      digits: DIGITS.map((_, d) => this.met[d] !== undefined),
    }));
  }
  private *closing(name: string, digits: boolean[], most: number): Script<boolean> {
    const { limb, stage } = this,
      since = stage.tick,
      streak = DIGITS.map(() => false),
      dt = stage.period / stage.hz;
    const ready = [...this.closure];
    const limit = (d: number) => (digits[d] ? (this.met[d] ?? most - squeeze) + squeeze : ready[d]);
    stage.work(limb, {
      before: (tick) => {
        const rate = stage.human ? 2 * onset((tick + stage.period - since) / stage.hz) : 2;
        this.closure = this.closure.map((c, d) => Math.min(c + rate * dt, limit(d)));
        limb.q.splice(7, 20, ...grip(this.closure, this.met, true, limb.hand));
      },
    });
    for (;;) {
      yield;
      stage.touched(limb, name).forEach((touch, d) => {
        if (touch && streak[d]) this.met[d] ??= this.closure[d];
        streak[d] = touch;
      });
      if (this.closure.every((c, d) => c >= limit(d)) && this.met[0] !== undefined && this.holds(name)) break;
      if (stage.tick - since > stage.hz * 1.5) return false;
    }
    // The fingers stay as they pressed.
    stage.work(limb);
    return true;
  }
  // Lifts the held object until its bottom clears `clearZ`, carries it and lowers it until its bottom stands at
  // `bottomAt`, in `pace` times the usual time: a way that rises over a wall and comes down behind it takes
  // longer. Answers whether the object was still held when the hand arrived.
  carry(name: string, bottomAt: Vec3, clearZ: number, pace = 1): Script<boolean> {
    return this.stage.step(`carry ${name}`, 'carry', this.carrying(name, bottomAt, clearZ, pace), () => ({
      offM: this.offset(name),
    }));
  }
  private *carrying(name: string, bottomAt: Vec3, clearZ: number, pace: number): Script<boolean> {
    const { limb, stage } = this,
      [low] = stage.boundsOf(name),
      at = stage.object(name).pose.slice(0, 3) as Vec3,
      from = limb.frame();
    const travel = sub([bottomAt[0], bottomAt[1], bottomAt[2] - low[2]], at),
      to: Frame = { center: add(from.center, travel), axes: from.axes };
    const fingers = limb.q.slice(7);
    limb.move = {
      start: stage.tick,
      ticks: stage.ticks(pace * (1.0 + 2.0 * length(travel))),
      from,
      to,
      ...arc(
        from.center[2],
        to.center[2],
        0.25,
        Math.max(0.02, clearZ - (at[2] + low[2])),
        0.25,
        Math.max(0.02, clearZ - bottomAt[2])
      ),
      turnBy: 1,
      fingers: () => fingers,
      posture: limb.elbow,
      pull: 0.02,
    };
    if (stage.human) limb.move.ticks = stage.paced(stage.human, limb, limb.move);
    stage.work(limb);
    this.lost = 0;
    while (limb.move && stage.tick < limb.move.start + limb.move.ticks + stage.period) {
      yield;
      this.lost = this.holds(name) ? 0 : this.lost + 1;
      // The object left the grasp on the way.
      if (this.lost > 6) break;
    }
    limb.move = undefined;
    return this.lost <= 6;
  }
  // Opens the digits to a small clearance around the object and waits until the hand is off it.
  open(name: string): Script<boolean> {
    return this.stage.step(`let go of ${name}`, 'release', this.opening(name));
  }
  private *opening(name: string): Script<boolean> {
    const { limb, stage } = this,
      since = stage.tick,
      closed = [...this.closure];
    const wideNow = () => closureAt(this.gap, 2 * faces(stage.object(name).pose, stage.boundsOf(name)).halfWidth + limb.hand.padM + 0.03);
    let openS = 0.25;
    if (stage.human) {
      const open = wideNow();
      openS = Math.max(openS, openingS(stage.human, limb.q.slice(7), grip(closed.map((c) => Math.min(c, open)), this.met, true, limb.hand)));
    }
    stage.work(limb, {
      before: (tick) => {
        const wide = wideNow(),
          s = ease(clamp((tick + stage.period - since) / (openS * stage.hz), 0, 1));
        this.closure = closed.map((c) => c + s * (Math.min(c, wide) - c));
        limb.q.splice(7, 20, ...grip(this.closure, this.met, true, limb.hand));
      },
    });
    while (stage.tick - since < stage.hz * Math.max(0.3, stage.human ? openS + 0.05 : 0) || stage.object(name).robot.length) {
      if (stage.tick - since > stage.hz * 2) return false;
      yield;
    }
    stage.work(limb);
    return true;
  }
  // Takes the hand home with its fingers at rest. It first rises until the pinch stands at `clearZ`.
  retract(clearZ: number): Script {
    return this.stage.step('retract', 'retract', this.retracting(clearZ));
  }
  private *retracting(clearZ: number): Script {
    const { limb, stage } = this,
      from = limb.frame(),
      to = limb.frame(limb.fk(limb.home)),
      start = limb.q.slice(7);
    const move: Move = (limb.move = {
      start: stage.tick,
      ticks: stage.ticks(1.05 + 1.6 * length(sub(to.center, from.center))),
      from,
      to,
      // The hand rises clear before it travels and turns.
      ...arc(from.center[2], to.center[2], 0.25, Math.max(overM, clearZ - from.center[2]), 0, 0),
      turnBy: 1,
      fingers: (s: number) => mix(start, limb.hand.rest, ease(Math.min(1, s / 0.7))),
      posture: limb.home.slice(0, 7),
      pull: 0.08,
    });
    const { human } = stage,
      timeAt = (tick: number) => clamp((tick + stage.period - move.start) / move.ticks, 0, 1);
    if (human) move.ticks = stage.paced(human, limb, move, { most: 2.5, pullFrom: 0 });
    const end = move.start + move.ticks;
    // The arm ends a withdrawal exactly at home. In the human style it is drawn there gradually and eases into it.
    stage.work(limb, {
      before: (tick) => {
        if (human) move.pull = pullAt(timeAt(tick), 0, 0.08);
      },
      after: (tick) => {
        const blend = human ? ease(clamp((timeAt(tick) - 0.82) / 0.18, 0, 1)) : 0;
        if (blend) for (let j = 0; j < 7; j++) limb.q[j] += (limb.home[j] - limb.q[j]) * blend;
        if (tick >= end) limb.q = [...limb.home.slice(0, 7), ...limb.hand.rest];
      },
    });
    while (stage.tick <= end) yield;
    stage.rest(limb);
  }
  // How far the object's center lies from where the pinch is commanded, in meters.
  private offset(name: string) {
    return length(sub(this.stage.object(name).pose.slice(0, 3) as Vec3, this.limb.frame().center));
  }
}
