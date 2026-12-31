import { Matrix3 } from 'three/src/math/Matrix3.js';
import { Vector3 } from 'three/src/math/Vector3.js';
import { InputError, type Command, type Vec3 } from '../../sim/contract';
import type { FingertipState, Measurement } from '../../sim/measurement';
import { HumanDrive, humanProfile } from '../../ir/humanize';
import { Limb } from '../../robot/limb';
import type { ActionSource, TeacherContext } from './source';

import type { TeacherPhase } from '../../sim/controllers/actions';

export type { TeacherPhase };

// One damped least-squares position step, using the measured translational Jacobian.
function reach(hand: FingertipState, goal: Vec3): Command['targets'] {
  const dampingSquared = 0.045 ** 2;
  const normal = new Matrix3().multiplyScalar(dampingSquared);
  for (const { jacobian } of hand.arm) {
    for (let col = 0; col < 3; col++)
      for (let row = 0; row < 3; row++) normal.elements[col * 3 + row] += jacobian[row] * jacobian[col];
  }
  const step = new Vector3()
    .fromArray(goal)
    .sub(new Vector3().fromArray(hand.position))
    .applyMatrix3(normal.invert());
  const deltas = hand.arm.map(({ jacobian: [x, y, z] }) => x * step.x + y * step.y + z * step.z);
  const scale = 0.22 / Math.max(0.22, ...deltas.map(Math.abs));
  const targets: Command['targets'] = {};
  for (const [i, { joint, angle }] of hand.arm.entries()) {
    const target = Math.round((angle + scale * deltas[i]) * 1e6) / 1e6;
    targets[joint.name] = Math.max(joint.lower, Math.min(joint.upper, target));
  }
  return targets;
}

export class PushTeacher implements ActionSource {
  phase: TeacherPhase = 'wait';
  private contactY?: number;
  private readonly direction: number;
  private readonly handPrefix: string;
  // `slot` is the declared position of the object to push, and `halfSize` half its width along y.
  constructor(
    private readHand: () => FingertipState,
    side: 'left' | 'right',
    private slot: number,
    private halfSize: number,
    private minTravel: number,
    private stride: number,
    private human?: HumanDrive
  ) {
    this.direction = side === 'left' ? 1 : -1;
    this.handPrefix = side === 'left' ? 'l_' : 'r_';
  }
  next(tick: number, measured: Measurement): Command['targets'] | undefined {
    const targets = this.decide(tick, measured);
    if (!this.human) return targets;
    // In the human style the arm still travels, and the free arm sways, once the last target is given.
    if (tick % this.stride === 0) return this.human.next(tick, targets ?? {}, false);
  }
  private decide(tick: number, measured: Measurement): Command['targets'] | undefined {
    if (this.phase === 'retract') return;
    const state = measured.objects[this.slot],
      [x, y, z] = state.pose;
    // Latch even a single physics tick of contact between control decisions.
    if (
      this.phase !== 'wait' &&
      this.contactY === undefined &&
      state.robot.some((name) => name.startsWith(this.handPrefix))
    )
      this.contactY = y;
    if (tick % this.stride !== 0) return;
    if (this.phase === 'wait') {
      if (!state.table || state.linearSpeed > 0.03 || state.angularSpeed > 0.3) return;
      this.phase = 'approach';
    }
    const hand = this.readHand();
    if (this.contactY !== undefined && (this.contactY - y) * this.direction >= this.minTravel + 0.003) {
      this.phase = 'retract';
      return Object.fromEntries(hand.arm.map(({ joint }) => [joint.name, joint.home]));
    }
    const approach: Vec3 = [x + 0.006, y + this.direction * (this.halfSize + 0.025), z];
    if (this.phase === 'approach') {
      const [tx, ty, tz] = hand.position;
      if (
        this.contactY === undefined &&
        Math.hypot(tx - approach[0], ty - approach[1], tz - approach[2]) > 0.016
      )
        return reach(hand, approach);
      this.phase = 'push';
    }
    return reach(hand, [x + 0.006, y - this.direction * (this.halfSize + 0.017), z - 0.002]);
  }
}

// The released object falls under gravity while the servos hold the reset pose.
export const settleTeacher = (): ActionSource => ({ phase: 'hold', next: () => undefined });
export function pushTeacher(context: TeacherContext) {
  const { goal, names, primary: slot, world, initial, entryOf, decisionHz } = context;
  if (goal.type !== 'push@1') throw new InputError('/policy', 'This teacher performs a push@1 goal');
  const side = initial[slot][1] >= 0 ? 'left' : 'right',
    [[, low], [, high]] = entryOf(names[slot]).boundsM;
  // The teacher reaches with the pinky tip, moving the seven joints of its arm.
  const arm = Array.from({ length: 7 }, (_, i) => `${side}_joint${i + 1}`);
  const stride = world.spec.physicsHz / decisionHz,
    profile = humanProfile(context);
  const human =
    profile &&
    new HumanDrive(
      profile,
      world.spec,
      [new Limb('left', world.spec, context.pinching('left')), new Limb('right', world.spec, context.pinching('right'))],
      stride,
      profile.armRadS
    );
  return new PushTeacher(
    world.trackBody(side === 'left' ? 'l_pinky_tip' : 'r_pinky_tip', arm),
    side,
    slot,
    (high - low) / 2,
    goal.minTravelM,
    stride,
    human
  );
}
