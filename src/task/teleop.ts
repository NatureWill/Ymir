import type { Physics } from '../physics/mujoco';
import type { ActionSource } from '../sim/controllers/actions';
import type { Measurement } from '../sim/measurement';
import { planFingers } from './manipulation/hand';
import { posePath } from './manipulation/motion';
import { readIntent, type TeleopAction, type TeleopProgram } from './manipulation/action';
import { ManipulationController } from './manipulation/controller';

export * from './manipulation/action';
export { program, seq, goto, done, trap, probeSurface, pourAroundPivot, pickAndLift, inHandSwap } from '../ir/builder';
export { readManipulationIR, ManipulationIRSchema, type DigitRole, type ManipulationIR, type ExecutionReceipt, type Diagnostic } from '../ir/schema';
export { lowerLegacyIntent } from '../ir/lower-legacy';
export type { CompiledProgram } from '../ir/compiler';

// Adapter for live controls and tick-scheduled teleoperation programs.
export class TeleopController extends ManipulationController implements ActionSource {
  readonly phase = 'play' as const;
  private cursor = 0;
  private readonly scheduled: { status: NonNullable<ReturnType<ManipulationController['status']>>; name: string; from: number }[] = [];
  get steps() {
    if (this.program?.format !== 'ymir-teleop@1') return undefined;
    return this.scheduled.map(({ status, name, from }) => {
      return { name, from, ...status, to: status.endTick, outcome: status.reason };
    });
  }
  constructor(world: Physics, tableTopM: number, private readonly program?: TeleopProgram) {
    super(world, tableTopM);
  }
  state() {
    return this.captureState();
  }
  // Preview the requested pose without submitting anything, advancing physics or sampling a mutable plan.
  preview(input: unknown, joints: number[]) {
    const action = readIntent(input);
    if (action.type !== 'nudge' || action.side === 'both') throw new Error('Expected a single-hand nudge');
    const hand = this.hands[action.side];
    const pose = hand.fk(hand.jointSlots.map(i => joints[i]));
    const path = posePath(hand, action, pose, this.cameraBasis);
    const limited: string[] = [];
    const end = path.sample(1);
    if (path.angle || path.travel.some(Boolean)) end.center = this.clampTarget(end.center, limited);
    const { changes } = planFingers(hand, action.fingers, limited);
    const command = joints.slice();
    for (const [index, { start, delta }] of changes) command[hand.jointSlots[index]] = start + delta;
    return {
      command, side: action.side, start: path.start, end,
      slots: hand.jointSlots.slice(6), limited,
    };
  }
  apply(action: TeleopAction) {
    this.jog(action);
  }
  override next(tick: number, measured: Measurement) {
    while (this.program && this.program.steps[this.cursor]?.tick === tick) {
      const { action } = this.program.steps[this.cursor++];
      if (this.program.format === 'ymir-jog@1') this.apply(action);
      else this.scheduled.push({ status: this.status(this.submit(action))!, name: action.type, from: tick });
    }
    return super.next(tick, measured);
  }
}
