import { ArmExecutor } from './arm';
import type { Engine, Executor } from './executor';
import { wujiHands } from './wuji';

export type { Engine, Executor };

// The robot side between the policy's joint targets and the actuators, configured from the workcell
// manifest. Each tick turns the desired targets into one command per actuator, in actuator order.
export class Executors {
  private readonly controls: Float64Array;
  private readonly parts: Executor[];
  constructor(private readonly world: Engine) {
    const { spec } = world;
    const hands = wujiHands(world);
    const inputs = hands.reduce((count, hand) => count + hand.velocityInputs.length, 0);
    if (world.actuatorCount !== spec.joints.length + inputs)
      throw new Error('Expected one actuator per joint and per hand velocity input');
    this.parts = [...hands, new ArmExecutor(world)];
    this.controls = new Float64Array(world.actuatorCount);
  }
  // Starts every driver at rest at the initial joint positions and returns their commands.
  reset(initial = this.world.spec.joints.map((j) => j.home)) {
    this.controls.fill(0);
    initial.forEach((value, i) => (this.controls[i] = value));
    for (const part of this.parts) part.reset(initial, this.controls);
    return this.controls;
  }
  // Returns the commands for the step from `tick`.
  drive(tick: number, desired: number[], changed?: Record<string, number>) {
    for (const part of this.parts) part.drive(tick, desired, this.controls, changed);
    return this.controls;
  }
}
