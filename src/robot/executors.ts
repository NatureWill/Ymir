import type { Physics } from '../physics/mujoco';
import { ArmExecutor } from './arm';
import { wujiHands } from './wuji';

// What the executors ask of the engine adapter: its manifest, actuators, joint structure, and forward
// kinematics at commanded positions. None of it exposes the simulated state.
export type Engine = Pick<
  Physics,
  'spec' | 'actuatorCount' | 'actuator' | 'forceLimit' | 'serialHinges' | 'jointAxes'
>;
// One driver of the robot. It writes the commands of the actuators it owns.
export interface Executor {
  reset(initial: number[], controls: Float64Array): void;
  // `changed` receives each target the driver admits anew, by joint name.
  drive(tick: number, desired: number[], controls: Float64Array, changed?: Record<string, number>): void;
}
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
