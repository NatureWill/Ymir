import type { Physics } from '../physics/mujoco';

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
