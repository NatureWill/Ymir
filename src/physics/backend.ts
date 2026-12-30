import type { Placement } from '../sim/contract';
import type { Measurement } from '../sim/measurement';
import type { SceneGround } from '../sim/scene';

// The engine build that integrates an episode's state. A run reports it, and a recording names it when it is not
// the default, so a replay runs on the same engine.
export interface Backend {
  id: string;
  engine: string;
  version: string;
  device: string;
  // The machine a native build ran on. A browser build runs the same everywhere.
  platform?: string;
  // False for an engine whose repeated runs of the same commands part in the last bits, as parallel sums on a GPU
  // do. Its recordings replay to a measured difference and the same verdict, not to the replay tolerance.
  repeatable?: boolean;
}
// The engine every host carries. Its recordings keep their form.
export const defaultBackend = 'mujoco-wasm';
// An engine a host can start beside the episode, in a process of its own that serves the workcell's package on a
// pair of pipes.
export interface PhysicsBackendSpec {
  // The name a run selects the engine with, which the engine also reports as its backend's id.
  id: string;
  // The command that starts the engine, given the simulator's root directory. The host appends the package, the
  // libraries and the pipes.
  command: (coreRoot: string) => string[];
  // False for an engine whose repeated runs of the same commands part in the last bits.
  repeatable?: boolean;
  // What the engine integrates on. A batch gives each episode of a `gpu` engine a device of its own.
  deviceKind?: 'cpu' | 'gpu';
}
const backends = new Map<string, PhysicsBackendSpec>();
// Adds an engine a host can start, or replaces the one registered under its id.
export function registerPhysicsBackend(spec: PhysicsBackendSpec): void {
  if (!/^[a-z][a-z0-9-]{0,31}$/.test(spec.id) || spec.id === defaultBackend)
    throw new Error(`Invalid physics backend id ${spec.id}`);
  backends.set(spec.id, spec);
}
export function physicsBackend(id: string): PhysicsBackendSpec | undefined {
  return backends.get(id);
}
// Engines a host can start beside the episode, by the name a run selects them with, in the order registered.
export function hostBackends(): string[] {
  return [...backends.keys()];
}
// Every engine a run can name: the default one, then those a host can start.
export function physicsBackends(): string[] {
  return [defaultBackend, ...backends.keys()];
}
// MuJoCo's native build, which every host carries: the same engine as the default one, outside the browser runtime.
registerPhysicsBackend({
  id: 'mujoco-native',
  command: (coreRoot) => ['uv', 'run', '--locked', '--project', coreRoot, 'python', coreRoot.replace(/\/?$/, '/') + 'scripts/physics_sidecar.py'],
  deviceKind: 'cpu',
});

export type Start = Pick<Placement, 'name' | 'positionM' | 'yawRad' | 'pitchRad' | 'rollRad' | 'joints'>;
// An object a scene holds: its name in the scene, the catalog object it is an instance of where that is not its
// name, and the color it draws its untextured primitive shapes in where that is not the catalog's.
export interface SceneObjectRef {
  name: string;
  asset?: string;
  color?: string;
}
// The objects of a scene as an engine composes them, from their names or from the objects themselves: each with its
// asset stated, and nothing but its name, asset and color.
export function sceneRefs(objects: readonly (string | SceneObjectRef)[]): (SceneObjectRef & { asset: string })[] {
  return objects.map((object) => {
    const { name, asset = name, color } = typeof object === 'string' ? { name: object } : object;
    return { name, asset, ...(color !== undefined && { color }) };
  });
}
// Position, then w, x, y, z orientation of an object's frame at its start: the yaw quaternion, times the roll
// quaternion about x when the task tips the object over, with the pitch quaternion about y between the two when the
// task leans it. Every backend places an object at these numbers.
export function startPose({
  positionM,
  yawRad = 0,
  pitchRad,
  rollRad,
}: Pick<Start, 'positionM' | 'yawRad' | 'pitchRad' | 'rollRad'>) {
  const w = Math.cos(yawRad / 2),
    z = Math.sin(yawRad / 2);
  if (rollRad === undefined && pitchRad === undefined) return [...positionM, w, 0, 0, z];
  const c = Math.cos((rollRad ?? 0) / 2),
    s = Math.sin((rollRad ?? 0) / 2);
  if (pitchRad === undefined) return [...positionM, w * c, w * s, z * s, z * c];
  // The pitch times the roll, then the yaw times that.
  const p = Math.cos(pitchRad / 2),
    q = Math.sin(pitchRad / 2),
    [a, b, d, e] = [p * c, p * s, q * c, -q * s];
  return [...positionM, w * a - z * e, w * b - z * d, w * d + z * b, w * e + z * a];
}
// What an episode asks of the engine that integrates its state: the scene, the start, one command per actuator
// for each tick, and what the scorer and the recording read back. The robot's executors and a teacher read the
// model through the local MuJoCo world instead, which follows this engine's state when another engine integrates.
export interface Dynamics {
  readonly backend: Backend;
  // Holds the scene's fixed part and the given objects, in this order, for the next reset: catalog objects by name,
  // or instances of them, each under a name of its own.
  scene(ground: SceneGround, objects: readonly (string | SceneObjectRef)[]): void;
  // Places the declared objects and starts the joints at home. `controls` holds one initial command per actuator.
  reset(placements: Start[], controls?: Float64Array): void;
  // Applies one command per actuator, in actuator order, to the next step.
  actuate(controls: Float64Array): void;
  // Advances to `tick` and fails if the engine's clock is anywhere else.
  step(tick: number): void;
  measure(): Measurement;
  // Measured positions of the workcell's joints, in manifest order.
  joints(): number[];
  // The joint commands in effect, in manifest order.
  actuatorTargets(): number[];
  checkWarnings(): void;
  close(): void;
}
