import { closeSync, constants, mkdtempSync, openSync, readSync, rmSync, writeFileSync, writeSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import {
  hostBackends,
  sceneRefs,
  startPose,
  type Backend,
  type Dynamics,
  type HostBackend,
  type SceneObjectRef,
  type Start,
} from '../physics/backend';
import { InputError, type Workcell } from '../sim/contract';
import type { Measurement } from '../sim/measurement';
import { groundDocument, type SceneGround } from '../sim/scene';
import { root, workcellDir } from './local';

// What the engine reports after a reset or a step. The host derives the speeds.
interface State {
  joints: number[];
  targets: number[];
  objects: {
    pose: number[];
    // Linear then angular velocity. A marker or fixed object has none.
    velocity: number[] | null;
    table: boolean;
    robot: string[];
    touching: number[];
    joints?: number[];
    jointVelocities?: number[];
    robotParts?: string[];
    robotOn?: Record<string, string[]>;
    rupture?: number[];
  }[];
}
const startTimeoutMs = 180_000,
  replyTimeoutMs = 300_000;
const pause = new Int32Array(new SharedArrayBuffer(4));
// An engine in its own process, behind a pair of named pipes. The episode steps it once per tick and waits for
// each reply, so the exchange blocks like a call into the host's own engine.
export class Sidecar implements Dynamics {
  private readonly header = new Uint8Array(4);
  private controls?: Float64Array;
  private state?: State;
  private measured?: Measurement;
  private closed = false;
  private constructor(
    readonly backend: Backend,
    // The workcell's home positions, which a reset starts from.
    private readonly homes: number[],
    private readonly process: Bun.Subprocess,
    private readonly directory: string,
    private readonly requests: number,
    private readonly replies: number
  ) {}
  // Starts `command`, which serves the workcell's package on the pipes it is given, and waits for it to name
  // its engine.
  static async start(command: string[], spec: Workcell): Promise<Sidecar> {
    const directory = mkdtempSync(join(tmpdir(), 'ymir-sidecar-'));
    const requests = join(directory, 'requests'),
      replies = join(directory, 'replies'),
      manifest = join(directory, 'workcell.json');
    let process: Bun.Subprocess | undefined,
      fds: number[] = [];
    try {
      if (Bun.spawnSync(['mkfifo', requests, replies]).exitCode !== 0) throw new Error('Unable to create the engine pipes');
      writeFileSync(manifest, JSON.stringify(spec));
      // The host keeps its own results on stdout. The engine's output is a diagnostic.
      process = Bun.spawn(
        [
          ...[...command, '--spec', manifest, '--parts', resolve(workcellDir, spec.partsFile)],
          ...spec.libraries.flatMap((library) => [
            '--library',
            resolve(workcellDir, library.partsFile ?? `${library.packageSha256}/objects`),
          ]),
          ...['--requests', requests, '--replies', replies, '--scenes', join(directory, 'scenes')],
        ],
        { stdin: 'ignore', stdout: 2, stderr: 'inherit' }
      );
      // Neither open waits for the engine: the host holds both ends of the request pipe, and reads the replies
      // without blocking, so an engine that exits shows as the end of its replies.
      fds = [openSync(requests, constants.O_RDWR), openSync(replies, constants.O_RDONLY | constants.O_NONBLOCK)];
      const header = new Uint8Array(4);
      let exited: number | undefined;
      void process.exited.then((code) => (exited = code));
      // The engine writes its name first. Until then the host stays responsive, so it sees the process end.
      const started = performance.now();
      for (let offset = 0; offset < 4; ) {
        if (exited !== undefined) throw new Error(`The physics engine exited with code ${exited} before it started`);
        if (performance.now() - started > startTimeoutMs) throw new Error('The physics engine did not start in time');
        const count = tryRead(fds[1], header, offset);
        if (count > 0) offset += count;
        else await Bun.sleep(5);
      }
      const hello = JSON.parse(text(readFully(fds[1], view(header).getUint32(0, true)))) as {
        backend?: Backend;
        error?: string;
      };
      if (hello.error || !hello.backend) throw new Error(hello.error ?? 'The physics engine did not name itself');
      return new Sidecar(hello.backend, spec.joints.map((j) => j.home), process, directory, fds[0], fds[1]);
    } catch (error) {
      process?.kill();
      for (const fd of fds) closeSync(fd);
      rmSync(directory, { recursive: true, force: true });
      throw error;
    }
  }
  private call<T>(request: object): T {
    if (this.closed) throw new Error('The physics engine is closed');
    const body = new TextEncoder().encode(JSON.stringify(request));
    view(this.header).setUint32(0, body.length, true);
    writeSync(this.requests, this.header);
    writeSync(this.requests, body);
    const size = view(readFully(this.replies, 4)).getUint32(0, true);
    const reply = JSON.parse(text(readFully(this.replies, size)));
    if (reply.error) throw new Error(`Physics engine: ${reply.error}`);
    return reply;
  }
  private take(state: State) {
    this.state = state;
    this.measured = {
      objects: state.objects.map(({ pose, velocity: v, table, robot, touching, joints, jointVelocities, robotParts, robotOn, rupture }) => ({
        pose,
        linearSpeed: v ? Math.hypot(v[0], v[1], v[2]) : 0,
        angularSpeed: v ? Math.hypot(v[3], v[4], v[5]) : 0,
        table,
        robot,
        touching,
        ...(joints && { joints, jointVelocities, robotParts, robotOn }),
        ...(rupture && { rupture }),
      })),
    };
  }
  private current() {
    if (!this.state || !this.measured) throw new Error('Reset the physics engine first');
    return { state: this.state, measured: this.measured };
  }
  scene(ground: SceneGround, objects: readonly (string | SceneObjectRef)[]) {
    // The engine compiles the ground as the host's world does, from the same text, and each object as an instance of
    // its asset, under its own name and in its own color.
    this.call({ op: 'scene', ground: groundDocument(ground), objects: sceneRefs(objects) });
    this.state = this.measured = this.controls = undefined;
  }
  reset(placements: Start[], controls?: Float64Array) {
    this.take(
      this.call<State>({
        op: 'reset',
        objects: placements.map((p) => ({ name: p.name, pose: startPose(p), joints: p.joints })),
        joints: this.homes,
        controls: controls && Array.from(controls),
      })
    );
    this.controls = controls?.slice();
  }
  actuate(controls: Float64Array) {
    this.controls = controls.slice();
  }
  step(tick: number) {
    if (!this.controls) throw new Error('Expected one command per actuator before the step');
    this.take(this.call<State>({ op: 'step', controls: Array.from(this.controls), tick }));
  }
  measure() {
    return this.current().measured;
  }
  joints() {
    return this.current().state.joints;
  }
  actuatorTargets() {
    return this.current().state.targets;
  }
  checkWarnings() {
    this.call<{ warnings: number[] }>({ op: 'warnings' }).warnings.forEach((count, i) => {
      if (count) throw new Error(`Physics engine warning ${i} (${count})`);
    });
  }
  close() {
    if (this.closed) return;
    try {
      const body = new TextEncoder().encode(JSON.stringify({ op: 'close' }));
      view(this.header).setUint32(0, body.length, true);
      writeSync(this.requests, this.header);
      writeSync(this.requests, body);
    } catch {
      // The engine did not take the request.
      this.process.kill();
    }
    // The engine exits on the request, or when the pipe closes. Its scene files go with the host's directory.
    this.closed = true;
    closeSync(this.requests);
    closeSync(this.replies);
    rmSync(this.directory, { recursive: true, force: true });
  }
}
const view = (bytes: Uint8Array) => new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
const text = (bytes: Uint8Array) => new TextDecoder().decode(bytes);
// Bytes of a non-blocking read: none when the engine has written nothing yet, and -1 at the end of its replies.
export function tryRead(fd: number, into: Uint8Array, offset: number) {
  try {
    return readSync(fd, into, offset, into.length - offset, null) || -1;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'EAGAIN') return 0;
    throw error;
  }
}
// Waits for `size` bytes of a reply from an engine that has opened the pipe. An engine at work answers within
// microseconds, so the wait first spins and then yields the processor between looks.
function readFully(fd: number, size: number) {
  const bytes = new Uint8Array(size);
  let offset = 0,
    idle = 0,
    waiting = 0;
  while (offset < size) {
    const count = tryRead(fd, bytes, offset);
    if (count > 0) {
      offset += count;
      idle = 0;
      continue;
    }
    if (count < 0) throw new Error('The physics engine exited');
    if (++idle <= 2000) continue;
    waiting ||= performance.now();
    if (performance.now() - waiting > replyTimeoutMs) throw new Error('The physics engine did not answer in time');
    Atomics.wait(pause, 0, 0, 0.2);
  }
  return bytes;
}
// The engine a run names, started on the workcell's package. The default engine is the host's own world.
export async function openDynamics(name: string | undefined, spec: Workcell): Promise<Dynamics | undefined> {
  if (name === undefined || name === 'mujoco-wasm') return undefined;
  if (!(hostBackends as readonly string[]).includes(name))
    throw new InputError('/physics', `Choose mujoco-wasm or one of ${hostBackends.join(', ')}`);
  const script = resolve(root, 'scripts/physics_sidecar.py');
  const engines: Record<HostBackend, string[]> = {
    'mujoco-native': ['uv', 'run', '--locked', '--project', root, 'python', script],
  };
  const sidecar = await Sidecar.start(engines[name as HostBackend], spec);
  if (sidecar.backend.id !== name) {
    sidecar.close();
    throw new Error(`Expected the ${name} engine, started ${sidecar.backend.id}`);
  }
  return sidecar;
}
