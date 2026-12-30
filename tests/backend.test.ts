import { afterAll, beforeAll, expect, test } from 'bun:test';
import { groundOf, localManifest, localPhysics } from '../src/host/local';
import { openDynamics } from '../src/host/sidecar';
import { readTrace } from '../src/policy/remote-policy/recording';
import { policies, type Workcell } from '../src/sim/contract';
import { openEpisode, replayEpisode } from '../src/task/open';
import { resolveTask, seedsOf } from '../src/task/task';
import type { Dynamics } from '../src/physics/backend';
import type { Physics } from '../src/physics/mujoco';
import { compareRecording, readRecording, type Recording } from '../src/sim/recording';
import dropInput from '../examples/drop.json';
import pushInput from '../examples/push.json';
import stackInput from '../examples/stack.json';
// The example tasks register their teachers.
import '../examples';

let spec: Workcell, world: Physics, other: Physics;
beforeAll(async () => {
  spec = await localManifest();
  world = await localPhysics(spec);
  other = await localPhysics(spec);
});
afterAll(() => {
  world?.close();
  other?.close();
});
// A second engine of the same build, named as a host engine so its recordings read back.
const second = (): Dynamics =>
  new Proxy(other, {
    get: (target, key) => {
      if (key === 'backend') return { ...target.backend, id: 'mujoco-native' };
      const value = Reflect.get(target, key, target);
      return typeof value === 'function' ? value.bind(target) : value;
    },
  });
async function run(input: unknown, policy: 'teacher' | 'hold', horizonTicks: number, dynamics?: Dynamics) {
  const task = resolveTask(input, spec);
  const episode = openEpisode(world, task, seedsOf(task)[0], {
    ...(policy === 'teacher' && { policy: policies.teacher }),
    horizonTicks,
    capture: true,
    dynamics,
  });
  episode.advance(horizonTicks);
  return { episode, recording: episode.recording() };
}
// The policy-independent part of a recording: what the engine did under the commands the drivers admitted.
const motion = ({ issued, samples, contacts, result }: Recording) => ({ issued, samples, contacts, result });

// The teachers read fingertip Jacobians, limb kinematics and object shapes from the world. With another engine
// integrating, the world only follows the measured state, so the same decisions prove it stands at that state.
for (const [name, input, ticks] of [
  ['push', pushInput, 2400],
  ['stack', stackInput, 6000],
] as const)
  test(`the ${name} teacher decides the same when another engine integrates`, async () => {
    const local = await run(input, 'teacher', ticks),
      remote = await run(input, 'teacher', ticks, second());
    expect(motion(remote.recording)).toEqual(motion(local.recording));
    expect(local.recording.physics).toBeUndefined();
    expect(remote.recording.format).toBe('ymir-episode@1');
    expect(remote.recording.physics?.id).toBe('mujoco-native');
    expect(remote.episode.dynamics).not.toBe(world);
  }, 120_000);

test('a recording from another engine reads back and replays on that engine only', async () => {
  const { recording } = await run(pushInput, 'teacher', 1200, second());
  const saved = JSON.parse(JSON.stringify(recording));
  const source = await readRecording(saved, spec, readTrace);
  expect(source.physics).toEqual(recording.physics);
  expect(source.spec.horizonTicks).toBe(1200);
  // Replayed on its engine it matches. The default engine records another plan.
  const replayOn = (dynamics?: Dynamics) => {
    const episode = replayEpisode(world, source, { dynamics });
    episode.advance(1200);
    return episode.recording();
  };
  expect(compareRecording(source, replayOn(second()))).toMatchObject({ matches: true, sameOutcome: true });
  expect(() => compareRecording(source, replayOn())).toThrow('Replay plan differs');
  for (const broken of [
    { ...saved, physics: { ...saved.physics, id: 'mujoco-wasm' } },
    { ...saved, physics: { ...saved.physics, version: '' } },
    { ...saved, physics: { ...saved.physics, repeatable: 'no' } },
    { ...saved, format: 'ymir-episode@0' },
  ])
    expect(() => readRecording(broken, spec, readTrace)).toThrow();
}, 60_000);

// Native MuJoCo in its own process. It compiles the same parts as the host's world and takes the same commands.
// Idle joints can differ by rounding across builds. Robot contact can amplify that difference during a push.
test('the native engine drops the block as the default engine does, and pushes it to the same verdict', async () => {
  const native = await openDynamics('mujoco-native', spec);
  if (!native) throw new Error('Expected a native engine');
  try {
    expect(native.backend).toMatchObject({ id: 'mujoco-native', engine: 'mujoco', version: spec.engine, device: 'cpu' });
    const fallen = await run(dropInput, 'hold', 1800),
      dropped = await run(dropInput, 'hold', 1800, native);
    // Only measured joints get the replay tolerance. The free block follows the same trajectory.
    expect(compareRecording(fallen.recording, dropped.recording, true)).toMatchObject({
      matches: true,
      targetErrorRad: 0,
      objectPositionErrorM: 0,
      quaternionComponentError: 0,
    });
    expect(dropped.recording.result).toEqual(fallen.recording.result);
    // The commands the drivers admitted for the default engine, through the native one.
    const pushed = await run(pushInput, 'teacher', 3000);
    const replay = () => {
      const episode = replayEpisode(world, pushed.recording, { dynamics: native });
      episode.advance(3000);
      return episode.recording();
    };
    const first = replay();
    expect(first.result.success).toBe(pushed.recording.result.success);
    expect(first.result.reason).toBe(pushed.recording.result.reason);
    const apart = Math.max(
      ...first.samples.flatMap((sample, i) =>
        sample.objectPoses[0].slice(0, 3).map((v, k) => Math.abs(v - pushed.recording.samples[i].objectPoses[0][k]))
      )
    );
    expect(apart).toBeLessThan(0.02);
    // The native engine repeats itself exactly.
    expect(compareRecording(first, replay())).toMatchObject({ matches: true, objectPositionErrorM: 0, jointErrorRad: 0 });
  } finally {
    native.close();
  }
}, 120_000);

test('an engine that cannot start, or is asked for an unknown scene, says why', async () => {
  expect(openDynamics('bullet', spec)).rejects.toThrow('Choose mujoco-wasm or one of');
  expect(await openDynamics(undefined, spec)).toBeUndefined();
  expect(await openDynamics('mujoco-wasm', spec)).toBeUndefined();
  const native = (await openDynamics('mujoco-native', spec))!;
  try {
    expect(() => native.scene(groundOf(), ['no_such_object'])).toThrow('Unknown or repeated workcell object');
    expect(() => native.measure()).toThrow('Reset the physics engine first');
    // It still serves the next request.
    native.scene(groundOf(), ['blue_block']);
    native.reset([{ name: 'blue_block', positionM: [0.6, 0, 0.6] }]);
    expect(native.measure().objects[0].pose.slice(0, 3)).toEqual([0.6, 0, 0.6]);
    expect(() => native.step(5)).toThrow('Expected one command per actuator before the step');
  } finally {
    native.close();
  }
  expect(() => native.scene(groundOf(), [])).toThrow('The physics engine is closed');
}, 120_000);
