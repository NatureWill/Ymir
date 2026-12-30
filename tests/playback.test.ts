import { afterAll, beforeAll, expect, test } from 'bun:test';
import { localManifest, localPhysics } from '../src/host/local';
import { readTrace } from '../src/policy/remote-policy/recording';
import { policies, sampleStride, type Workcell } from '../src/sim/contract';
import { openEpisode } from '../src/task/open';
import { resolveTask, seedsOf } from '../src/task/task';
import { Playback } from '../src/sim/playback';
import type { Dynamics } from '../src/physics/backend';
import type { Physics } from '../src/physics/mujoco';
import { readRecording } from '../src/sim/recording';
import { poses } from '../src/web/geometry';
import pushInput from '../examples/push.json';
// The example tasks register their teachers.
import '../examples';

let spec: Workcell, world: Physics, other: Physics;
beforeAll(async () => {
  // The library `fixtures`, which `bun run test` builds, holds a box with a hinged door.
  spec = await localManifest('nominal', ['fixtures']);
  world = await localPhysics(spec);
  other = await localPhysics(spec);
});
afterAll(() => {
  world?.close();
  other?.close();
});
// A second engine of the same build, named as a host engine so its recordings read back.
const hingedBox = {
  schemaVersion: 1,
  id: 'hinged-box',
  robot: 'rokae-wuji',
  scene: { extends: 'workstation', objects: [{ name: 'hinged_box', positionM: [0.68, 0, 0.59], joints: { door: 0.4 } }] },
  episodes: { seeds: [42] },
};
const second = (): Dynamics =>
  new Proxy(other, {
    get: (target, key) => {
      if (key === 'backend') return { ...target.backend, id: 'mujoco-native' };
      const value = Reflect.get(target, key, target);
      return typeof value === 'function' ? value.bind(target) : value;
    },
  });
// Every shape of the world, as the view draws it.
const drawn = () => poses(world, Array.from({ length: world.model.ngeom }, (_, i) => i));

for (const [name, input, policy, ticks] of [
  ['push', pushInput, 'teacher', 1206],
  // A door with a moving part records its joints.
  ['hinged-box', hingedBox, 'hold', 600],
] as const)
  test(`playback of a ${name} recording from another engine draws its samples and ends with its result`, async () => {
    const task = resolveTask(input, spec);
    const episode = openEpisode(world, task, seedsOf(task)[0], {
      ...(policy === 'teacher' && { policy: policies.teacher }),
      horizonTicks: ticks,
      capture: true,
      dynamics: second(),
    });
    // The world follows the other engine, so what it draws at each sample tick is what a playback must draw.
    const expected = new Map([[0, drawn()]]);
    episode.onSample = () => expected.set(episode.tick, drawn());
    episode.advance(ticks);
    const source = await readRecording(JSON.parse(JSON.stringify(episode.recording())), spec, readTrace);
    expect(source.physics?.id).toBe('mujoco-native');
    if (name === 'hinged-box') expect(source.samples[0].objectJoints).toBeDefined();

    const playback = new Playback(world, source);
    const check = () => {
      const index = playback.done ? source.samples.length - 1 : Math.floor(playback.tick / sampleStride),
        recorded = source.samples[index];
      expect(playback.sample()).toEqual({ ...recorded, tick: playback.tick });
      expect(world.joints()).toEqual(recorded.joints);
      expect(playback.measured.objects.map((o) => o.pose)).toEqual(recorded.objectPoses);
      if (recorded.tick === playback.tick) expect(drawn()).toEqual(expected.get(recorded.tick)!);
    };
    check();
    expect(playback.result().success).toBe(false);
    // Uneven steps land between samples, on them, and on the final tick, which is not a multiple of the stride.
    for (const step of [5, 7, 12, 1, 23, 600, 10_000]) {
      playback.advance(step);
      check();
      if (!playback.done) {
        expect(playback.result().tick).toBe(playback.tick);
        expect(playback.result().success).toBe(false);
      }
    }
    expect(playback.tick).toBe(ticks);
    expect(playback.done).toBe(true);
    expect(playback.result()).toEqual(source.result);
    expect(playback.recording()).toBe(source);
  });
