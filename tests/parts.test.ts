import { afterAll, beforeAll, expect, test } from 'bun:test';
import push from '../examples/push.json';
import { localManifest, localPhysics } from '../src/host/local';
import { openDynamics } from '../src/host/sidecar';
import type { Dynamics } from '../src/physics/backend';
import { readTrace } from '../src/policy/remote-policy/recording';
import type { Workcell } from '../src/sim/contract';
import type { Physics } from '../src/physics/mujoco';
import { compareRecording, readRecording } from '../src/sim/recording';
import { openEpisode, replayEpisode } from '../src/task/open';
import { goalOf, instantiate, resolveTask, seedsOf } from '../src/task/task';
import { readGeometry } from '../src/web/geometry';

// Objects with moving parts, from the library `fixtures` that `bun run test` builds from tests/fixtures/objects:
// `hinged_box`, a fixed box with a hinged door, `spring_button`, a free box with a sprung button, and `folding_arm`,
// a fixed base with two hinged parts, one hanging on the other.
let spec: Workcell, world: Physics;
beforeAll(async () => {
  spec = await localManifest('nominal', ['fixtures']);
  world = await localPhysics(spec);
});
afterAll(() => world?.close());

const task = (object: object, extra: object = {}) => ({
  schemaVersion: 1,
  id: 'parts',
  robot: 'rokae-wuji',
  scene: { extends: 'workstation', objects: [object] },
  episodes: { seeds: [42] },
  ...extra,
});
const door = (joints?: Record<string, number>, positionM = [0.68, 0, 0.59]) =>
  task({ name: 'hinged_box', positionM, ...(joints && { joints }) });
const button = (joints?: Record<string, number>, extra: object = {}) =>
  task({ name: 'spring_button', positionM: [0.55, 0.12, 0.55], ...(joints && { joints }) }, extra);
const run = (input: object, ticks: number, capture = false) => {
  const resolved = resolveTask(input, spec),
    episode = openEpisode(world, resolved, seedsOf(resolved)[0], { capture, horizonTicks: ticks });
  episode.advance(ticks);
  return episode;
};

test('the manifest lists an object’s joints, its fixed base and its bounds with the parts at zero', () => {
  const box = spec.objects.find((o) => o.name === 'hinged_box')!,
    press = spec.objects.find((o) => o.name === 'spring_button')!;
  expect(box).toMatchObject({ fixed: true, massKg: 2.3, joints: [{ name: 'door', kind: 'hinge', range: [0, 1.92] }] });
  expect(press).toMatchObject({ massKg: 0.31, joints: [{ name: 'button', kind: 'slide', range: [-0.008, 0] }] });
  expect(press.fixed).toBeUndefined();
  // Bounds hold the parts at joint zero: the button stands 12 mm above the base, the handle 25 mm before the door.
  expect(press.boundsM[1][2]).toBeCloseTo(0.032, 12);
  expect(box.boundsM[0][0]).toBeCloseTo(-0.151, 12);
});

test('resolution checks start positions against the joints, and adds none to a task without them', () => {
  expect(resolveTask(door({ door: 1 }), spec).scene.objects[0].joints).toEqual({ door: 1 });
  expect(() => resolveTask(door({ lid: 1 }), spec)).toThrow('/scene/objects/0/joints/lid: Unknown joint');
  expect(() => resolveTask(door({ door: 2 }), spec)).toThrow('/scene/objects/0/joints/door: The start position');
  expect('joints' in resolveTask(push, spec).scene.objects[0]).toBe(false);
});

test('a fixed base stays where the task places it while its door keeps its start angle', () => {
  const [box] = run(door({ door: 1.3 }, [0.68, 0, 0.62]), 300).measured.objects;
  // Raised 30 mm above the table, a fixed base does not fall, and it never touches the static table.
  expect(box.pose).toEqual([0.68, 0, 0.62, 1, 0, 0, 0]);
  expect(box.table).toBe(false);
  expect(box.joints![0]).toBeCloseTo(1.3, 9);
  expect(box.jointVelocities![0]).toBe(0);
  expect(box.robotParts).toEqual([]);
});

test('a free object with a part settles on the table, records its joints and replays exactly', async () => {
  const episode = run(button({ button: -0.004 }, { success: { type: 'settle@1' } }), 600, true);
  expect(episode.result()).toMatchObject({ success: true, reason: 'settled_after_fall' });
  const recording = await readRecording(JSON.parse(JSON.stringify(episode.recording())), spec, readTrace);
  expect(recording.samples[0].objectJoints).toEqual([[-0.004]]);
  // At rest the spring of 300 N/m holds the 10 g button 0.33 mm below its stop.
  expect(recording.samples.at(-1)!.objectJoints![0][0]).toBeCloseTo(-0.000327, 6);
  expect(recording.contacts.every((c) => c.objects[0].robotParts?.length === 0)).toBe(true);
  const replay = replayEpisode(world, recording);
  replay.advance(600);
  expect(compareRecording(recording, replay.recording())).toMatchObject({ matches: true, objectJointError: 0 });
  // A reader requires the joints of an object with parts, and a recording of rigid objects keeps its form.
  const { objectJoints: _, ...bare } = recording.samples[0];
  expect(() =>
    readRecording({ ...recording, samples: [bare, ...recording.samples.slice(1)] }, spec, readTrace)
  ).toThrow('/samples');
  const rigid = run(push, 24, true).recording();
  expect(rigid.samples.some((s) => 'objectJoints' in s)).toBe(false);
  expect(rigid.contacts.some((c) => c.objects.some((o) => 'robotParts' in o))).toBe(false);
});

test('the view draws each part on its own body in its own color', () => {
  world.scene(undefined, ['hinged_box']);
  const shapes = readGeometry(world, undefined, true).shapes.filter((s) => s.object === 0);
  // The compiled geom colors carry the catalog's: the gray base and the blue door.
  const hex = (color: number[]) => '#' + color.map((v) => Math.round(v * 255).toString(16).padStart(2, '0')).join('');
  expect(shapes.map((s) => [s.name, hex(s.color)])).toEqual([
    ...[0, 1, 2, 3, 4].map((k) => [`hinged_box_${k}`, '#8a9096']),
    ...[0, 1].map((k) => [`hinged_box_door_${k}`, '#3c5a78']),
  ]);
  const part = world.mj.mj_name2id(world.model, world.mj.mjtObj.mjOBJ_BODY.value, 'hinged_box_door');
  expect(shapes.slice(5).every((s) => world.model.geom_bodyid[s.id] === part)).toBe(true);
});

test('an episode states where its parts start and its own goal values', () => {
  const at = (joints: Record<string, number>) => ({ positionM: [0.68, 0, 0.59], joints }),
    posed = resolveTask(
      { ...door(), episodes: [{ seed: 1, poses: { hinged_box: at({ door: 0.2 }) } }, { seed: 2, poses: { hinged_box: at({ door: 1.4 }) } }] },
      spec
    );
  expect(instantiate(posed, 2).scene.objects[0].joints).toEqual({ door: 1.4 });
  for (const [seed, rad] of [[1, 0.2], [2, 1.4]] as const) {
    const episode = openEpisode(world, posed, seed, { horizonTicks: 120 });
    episode.advance(120);
    expect(episode.measured.objects[0].joints![0]).toBeCloseTo(rad, 2);
  }
  expect(() =>
    resolveTask({ ...door(), episodes: [{ seed: 1, poses: { hinged_box: at({ door: 3 }) } }] }, spec)
  ).toThrow('/episodes/0/poses/hinged_box/joints/door');
  // An episode keeps the task's rule and gives the values that differ, which are checked as the task's are.
  const [block] = resolveTask(push, spec).scene.objects,
    pose = { [block.name]: { positionM: block.positionM } },
    own = { ...push, episodes: [{ seed: 1, poses: pose }, { seed: 2, poses: pose, success: { minTravelM: 0.2 } }] },
    judged = resolveTask(own, spec);
  expect(goalOf(judged, 1)).toEqual(judged.success);
  expect(goalOf(judged, 2) as object).toEqual({ ...judged.success, minTravelM: 0.2 });
  const episode = openEpisode(world, judged, 2, { horizonTicks: 24, capture: true });
  episode.advance(24);
  expect(episode.recording().goal).toEqual(goalOf(judged, 2));
  const refused = (success: object, field: string) =>
    expect(() => resolveTask({ ...own, episodes: [{ seed: 1, poses: pose, success }] }, spec)).toThrow(field);
  refused({ type: 'settle@1' }, '/episodes/0/success/type');
  refused({ minTravelM: -1 }, '/episodes/0/success');
});

test(
  'mujoco-native keeps a part from touching what it hangs on, and names a nested part, as the default engine does',
  async () => {
    const engine = (await openDynamics('mujoco-native', spec))!;
    const arm = (positionM: number[], joints: Record<string, number>) => task({ name: 'folding_arm', positionM, joints });
    const start = (input: object, dynamics?: Dynamics) => {
      const resolved = resolveTask(input, spec);
      return openEpisode(world, resolved, seedsOf(resolved)[0], { dynamics, horizonTicks: 120 });
    };
    try {
      // Bent this far, each part's corners reach into the body its joint hangs on. The arm's friction holds it
      // there, and the button's spring returns it to its stop, unless the overlap pushes them.
      for (const input of [arm([0.68, 0, 0.55], { upper: 0.5, fore: 0.5 }), button({ button: -0.006 })]) {
        const [expected, actual] = [undefined, engine].map((dynamics) => {
          const episode = start(input, dynamics);
          expect(episode.measured.objects[0].touching).toEqual([]);
          episode.advance(120);
          return episode.measured.objects[0];
        });
        actual.joints!.forEach((value, k) => expect(Math.abs(value - expected.joints![k])).toBeLessThan(1e-9));
      }
      // Placed through the left hand at its home, both parts touch the hand and the base does not.
      const through = arm([0.4, 0.2, 0.6], { upper: 0.4, fore: 0.6 }),
        [expected, actual] = [undefined, engine].map((dynamics) => start(through, dynamics).measured.objects[0]);
      expect(expected.robotParts).toEqual(['fore', 'upper']);
      expect(actual.robotOn).toEqual(expected.robotOn);
    } finally {
      engine.close();
    }
  },
  120_000
);
