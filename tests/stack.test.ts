import { afterAll, beforeAll, expect, test } from 'bun:test';
import { localManifest, localPhysics } from '../src/host/local';
import { readTrace } from '../src/policy/remote-policy/recording';
import type { Workcell } from '../src/sim/contract';
import { openEpisode, replayEpisode } from '../src/task/open';
import { instantiate, resolveTask, type Task } from '../src/task/task';
import type { Physics } from '../src/physics/mujoco';
import { compareRecording, readRecording } from '../src/sim/recording';
import pushInput from '../examples/push.json';
import stackInput from '../examples/stack.json';
import threeInput from '../examples/stack-three.json';

let spec: Workcell, world: Physics;
beforeAll(async () => {
  spec = await localManifest();
  world = await localPhysics(spec);
});
afterAll(() => world?.close());

const at = (y: number, z: number) => [0.52, y, z];
// Blue, red and green in the example's order, with their positions replaced.
const place = (...positions: number[][]) =>
  threeInput.scene.objects.map((object, i) => ({ ...object, positionM: positions[i] ?? object.positionM }));
// A task with the objects of its scene replaced.
const withObjects = <T extends { scene: object }>(input: T, objects: object[]) => ({
  ...input,
  scene: { ...input.scene, objects },
});
const positions = (task: Task, seed: number) => instantiate(task, seed).scene.objects.map((o) => o.positionM);
// Green on the table, blue on green and red on blue, each released 1 mm above the block below.
const tower = withObjects({ ...threeInput, horizonTicks: 600 }, place(at(0, 0.576), at(0, 0.627), at(0, 0.525)));

test('a pre-built tower of three blocks settles and is scored as stacked at rest', () => {
  const task = resolveTask(tower, spec);
  const run = openEpisode(world, task, 42, { capture: true });
  run.advance(600);
  const r = run.result();
  expect(r).toMatchObject({ success: true, reason: 'stacked_at_rest', robotGeoms: [], firstRobotTick: null });
  expect(r.stableTicks).toBeGreaterThanOrEqual(60);
  const [blue, red, green] = r.finalObjectPoses!;
  expect(Math.abs(green[2] - 0.525)).toBeLessThan(0.002);
  expect(blue[2] - green[2]).toBeCloseTo(0.05, 3);
  expect(red[2] - blue[2]).toBeCloseTo(0.05, 3);
  expect(r.stackOffsetM!).toBeLessThan(0.001);
  expect(run.measured.objects).toMatchObject([
    { table: false, touching: [1, 2] },
    { table: false, touching: [0] },
    { table: true, touching: [0] },
  ]);

  // The recording carries every declared block and replays exactly.
  const recording = readRecording(JSON.parse(JSON.stringify(run.recording())), spec, readTrace);
  expect(recording.spec.scene.objects.map((o) => o.positionM)).toEqual([
    [0.52, 0, 0.576],
    [0.52, 0, 0.627],
    [0.52, 0, 0.525],
  ]);
  expect(recording.samples.every((s) => s.objectPoses.length === 3)).toBe(true);
  expect(recording.contacts.at(-1)?.objects.map((c) => c.touching)).toEqual([[1, 2], [0], [0]]);
  const replay = replayEpisode(world, recording);
  replay.advance(600);
  const comparison = compareRecording(recording, replay.recording());
  expect(comparison).toMatchObject({ matches: true, objectPositionErrorM: 0, quaternionComponentError: 0 });

  // A damaged or missing green-block record is detected.
  const damaged = structuredClone(recording);
  damaged.samples[1].objectPoses[2][2] += 0.01;
  expect(compareRecording(damaged, replay.recording()).matches).toBe(false);
  const truncate = <T>(list: T[]) => list.slice(0, 2);
  const shortSample = { ...recording.samples[0], objectPoses: truncate(recording.samples[0].objectPoses) };
  expect(() =>
    readRecording({ ...recording, samples: [shortSample, ...recording.samples.slice(1)] }, spec, readTrace)
  ).toThrow('/samples');
  const shortContact = { ...recording.contacts[0], objects: truncate(recording.contacts[0].objects) };
  expect(() =>
    readRecording({ ...recording, contacts: [shortContact, ...recording.contacts.slice(1)] }, spec, readTrace)
  ).toThrow('/contacts');
  const shortScene = { ...recording.spec.scene, objects: truncate(recording.spec.scene.objects) };
  // The goal names the green block, which the spec no longer places.
  expect(() => readRecording({ ...recording, spec: { ...recording.spec, scene: shortScene } }, spec, readTrace)).toThrow(
    '/goal/objects'
  );
  expect(() =>
    readRecording(
      {
        ...recording,
        result: { ...recording.result, finalObjectPoses: truncate(recording.result.finalObjectPoses!) },
      },
      spec,
      readTrace
    )
  ).toThrow('/result');
});

test('two stacked blocks with the third apart are not one tower', () => {
  const task = resolveTask(withObjects(tower, place(at(0, 0.576), at(0.16, 0.525), at(0, 0.525))), spec);
  const run = openEpisode(world, task, 42);
  run.advance(600);
  expect(run.result()).toMatchObject({ success: false, reason: 'not_stacked', stableTicks: 0 });
  // Blue rests on green, and red stands apart on the table.
  expect(run.measured.objects).toMatchObject([
    { table: false, touching: [2] },
    { table: true, touching: [] },
    { table: true, touching: [0] },
  ]);
});

test('a tower with a named bottom passes only on that object', () => {
  const names = tower.scene.objects.map((o) => o.name);
  const scored = (bottom: string) => {
    const task = resolveTask({ ...tower, success: { ...tower.success, bottom } }, spec);
    const run = openEpisode(world, task, 42, { capture: true });
    run.advance(600);
    return run.result();
  };
  // Green stands on the table, under blue and red.
  expect(scored(names[2])).toMatchObject({ success: true, reason: 'stacked_at_rest' });
  expect(scored(names[0])).toMatchObject({ success: false, reason: 'stacked_wrong_order' });
  expect(() =>
    resolveTask(
      { ...withObjects(tower, tower.scene.objects.slice(0, 2)), success: { ...tower.success, bottom: names[2] } },
      spec
    )
  ).toThrow('/success/bottom');
});

test('a tower that asks for upright objects fails on a block lying in it', () => {
  // The red block on top lies on its side, at the height it stands at.
  const lying = withObjects(tower, [tower.scene.objects[0], { ...tower.scene.objects[1], rollRad: Math.PI / 2 }, tower.scene.objects[2]]);
  const scored = (uprightRad?: number) => {
    const task = resolveTask({ ...lying, success: { ...lying.success, ...(uprightRad !== undefined && { uprightRad }) } }, spec);
    const run = openEpisode(world, task, 42, { capture: true });
    run.advance(600);
    return run.result();
  };
  expect(scored()).toMatchObject({ success: true, reason: 'stacked_at_rest' });
  expect(scored().tiltRad).toBeUndefined();
  const leaning = scored(0.2);
  expect(leaning).toMatchObject({ success: false, reason: 'stacked_not_upright' });
  expect(leaning.tiltRad).toBeCloseTo(Math.PI / 2, 2);
  expect(scored(1.6)).toMatchObject({ success: true, reason: 'stacked_at_rest' });
});

test('a tower that bounds its offsets fails on a block set near the edge of the one below', () => {
  // Red rests on blue 15 mm off its center.
  const shifted = withObjects(tower, place(at(0, 0.576), at(0.015, 0.627), at(0, 0.525)));
  const scored = (maxOffsetM?: number) => {
    const task = resolveTask({ ...shifted, success: { ...shifted.success, ...(maxOffsetM !== undefined && { maxOffsetM }) } }, spec);
    const run = openEpisode(world, task, 42, { capture: true });
    run.advance(600);
    return run.result();
  };
  expect(scored()).toMatchObject({ success: true, reason: 'stacked_at_rest' });
  expect(scored(0.02)).toMatchObject({ success: true, reason: 'stacked_at_rest' });
  const off = scored(0.01);
  expect(off).toMatchObject({ success: false, reason: 'stacked_off_center' });
  expect(off.stackOffsetM).toBeCloseTo(0.015, 3);
});

test('three blocks side by side are not stacked, whether apart or touching', () => {
  // Half a nanometer inside the placement tolerance gives the side faces a definite initial contact.
  const spacing = 0.05 - 0.5e-9;
  const row = withObjects(threeInput, place(at(0, 0.525), at(-spacing, 0.525), at(spacing, 0.525)));
  for (const input of [threeInput, row]) {
    const task = resolveTask({ ...input, horizonTicks: 600 }, spec);
    const run = openEpisode(world, task, 42, { capture: true });
    run.advance(600);
    const contacts = run.recording().contacts;
    expect(contacts.some((c) => c.objects[2].touching.includes(0))).toBe(input === row);
    expect(run.result()).toMatchObject({ success: false, reason: 'not_stacked', firstRobotTick: null });
    expect(run.measured.objects.every((b) => b.table)).toBe(true);
  }
});

test('the third block continues the seeded placement and tasks without it leave it out', () => {
  const jittered = withObjects(
    { ...threeInput, episodes: { seeds: [7, 8] } },
    threeInput.scene.objects.map((o) => ({ ...o, jitterXYM: 0.01 }))
  );
  const three = resolveTask(jittered, spec),
    two = resolveTask(withObjects(jittered, jittered.scene.objects.slice(0, 2)), spec);
  expect(positions(three, 7).slice(0, 2)).toEqual(positions(two, 7));
  expect(positions(three, 7)).toHaveLength(3);
  expect(positions(three, 8)[2]).not.toEqual(positions(three, 7)[2]);

  for (const input of [pushInput, { ...stackInput, horizonTicks: 600 }]) {
    const task = resolveTask(input, spec),
      episode = openEpisode(world, task, 42, { capture: true });
    expect(world.geomNames).not.toContain('green_block_0');
    episode.advance(task.horizonTicks);
    expect(episode.measured.objects.length).toBe(task.scene.objects.length);
    expect(episode.sample().objectPoses.length).toBe(task.scene.objects.length);
  }
});

test('a stack needs two objects and every object must start apart', () => {
  const [blue, red, green] = threeInput.scene.objects;
  expect(() => resolveTask(withObjects(threeInput, [green]), spec)).toThrow('/scene/objects');
  expect(() =>
    resolveTask(
      { ...withObjects(threeInput, [blue]), success: { type: 'stack@1', objects: ['blue_block', 'red_block'] } },
      spec
    )
  ).toThrow('/success/objects');
  expect(() =>
    resolveTask(withObjects(threeInput, [blue, red, { ...green, positionM: at(0.03, 0.525) }]), spec)
  ).toThrow('/scene/objects/2/positionM');
  expect(() =>
    resolveTask(withObjects(threeInput, [blue, red, { ...green, positionM: at(-0.13, 0.56) }]), spec)
  ).toThrow('/scene/objects/2/positionM');
  expect(() =>
    resolveTask(
      withObjects(threeInput, [blue, red, { ...green, positionM: at(0.07, 0.525), jitterXYM: 0.021 }]),
      spec
    )
  ).toThrow('/scene/objects/2/positionM');
  expect(() =>
    resolveTask(withObjects(threeInput, [blue, red, { ...green, positionM: at(0.07, 0.525) }]), spec)
  ).not.toThrow();
});
