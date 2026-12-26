import { afterAll, beforeAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { groundOf, installation, localManifest, localPhysics, workcellDir } from '../src/host/local';
import { readTrace } from '../src/policy/natura-1/recording';
import {
  environmentOf,
  policies,
  readStationManifest,
  readWorkcell,
  recordedManifestPaths,
  ticksFromSeconds,
  type Command,
  type Workcell,
} from '../src/sim/contract';
import { openEpisode, replayEpisode } from '../src/task/open';
import {
  instantiate,
  resolveTask,
  seedsOf,
  setTarget,
  withTaskPrompt,
  type EpisodeEntry,
} from '../src/task/task';
import { Physics } from '../src/physics/mujoco';
import { Executors } from '../src/robot/executors';
import { WujiHand } from '../src/robot/wuji';
import { compareRecording, readRecording, type Recording } from '../src/sim/recording';
import wuji from './fixtures/wuji-stream.json';
import dropInput from '../examples/drop.json';
import pushInput from '../examples/push.json';
import pushActions from '../examples/push.actions.json';
import stackInput from '../examples/stack.json';
// The example tasks register their teachers.
import '../examples';

let spec: Workcell, world: Physics;
beforeAll(async () => {
  spec = await localManifest();
  world = await localPhysics(spec);
});
afterAll(() => world?.close());
const blue = (positionM: number[], jitterXYM?: number) => [
  { name: 'blue_block', positionM, ...(jitterXYM !== undefined && { jitterXYM }) },
];
// Joint commands played back without feedback.
const joint = (commands: Command[]) => ({ format: 'ymir-actions@1' as const, kind: 'joint' as const, commands });
const script = joint(pushActions.commands);
const startPositions = (task: Parameters<typeof instantiate>[0], seed: number) =>
  instantiate(task, seed).scene.objects.map((o) => o.positionM);

test('nominal station uses the bundled hardware, measured tabletop, and calibrated camera frustum', async () => {
  expect(spec.station).toEqual({ id: 'nominal', mountHeightM: 0.4, controller: 'rokae-wuji-joint-pchip@1' });
  world.reset([]);
  expect(environmentOf(world.spec).tableTopM).toBe(0.5);
  expect(
    world.geomNames.filter((n, i) => n.includes('_cover_collision_') && world.robotGeom(i))
  ).toHaveLength(42);
  expect(world.geomNames.filter((n) => n.includes('_cover_visual_'))).toHaveLength(42);
  expect(world.geomNames.some((n) => n.endsWith('_tip_pad'))).toBe(false);
  expect(world.geomNames.filter((n) => n.startsWith('torso_link_visual_'))).toHaveLength(61);
  expect(world.geomNames.filter((n, i) => n.startsWith('torso_link_collision_') && world.robotGeom(i))).toHaveLength(137);
  expect(world.geomNames.filter((n, i) => n.includes('_tip_sensor_frame_collision_') && world.robotGeom(i))).toHaveLength(10);
  expect(world.geomNames.filter((n) => /_step_part_\d+_visual_/.test(n))).toHaveLength(14);
  expect(spec.camera.positionM[2]).toBeCloseTo(1.239221, 5);
  // Native MuJoCo derives its clipping planes from the scene extent, including any parked objects.
  const table = world.geomNames.indexOf('table_top'),
    camera = world.spec.camera;
  const tableDepth = camera.positionM.reduce(
    (depth, pos, i) => depth + (pos - world.data.geom_xpos[3 * table + i]) * camera.cameraAxesWorld[i][2],
    0
  );
  expect(tableDepth).toBeGreaterThan(world.model.stat.extent * world.model.vis.map.znear);
  expect(tableDepth).toBeLessThan(world.model.stat.extent * world.model.vis.map.zfar);
  expect(spec.camera.positionM[2]).toBeCloseTo(world.data.cam_xpos[2], 10);
});

test('a task that names another workcell is refused with the one to set', () => {
  expect(spec.id).toBe('rokae-wuji@1');
  expect(() => resolveTask({ ...pushInput, robot: 'another-robot' }, spec)).toThrow(
    'set "robot" to "rokae-wuji"'
  );
});
test('a package records its friction impedance', async () => {
  expect(spec.solver.impratio).toBe(100);
  expect(world.model.opt.impratio).toBe(100);
  for (const impratio of [undefined, 0, -1, Number.NaN, '100'])
    expect(() => readWorkcell({ ...spec, solver: { ...spec.solver, impratio } }, installation)).toThrow('/workcell');
  // The compiled model must carry what the manifest records.
  const parts = await Bun.file(resolve(workcellDir, spec.partsFile)).bytes();
  await expect(
    Physics.compose(
      world.mj,
      { ...spec, solver: { ...spec.solver, impratio: 1 } },
      parts,
      { read: (path) => Bun.file(resolve(workcellDir, path)).bytes() },
      groundOf()
    )
  ).rejects.toThrow('Incompatible');
});

test('replay retains its recorded installation when a station is reconfigured', async () => {
  const recorded = { ...spec, station: { ...spec.station!, mountHeightM: 0.42 } };
  expect(recordedManifestPaths({ workcell: recorded }, installation)).toEqual({
    manifest: `manifests/${spec.packageSha256}/nominal.json`,
    libraries: [`libraries/${spec.libraries[0].packageSha256}.json`],
  });
  expect(() => readStationManifest({ nominal: recorded }, 'nominal', installation, {})).toThrow(
    'Installation configuration changed'
  );
  expect(() =>
    recordedManifestPaths({ workcell: { ...spec, station: { ...spec.station, id: '../nominal' } } }, installation)
  ).toThrow();
});

test('free fall, active table contact and stable support have distinct ticks', () => {
  const task = resolveTask(dropInput, spec),
    episode = openEpisode(world, task, 42, { capture: true });
  expect(episode.measured.objects[0].table).toBe(false);
  episode.advance(60);
  const ballistic = 0.745 - (9.81 * 60 * 61) / (2 * 600 * 600);
  expect(episode.measured.objects[0].pose[2]).toBeCloseTo(ballistic, 9);
  expect(episode.measured.objects[0].table).toBe(false);
  episode.advance(task.horizonTicks - 60);
  const r = episode.result();
  expect(r.success).toBe(true);
  expect(r.firstTableTick).toBe(127);
  expect(r.firstRobotTick).toBeNull();
  expect(r.stableTicks).toBeGreaterThan(60);
  expect(Math.abs(r.finalObjectPoses![0][2] - 0.525)).toBeLessThan(0.002);
});

test('only the driven hand pushes the initially supported free block', () => {
  const task = resolveTask(pushInput, spec);
  const control = openEpisode(world, task, 42);
  control.advance(task.horizonTicks);
  expect(control.result().success).toBe(false);
  expect(control.result().firstRobotTick).toBeNull();
  expect(control.result().travelM).toBeLessThan(0.00001);
  const e = openEpisode(world, task, 42, { capture: true, actions: script });
  e.advance(task.horizonTicks);
  const r = e.result();
  expect(r.success).toBe(true);
  expect(r.firstRobotTick).toBeGreaterThan(300);
  expect(r.pushM).toBeGreaterThan(0.05);
  expect(r.robotGeoms!.some((n) => n.startsWith('l_pinky'))).toBe(true);
  const rec = e.recording();
  // The scripted targets lie inside the arm's admission envelope and are issued unchanged.
  expect(rec.issued).toEqual(script.commands);
  expect(rec.samples.some((s) => Math.abs(s.joints[1] - s.targets[1]) > 0.01)).toBe(true);
  const restored = readRecording(JSON.parse(JSON.stringify(rec)), spec, readTrace);
  const replay = openEpisode(world, task, restored.spec.seed, { capture: true, actions: joint(restored.issued) });
  replay.advance(1);
  replay.advance(899);
  const repeated = replay.recording();
  expect(compareRecording(rec, repeated).matches).toBe(true);
  const damaged = structuredClone(rec);
  damaged.samples[1].objectPoses[0][0] += 0.01;
  expect(compareRecording(damaged, repeated).matches).toBe(false);
  expect(() => readRecording({ ...rec, samples: rec.samples.slice(1) }, spec, readTrace)).toThrow('/samples');
  expect(() => readRecording({ ...rec, workcell: { ...spec, engine: 'other' } }, spec, readTrace)).toThrow(
    '/recording'
  );
});

test('task validation, target editing and seeded placement agree before stepping', () => {
  const task = resolveTask(
    {
      ...pushInput,
      episodes: { seeds: [42, 43, 44, 45, 46, 47, 48, 49] },
      scene: { extends: 'workstation', objects: blue([0.55, 0.17, 0.525], 0.01) },
    },
    spec
  );
  expect(startPositions(task, 42)).toEqual(startPositions(task, 42));
  expect(startPositions(task, 43)).not.toEqual(startPositions(task, 42));
  // Neighbouring seeds spread the block over its jitter along both axes. A seed taken as the state of a congruential
  // generator moved the first offset by 0.04% of its range from one seed to the next.
  for (const axis of [0, 1]) {
    const offsets = seedsOf(task).map((seed) => startPositions(task, seed)[0][axis]);
    expect(Math.max(...offsets) - Math.min(...offsets)).toBeGreaterThan(0.01);
    offsets.forEach((offset) => expect(Math.abs(offset - [0.55, 0.17][axis])).toBeLessThanOrEqual(0.01));
  }
  // A block that moves with another keeps its place against it at every seed. A seeded turn of the other leaves
  // that one's offsets as they were and carries the block round it, turned as far.
  const pair = (second: object, first: object = {}, gapM = 0.07, episodes: object = { seeds: [1, 2, 3, 4] }) =>
    resolveTask(
      {
        ...pushInput,
        episodes,
        scene: {
          extends: 'workstation',
          objects: [
            { name: 'blue_block', positionM: [0.55, 0.17, 0.525], jitterXYM: 0.02, ...first },
            { name: 'red_block', positionM: [0.55 + gapM, 0.17, 0.525], ...second },
          ],
        },
      },
      spec
    );
  const together = pair({ jitterWith: 'blue_block' }),
    swung = pair({ jitterWith: 'blue_block' }, { jitterYawRad: 0.5 });
  for (const seed of seedsOf(together)) {
    const [blue, red] = startPositions(together, seed);
    expect(red[0] - blue[0]).toBeCloseTo(0.07, 12);
    expect(red[1]).toBe(blue[1]);
    const [leader, follower] = instantiate(swung, seed).scene.objects,
      by = leader.yawRad!;
    expect(leader.positionM).toEqual(blue);
    expect(follower.yawRad).toBe(by);
    expect(follower.positionM[0] - blue[0]).toBeCloseTo(0.07 * Math.cos(by), 12);
    expect(follower.positionM[1] - blue[1]).toBeCloseTo(0.07 * Math.sin(by), 12);
  }
  const turned = seedsOf(together).map(
    (seed) => instantiate(pair({ jitterWith: 'blue_block' }, { yawRad: 1, jitterYawRad: 0.5 }), seed).scene.objects[0].yawRad!
  );
  turned.forEach((yaw) => expect(Math.abs(yaw - 1)).toBeLessThanOrEqual(0.5));
  expect(new Set(turned).size).toBe(4);
  // With a least turn the seed turns a block to either side by an angle between the two.
  const least = pair({}, { jitterYawRad: 1.5, jitterYawMinRad: 0.5 }, 0.2, { seeds: Array.from({ length: 16 }, (_, k) => k) }),
    turns = seedsOf(least).map((seed) => instantiate(least, seed).scene.objects[0].yawRad!);
  turns.forEach((yaw) => expect(Math.abs(yaw) >= 0.5 && Math.abs(yaw) <= 1.5).toBe(true));
  expect(turns.some((yaw) => yaw < 0) && turns.some((yaw) => yaw > 0)).toBe(true);
  expect(() => pair({}, { jitterYawRad: 0.2, jitterYawMinRad: 0.5 }, 0.2)).toThrow('/scene/objects/0/jitterYawMinRad');
  // A centimeter apart, the jitter of one could put it in the other unless they move together, and blocks that
  // move together may be posed in each other.
  expect(() => pair({}, {}, 0.06)).toThrow('/scene/objects/1/positionM');
  pair({ jitterWith: 'blue_block' }, {}, 0.06);
  pair({ jitterWith: 'blue_block' }, {}, 0.03);
  // The other's turn sweeps the block over an arc that a third object has to stand clear of.
  const beside = (first: object) =>
    resolveTask(
      {
        ...pushInput,
        episodes: { seeds: [1] },
        scene: {
          extends: 'workstation',
          objects: [
            { name: 'blue_block', positionM: [0.5, 0, 0.525], ...first },
            { name: 'red_block', positionM: [0.58, 0, 0.525], jitterWith: 'blue_block' },
            { name: 'green_block', positionM: [0.5, 0.08, 0.525] },
          ],
        },
      },
      spec
    );
  beside({});
  expect(() => beside({ jitterYawRad: 1.6 })).toThrow('/scene/objects/2/positionM');
  // An episode's pose of a block that moves with another is its place before the seed moves the two.
  const posed = pair({ jitterWith: 'blue_block' }, { jitterYawRad: 0.5 }, 0.07, [
    { seed: 1, poses: { red_block: { positionM: [0.55, 0.26, 0.525] } } },
    { seed: 2, poses: { red_block: { positionM: [0.55, 0.26, 0.525] }, blue_block: { positionM: [0.55, 0.17, 0.525] } } },
  ]);
  {
    const [leader, follower] = instantiate(posed, 1).scene.objects,
      by = leader.yawRad!;
    expect(follower.yawRad).toBe(by);
    expect(follower.positionM[0] - leader.positionM[0]).toBeCloseTo(-0.09 * Math.sin(by), 12);
    expect(follower.positionM[1] - leader.positionM[1]).toBeCloseTo(0.09 * Math.cos(by), 12);
    expect(instantiate(posed, 2).scene.objects.map((o) => [o.positionM, o.yawRad])).toEqual([
      [[0.55, 0.17, 0.525], undefined],
      [[0.55, 0.26, 0.525], undefined],
    ]);
  }
  expect(() => pair({ jitterWith: 'green_block' })).toThrow('/scene/objects/1/jitterWith');
  expect(() => pair({ jitterWith: 'blue_block', jitterXYM: 0.01 })).toThrow('/scene/objects/1/jitterWith');
  expect(() => resolveTask({ ...pushInput, horizonTicks: 0 }, spec)).toThrow('/horizonTicks');
  const commands = structuredClone(script.commands);
  expect(() => setTarget(commands, { tick: 901, targets: { left_joint2: 1 } }, spec, task.horizonTicks)).toThrow(
    '/tick'
  );
  expect(() => setTarget(commands, { tick: 60, targets: { left_joint2: 12 } }, spec, task.horizonTicks)).toThrow(
    '/targets/left_joint2'
  );
  const merged = setTarget(commands, { tick: 60, targets: { left_joint2: 1 } }, spec, task.horizonTicks);
  expect(merged[0].targets).toEqual({ ...pushActions.commands[0].targets, left_joint2: 1 });
  expect(commands[0].targets).toEqual(pushActions.commands[0].targets);
});

test('a task with layouts starts each seed from its own layout', () => {
  const objects = [{ name: 'blue_block' }, { name: 'red_block' }],
    layouts = [
      {
        blue_block: { positionM: [0.55, 0.17, 0.525] },
        red_block: { positionM: [0.5, -0.1, 0.525], yawRad: 0.3 },
      },
      {
        blue_block: { positionM: [0.45, -0.2, 0.525], yawRad: -1 },
        red_block: { positionM: [0.6, 0.2, 0.555], rollRad: Math.PI / 2 },
      },
    ],
    scene = { ...stackInput.scene, objects },
    input = {
      ...stackInput,
      scene,
      episodes: [
        { seed: 7, poses: layouts[0] },
        { seed: 8, poses: layouts[1] },
      ],
    },
    first = [layouts[0].blue_block.positionM, layouts[0].red_block.positionM];
  const task = resolveTask(input, spec);
  expect(instantiate(task, 8).scene.objects).toEqual([
    { name: 'blue_block', positionM: [0.45, -0.2, 0.525], yawRad: -1 },
    { name: 'red_block', positionM: [0.6, 0.2, 0.555], rollRad: Math.PI / 2 },
  ]);
  expect(startPositions(task, 7)).toEqual(first as never);
  expect(() => instantiate(task, 9)).toThrow('/seed');
  // Each layout is checked as a start is, and a resolved task resolves again to itself.
  expect(resolveTask(structuredClone(task), spec)).toEqual(task);
  expect(() => resolveTask({ ...stackInput, scene }, spec)).toThrow('/scene/objects/0');
  expect(() =>
    resolveTask({ ...input, episodes: [input.episodes[0], { seed: 8, poses: { red_block: layouts[1].red_block } }] }, spec)
  ).toThrow('/scene/objects/0');
  expect(() =>
    resolveTask(
      {
        ...input,
        episodes: [
          input.episodes[0],
          { seed: 8, poses: { blue_block: layouts[1].blue_block, red_block: { positionM: [0.46, -0.2, 0.495] } } },
        ],
      },
      spec
    )
  ).toThrow('/episodes/1/poses/red_block/positionM');
  // The sampler of a layout keeps its objects apart, so bounds that overlap pass, as those of two balls on a
  // diagonal would.
  const near = { blue_block: layouts[1].blue_block, red_block: { positionM: [0.49, -0.16, 0.525], yawRad: -1 } };
  const nearTask = resolveTask({ ...input, episodes: [input.episodes[0], { seed: 8, poses: near }] }, spec);
  expect((nearTask.episodes as EpisodeEntry[])[1].poses).toEqual(near as never);
  // The world stands each object as its seed's layout turns it.
  const episode = openEpisode(world, task, 8);
  expect(world.measure().objects[0].pose.slice(3)).toEqual([Math.cos(-0.5), 0, 0, Math.sin(-0.5)]);
  expect(episode.result().seed).toBe(8);
});

test('prompt overrides preserve the source task and enforce the UTF-8 limit', () => {
  const task = resolveTask(pushInput, spec);
  const full = '推'.repeat(1365) + '!';
  expect(withTaskPrompt(task, full).prompt).toBe(full);
  expect(() => withTaskPrompt(task, full + '!')).toThrow('/prompt');
  expect(withTaskPrompt(task, undefined)).toBe(task);
  expect(withTaskPrompt(task, '  \n')).not.toHaveProperty('prompt');
  expect(task.prompt).toBe(pushInput.prompt);
});

test('run time limits stop and replay one unchanged task at the selected tick', () => {
  const { horizonTicks: authored, ...optional } = pushInput;
  expect(resolveTask(optional, spec).horizonTicks).toBe(18000);
  const task = resolveTask(pushInput, spec);
  expect(ticksFromSeconds(1 / 600, 600)).toBe(1);
  expect(ticksFromSeconds(60, 600)).toBe(36000);
  for (const invalid of [0, 0.001, 240.01, Infinity, NaN])
    expect(() => ticksFromSeconds(invalid, 600)).toThrow('/time-limit');
  for (const limit of [1, 191, authored, authored + 33]) {
    const run = openEpisode(world, task, 42, { capture: true, actions: script, horizonTicks: limit });
    run.advance(36000);
    const recording = readRecording(run.recording(), spec, readTrace);
    expect(recording.format).toBe('ymir-episode@1');
    expect(recording.spec).toEqual(instantiate(task, 42, limit));
    expect(recording.goal).toEqual(task.success);
    expect(recording.result.tick).toBe(limit);
    expect(recording.samples.at(-1)?.tick).toBe(limit);
    const restored = replayEpisode(world, recording);
    restored.advance(36000);
    expect(compareRecording(recording, restored.recording()).matches).toBe(true);
    if (limit !== authored) {
      expect(() =>
        readRecording({ ...recording, spec: { ...recording.spec, horizonTicks: undefined } }, spec, readTrace)
      ).toThrow('/horizonTicks');
      expect(() =>
        readRecording({ ...recording, spec: { ...recording.spec, horizonTicks: limit + 1 } }, spec, readTrace)
      ).toThrow('/samples');
    }
  }
});

test('the local teacher waits for support and pushes measured placements with either hand', () => {
  for (const y of [0.17, -0.17]) {
    const task = resolveTask(
      {
        ...pushInput,
        episodes: { seeds: [17, 710391] },
        scene: { extends: 'workstation', objects: blue([0.55, y, 0.745], 0.012) },
      },
      spec
    );
    const side = y > 0 ? 'left' : 'right';
    const firstTargets = [];
    for (const seed of seedsOf(task)) {
      const e = openEpisode(world, task, seed, { capture: true, policy: policies.teacher });
      e.advance(100);
      expect(e.controller.phase).toBe('wait');
      expect(e.sample().targets).toEqual(spec.joints.map((j) => j.home));
      e.advance(task.horizonTicks - e.tick);
      const rec = readRecording(e.recording(), spec, readTrace);
      expect(rec.policy).toEqual(policies.teacher);
      expect(rec.result.success).toBe(true);
      expect(rec.result.firstRobotTick!).toBeGreaterThan(rec.result.firstTableTick!);
      expect(rec.result.pushM).toBeGreaterThanOrEqual(0.05);
      expect(rec.result.robotGeoms!.some((g) => g.startsWith(y > 0 ? 'l_' : 'r_'))).toBe(true);
      expect(
        rec.issued.every((a) => Object.keys(a.targets).every((j) => j.startsWith(side + '_joint')))
      ).toBe(true);
      firstTargets.push(rec.issued.slice(0, 30));
      const replay = replayEpisode(world, rec);
      expect(replay.controller.phase).toBeUndefined();
      replay.advance(task.horizonTicks);
      expect(compareRecording(rec, replay.recording()).matches).toBe(true);
    }
    expect(firstTargets[0]).not.toEqual(firstTargets[1]);
  }
});

test('teacher drop holds home, failures are scored, and an empty replay never invokes the teacher', () => {
  const drop = resolveTask(dropInput, spec);
  const falling = openEpisode(world, drop, 42, { capture: true, policy: policies.teacher });
  falling.advance(drop.horizonTicks);
  const rec = falling.recording();
  expect(rec.issued).toEqual([]);
  expect(rec.result.success).toBe(true);
  // A teacher belongs to a task's id: the same task under another id has none.
  expect(() => openEpisode(world, { ...drop, id: 'another-drop' }, 42, { policy: policies.teacher })).toThrow(
    'This task has no teacher'
  );

  const push = resolveTask(pushInput, spec);
  const source = { spec: instantiate(push, 42), policy: policies.teacher, goal: push.success, issued: [] };
  const empty = replayEpisode(world, source as Partial<Recording> as Recording);
  empty.advance(push.horizonTicks);
  expect(empty.result().reason).toBe('no_supported_robot_contact');
  const distant = resolveTask(
    { ...pushInput, scene: { extends: 'workstation', objects: blue([0.94, 0.48, 0.525]) } },
    spec
  );
  const unreachable = openEpisode(world, distant, 42, { capture: true, policy: policies.teacher });
  unreachable.advance(distant.horizonTicks);
  expect(unreachable.result().success).toBe(false);
  expect(readRecording(unreachable.recording(), spec, readTrace).policy.id).toBe('teacher');
});

test('a recording states the policy that ran it', () => {
  const task = resolveTask(dropInput, spec);
  const run = openEpisode(world, task, 42, { capture: true });
  run.advance(task.horizonTicks);
  const current = run.recording();
  const { policy, ...old } = current;
  expect(readRecording(current, spec, readTrace).policy).toEqual(policies.hold);
  expect(() => readRecording({ ...current, policy: { ...policy, id: 'unknown' } }, spec, readTrace)).toThrow(
    '/policy'
  );
  expect(() => readRecording(old, spec, readTrace)).toThrow('/policy');
});

test('a second block is scored as a stack only when one rests on the other, released', () => {
  const apart = resolveTask(stackInput, spec);
  expect(startPositions(apart, 42)[1]).toEqual([0.52, -0.08, 0.525]);
  const idle = openEpisode(world, apart, 42, { capture: true, horizonTicks: 600 });
  idle.advance(600);
  expect(idle.result()).toMatchObject({ success: false, reason: 'not_stacked', firstRobotTick: null });
  expect(idle.measured.objects[1]).toMatchObject({ table: true, touching: [] });

  // Released 1 mm above the blue block, the red block lands on it and stays.
  const [first, second] = stackInput.scene.objects;
  const input = {
    ...stackInput,
    horizonTicks: 600,
    scene: { ...stackInput.scene, objects: [first, { ...second, positionM: [0.52, 0.1, 0.576] }] },
  };
  const task = resolveTask(input, spec);
  const run = openEpisode(world, task, 42, { capture: true });
  run.advance(600);
  const r = run.result();
  expect(r).toMatchObject({ success: true, reason: 'stacked_at_rest', robotGeoms: [] });
  expect(r.stableTicks).toBeGreaterThanOrEqual(60);
  expect(r.finalObjectPoses![1][2] - r.finalObjectPoses![0][2]).toBeCloseTo(0.05, 3);
  expect(r.stackOffsetM!).toBeLessThan(0.001);
  expect(run.measured.objects[1]).toMatchObject({ table: false, touching: [0] });
  const recording = readRecording(JSON.parse(JSON.stringify(run.recording())), spec, readTrace);
  expect(recording.contacts.some((c) => c.objects[1].touching.length)).toBe(true);
  const replay = replayEpisode(world, recording);
  replay.advance(600);
  expect(compareRecording(recording, replay.recording()).matches).toBe(true);
  const damaged = structuredClone(recording);
  damaged.samples[1].objectPoses[1][2] += 0.01;
  expect(compareRecording(damaged, replay.recording()).matches).toBe(false);
  const sample = { ...recording.samples[0], objectPoses: recording.samples[0].objectPoses.slice(0, 1) };
  expect(() =>
    readRecording({ ...recording, samples: [sample, ...recording.samples.slice(1)] }, spec, readTrace)
  ).toThrow('/samples');

  expect(() => resolveTask({ ...stackInput, scene: { ...stackInput.scene, objects: [first] } }, spec)).toThrow(
    '/scene/objects'
  );
  expect(() =>
    resolveTask(
      {
        ...stackInput,
        scene: { ...stackInput.scene, objects: [first, { ...second, positionM: [0.52, 0.06, 0.525] }] },
      },
      spec
    )
  ).toThrow('/scene/objects/1/positionM');
});

test('a one-block task composes only that block', () => {
  const task = resolveTask(pushInput, spec);
  const episode = openEpisode(world, task, 42, { capture: true, actions: script });
  expect(world.objects.map((o) => o.name)).toEqual(['blue_block']);
  expect(world.geomNames).not.toContain('red_block_0');
  episode.advance(task.horizonTicks);
  expect(episode.measured.objects).toHaveLength(1);
  expect(episode.sample().objectPoses).toHaveLength(1);
  expect(episode.result().finalObjectPoses).toHaveLength(1);
});
test('Wuji emits the pinned SDK position, velocity and acceleration on the 250 Hz clock', () => {
  const joints = wuji.bounds.map(([lower, upper], i) => ({ ...spec.joints[7 + i], lower, upper }));
  const hand = new WujiHand(spec.handTracker, joints, [0, 1], spec.physicsHz);
  const events = new Map(Object.entries(wuji.events).map(([t, v]) => [Number(t), v]));
  let desired = wuji.initial;
  hand.reset(desired);
  for (let tick = 0; tick <= 360; tick++) {
    desired = events.get(tick) ?? desired;
    const k = Math.floor((tick * 250) / 600);
    expect(hand.drive(tick, desired)).toBe(tick === Math.ceil((k * 600) / 250));
    hand.axes.forEach(({ q, v, a }, j) => {
      const [position, velocity, acceleration] = wuji.samples[k];
      expect(Math.abs(q - position[j])).toBeLessThan(1e-12);
      expect(Math.abs(v - velocity[j])).toBeLessThan(1e-10);
      expect(Math.abs(a - acceleration[j])).toBeLessThan(1e-7);
    });
  }
});

test('adjacent finger covers resist closure while the SDK continues holding the requested angle', () => {
  const executors = new Executors(world);
  world.reset([], executors.reset());
  const desired = spec.joints.map((j) => j.home);
  const pinky = spec.joints.findIndex((j) => j.name === 'l_pinky_mcp_abd');
  const ring = spec.joints.findIndex((j) => j.name === 'l_ring_finger_mcp_abd');
  desired[pinky] = -0.68;
  desired[ring] = -0.42;
  for (let tick = 0; tick < 600; tick++) {
    world.actuate(executors.drive(tick, desired));
    world.step(tick + 1);
  }
  expect(world.actuatorTargets()[pinky]).toBeCloseTo(desired[pinky], 9);
  expect(world.joints()[pinky] - desired[pinky]).toBeGreaterThan(0.1);
  const contacts = world.data.contact;
  let ringTouchesPinky = false;
  for (let i = 0; i < contacts.size(); i++) {
    const c = contacts.get(i)!;
    const names = [world.geomNames[c.geom1], world.geomNames[c.geom2]];
    ringTouchesPinky ||=
      c.efc_address >= 0 &&
      c.dist < 0 &&
      names.every((n) => n.endsWith('_self')) &&
      names.some((n) => n.startsWith('l_ring_finger_')) &&
      names.some((n) => n.startsWith('l_pinky_'));
    c.delete();
  }
  contacts.delete();
  expect(ringTouchesPinky).toBe(true);
  expect(world.measure().objects).toEqual([]);
});

test('hand targets pass through the stream tracker and replay from the admitted commands', () => {
  const joint = 'l_index_finger_mcp_flex',
    slot = spec.joints.findIndex((j) => j.name === joint),
    input = world.mj.mj_name2id(world.model, world.mj.mjtObj.mjOBJ_ACTUATOR.value, joint + '_velocity'),
    hz = spec.handTracker.execution.commandHz,
    limit = spec.handTracker.velocityRadS / hz;
  const task = resolveTask({ ...stackInput, horizonTicks: 600 }, spec),
    actions = {
      format: 'ymir-actions@1' as const,
      kind: 'joint' as const,
      commands: [{ tick: 60, targets: { [joint]: 0.6 } }],
    };
  const run = openEpisode(world, task, 42, { capture: true, actions });
  run.advance(60);
  let previous = run.sample().targets[slot];
  expect(previous).toBe(0);
  for (let tick = 61; tick <= 600; tick++) {
    run.advance(1);
    const target = run.sample().targets[slot];
    expect(Math.abs(target - previous)).toBeLessThanOrEqual(limit + 1e-12);
    const k = Math.floor(((tick - 1) * hz) / spec.physicsHz);
    if (tick - 1 === Math.ceil((k * spec.physicsHz) / hz))
      expect(world.data.ctrl[input]).toBeCloseTo((target - previous) * hz, 10);
    else expect(target).toBe(previous);
    // The pinned driver's step response overshoots by 0.27 microradians.
    expect(target).toBeLessThanOrEqual(0.6 + 1e-6);
    if (tick === 80) expect(target).toBeLessThan(0.45);
    previous = target;
  }
  expect(previous).toBeCloseTo(0.6, 9);
  expect(Math.abs(run.sample().joints[slot] - 0.6)).toBeLessThan(0.01);
  const recording = readRecording(JSON.parse(JSON.stringify(run.recording())), spec, readTrace);
  expect(recording.issued).toEqual([{ tick: 60, targets: { [joint]: 0.6 } }]);
  const replay = replayEpisode(world, recording);
  replay.advance(600);
  expect(compareRecording(recording, replay.recording()).matches).toBe(true);
});

test('a Natura-1 hold keeps the last targets and the next block continues at its end', () => {
  const task = resolveTask(pushInput, spec),
    episode = openEpisode(world, task, 42, { capture: true, policy: policies.natura1, horizonTicks: 200 });
  const target = { tick: 129, targets: { left_joint1: spec.joints[0].home + 0.01 } };
  episode.append([], 129);
  expect(() => episode.advance(130)).toThrow('confirmed action block');
  episode.advance(129);
  expect(episode.sample().targets).toEqual(spec.joints.map((j) => j.home));
  expect(() => episode.append([{ ...target, tick: 128 }], 149)).toThrow('continue');
  episode.append([{ ...target, tick: 131 }], 149);
  episode.advance(2);
  expect(episode.sample().targets).toEqual(spec.joints.map((j) => j.home));
  episode.advance(18);
  expect(episode.sample().targets[0]).toBeGreaterThan(spec.joints[0].home);
});

test('stop on first success respects settle ticks across advances and records the exact final sample', () => {
  const task = resolveTask({ ...dropInput, success: { ...dropInput.success, anytime: true } }, spec);
  const run = openEpisode(world, task, 42, { capture: true, endAfterSuccess: { settleTicks: 7 } });
  while (!run.done && !run.result().success) run.advance(1);
  const first = run.tick;
  expect(run.result().successTick).toBe(first);
  expect(run.done).toBe(false);
  run.advance(task.horizonTicks);
  expect(run.done).toBe(true);
  expect(run.tick).toBe(first + 7);
  expect(run.tick).toBeLessThan(task.horizonTicks);
  run.advance(10);
  const source = readRecording(JSON.parse(JSON.stringify(run.recording())), spec, readTrace);
  expect(source.samples.at(-1)?.tick).toBe(first + 7);
  expect(source.spec.horizonTicks).toBe(first + 7);
  const replay = replayEpisode(world, source);
  replay.advance(task.horizonTicks);
  expect(replay.tick).toBe(first + 7);
  expect(compareRecording(source, replay.recording()).matches).toBe(true);
});

test('only time-limited judged runs stop, and waiting for an active teacher is optional', () => {
  const task = resolveTask(pushInput, spec);
  for (const waitForIdle of [false, true]) {
    const run = openEpisode(world, task, 42, { policy: policies.teacher, endAfterSuccess: { settleTicks: 0, waitForIdle } });
    run.advance(task.horizonTicks);
    expect(run.result().success).toBe(true);
    expect(run.controller.phase).toBe('retract');
    expect(run.tick === task.horizonTicks).toBe(waitForIdle);
  }
  const drop = resolveTask(dropInput, spec);
  const unlimited = openEpisode(world, drop, 42, { unlimited: true, endAfterSuccess: { settleTicks: 0 } });
  unlimited.advance(700);
  expect(unlimited.result().success).toBe(true);
  expect(unlimited.tick).toBe(700);
  expect(unlimited.done).toBe(false);
  const unjudged = openEpisode(world, { ...drop, success: undefined }, 42, { endAfterSuccess: { settleTicks: 0 } });
  unjudged.advance(700);
  expect(unjudged.tick).toBe(drop.horizonTicks);
  expect(unjudged.result().success).toBeUndefined();
});
