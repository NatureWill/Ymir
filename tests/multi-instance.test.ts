import { afterAll, beforeAll, describe, expect, test } from 'bun:test';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { groundOf, localManifest, localPhysics, root } from '../src/host/local';
import { openDynamics } from '../src/host/sidecar';
import { readTrace } from '../src/policy/remote-policy/recording';
import { sceneRefs, type Dynamics } from '../src/physics/backend';
import { instanceDocument, type Physics } from '../src/physics/mujoco';
import {
  buildSandboxTask,
  extractSandboxObjects,
  findContainerUnder,
  findFreeSpot,
  findFreeSpotForExisting,
  instanceCounts,
  instanceOrdinal,
  moveSandboxObject,
  nextInstanceName,
  placeInsideContainer,
  rotateSandboxObject,
  toPlacement,
  validateSandboxObjects,
  type SandboxObject,
} from '../src/scene/builder';
import { materializeScenePlan, runSceneAgent, type SceneTurnOutput } from '../src/scene/compose';
import { assetOf, catalogEntry, instanceEntry, policies, type Workcell } from '../src/sim/contract';
import { readGoal } from '../src/sim/goal';
import { Playback } from '../src/sim/playback';
import { compareRecording, readRecording } from '../src/sim/recording';
import { sceneGround } from '../src/sim/scene';
import { sceneOf } from '../src/sim/scoring';
import { checkStart } from '../src/task/check';
import { openEpisode, replayEpisode } from '../src/task/open';
import { instantiate, resolveTask, taskSchema } from '../src/task/task';
import { wording } from '../src/web/goals';
import { locales } from '../src/web/locale';
import documents from './fixtures/instance-documents.json';
// The example tasks register their teachers.
import '../examples';

// A scene places any number of instances of one catalog object, each under a name of its own. `bun run test` builds
// the libraries these scenes take their objects from: `fixtures` with its jointed objects, `seams` with its sealed
// case, and `instances` with `open_tray`, a container in a finish, whose document brings a material.
let spec: Workcell, world: Physics, tableTopM: number;
beforeAll(async () => {
  spec = await localManifest('nominal', ['fixtures', 'seams', 'instances']);
  world = await localPhysics(spec);
  tableTopM = groundOf().surfaces[0].topM;
});
afterAll(() => world?.close());

const task = (objects: object[], rest: object = {}, workcell = spec) =>
  resolveTask(
    {
      schemaVersion: 1,
      id: 'instances',
      robot: 'rokae-wuji',
      scene: { extends: 'workstation', objects },
      episodes: { seeds: [1] },
      ...rest,
    },
    workcell
  );
// A block rests with its origin 25 mm above the table.
const block = (name: string, x: number, y: number, rest: object = {}) => ({
  name,
  ...(name === 'red_block' ? {} : { asset: 'red_block' }),
  positionM: [x, y, tableTopM + 0.0255],
  ...rest,
});
// Three red blocks, one of them in its own color, beside the blue block.
const blocks = () => [
  block('red_block', 0.5, -0.2),
  block('red_block_2', 0.5, 0),
  block('crimson', 0.5, 0.2, { color: '#00FF80' }),
  { name: 'blue_block', positionM: [0.7, 0, tableTopM + 0.0255] },
];
// A second engine of the same build, named as a host engine so its recordings read back.
const second = (other: Physics): Dynamics =>
  new Proxy(other, {
    get: (target, key) => {
      if (key === 'backend') return { ...target.backend, id: 'mujoco-native' };
      const value = Reflect.get(target, key, target);
      return typeof value === 'function' ? value.bind(target) : value;
    },
  });
const rgbaOf = (on: Physics, geom: string) => {
  const g = on.geomNames.indexOf(geom);
  expect(g).toBeGreaterThanOrEqual(0);
  return Array.from((on.model.geom_rgba as Float32Array).subarray(4 * g, 4 * g + 4), (v) => Math.round(v * 1e6) / 1e6);
};

describe('the scene contract', () => {
  test('an object is its catalog object, or an instance of its asset under its own name', () => {
    expect(assetOf({ name: 'red_block' })).toBe('red_block');
    expect(assetOf({ name: 'crimson', asset: 'red_block' })).toBe('red_block');
    expect(catalogEntry(spec, { name: 'crimson', asset: 'red_block' })?.name).toBe('red_block');
    expect(catalogEntry(spec, { name: 'crimson' })).toBeUndefined();
    const tray = spec.objects.find((o) => o.name === 'open_tray')!;
    // The catalog object under its own name keeps its entry. An instance has it under its name and in its color,
    // with the geoms of its affordances named as its model names them.
    expect(instanceEntry(tray, { name: 'open_tray' })).toBe(tray);
    expect(instanceEntry(tray, { name: 'bin', color: '#102030' })).toEqual({
      ...tray,
      name: 'bin',
      color: '#102030',
      affordances: { handle: ['bin_1', 'bin_2'] },
    });
    expect(instanceEntry(tray, { name: 'open_tray_2' })).toMatchObject({
      name: 'open_tray_2',
      color: tray.color,
      affordances: { handle: ['open_tray_2_1', 'open_tray_2_2'] },
    });
    expect(tray.affordances).toEqual({ handle: ['open_tray_1', 'open_tray_2'] });
  });

  test('the task schema states the asset and the color of a scene object', () => {
    const { properties } = taskSchema.definitions.object;
    expect(properties.name.pattern).toBe('^[a-z][a-z0-9_]{0,31}$');
    expect(properties.asset.pattern).toBe('^[a-z][a-z0-9_]{0,31}$');
    expect(properties.color.pattern).toBe('^#[0-9a-fA-F]{6}$');
  });

  test('a task resolves its instances, omits an asset that is the name, and resolves again to itself', () => {
    const resolved = task([...blocks(), { name: 'green_block', asset: 'green_block', positionM: [0.7, 0.2, tableTopM + 0.0255] }]);
    expect(resolved.scene.objects.map(({ name, asset, color }) => ({ name, asset, color }))).toEqual([
      { name: 'red_block', asset: undefined, color: undefined },
      { name: 'red_block_2', asset: 'red_block', color: undefined },
      { name: 'crimson', asset: 'red_block', color: '#00FF80' },
      { name: 'blue_block', asset: undefined, color: undefined },
      { name: 'green_block', asset: undefined, color: undefined },
    ]);
    expect('asset' in resolved.scene.objects[4]).toBe(false);
    expect(resolveTask(JSON.parse(JSON.stringify(resolved)), spec)).toEqual(resolved);
    // The episode keeps each instance's asset and color, with its seeded start.
    const jittered = task([block('red_block', 0.5, -0.2, { jitterXYM: 0.01 }), block('crimson', 0.5, 0.2, { color: '#00ff80', jitterWith: 'red_block' })]);
    const episode = instantiate(jittered, 1);
    expect(episode.scene.objects[1]).toMatchObject({ name: 'crimson', asset: 'red_block', color: '#00ff80', jitterWith: 'red_block' });
    const [lead, led] = episode.scene.objects;
    // The follower takes its leader's offsets, by the leader's name in the scene.
    expect(lead.positionM[0]).not.toBe(0.5);
    expect(led.positionM[0] - 0.5).toBeCloseTo(lead.positionM[0] - 0.5, 12);
    expect(led.positionM[1] - 0.2).toBeCloseTo(lead.positionM[1] + 0.2, 12);
  });

  test('a task refuses an unknown asset, a color that is none, a name given twice and a name the model has', () => {
    const at = [0.5, 0, tableTopM + 0.0255];
    const refused = (objects: object[], rest: object = {}) => {
      try {
        task(objects, rest);
      } catch (error) {
        return (error as { field?: string }).field ?? String(error);
      }
      return 'accepted';
    };
    expect(refused([{ name: 'crimson', asset: 'no_such_block', positionM: at }])).toBe('/scene/objects/0/asset');
    expect(refused([{ name: 'crimson', positionM: at }])).toBe('/scene/objects/0/name');
    expect(refused([{ name: 'crimson', asset: 'Red_Block', positionM: at }])).toBe('/scene/objects/0/asset');
    expect(refused([{ name: 'Crimson', asset: 'red_block', positionM: at }])).toBe('/scene/objects/0/name');
    expect(refused([{ name: 'a'.repeat(33), asset: 'red_block', positionM: at }])).toBe('/scene/objects/0/name');
    for (const color of ['red', '#12345', '#1234567', '#12345g', 0x123456])
      expect(refused([{ name: 'crimson', asset: 'red_block', color, positionM: at }])).toBe('/scene/objects/0/color');
    expect(refused([block('red_block', 0.5, -0.2), block('red_block', 0.5, 0.2)])).toBe('/scene/objects/1/name');
    expect(refused([block('twin', 0.5, -0.2), { name: 'twin', asset: 'blue_block', positionM: [0.5, 0.2, at[2]] }])).toBe(
      '/scene/objects/1/name'
    );
    // The model names the button of spring_button after the object and the part.
    expect(
      refused([
        { name: 'spring_button', positionM: [0.5, -0.2, tableTopM + 0.021] },
        { name: 'spring_button_button', asset: 'red_block', positionM: [0.5, 0.2, at[2]] },
      ])
    ).toBe('/scene/objects/1/name');
    // An instance's joints are those of its asset, and an episode poses it by its name.
    expect(refused([{ name: 'knob', asset: 'spring_button', positionM: [0.5, 0, tableTopM + 0.021], joints: { lid: 0 } }])).toBe(
      '/scene/objects/0/joints/lid'
    );
    expect(
      refused([{ name: 'knob', asset: 'spring_button' }], {
        episodes: [{ seed: 1, poses: { spring_button: { positionM: [0.5, 0, tableTopM + 0.021] } } }],
      })
    ).toBe('/episodes/0/poses/spring_button');
    const posed = task([{ name: 'knob', asset: 'spring_button' }], {
      episodes: [{ seed: 1, poses: { knob: { positionM: [0.5, 0, tableTopM + 0.021], joints: { button: -0.004 } } } }],
    });
    expect(instantiate(posed, 1).scene.objects[0]).toEqual({
      name: 'knob',
      asset: 'spring_button',
      positionM: [0.5, 0, tableTopM + 0.021],
      joints: { button: -0.004 },
    });
  });

  test('a goal names the instances, and a rule reads each one under its own name', () => {
    const stacked = task(blocks(), { success: { type: 'stack@1' } });
    expect(stacked.success).toMatchObject({ objects: ['red_block', 'red_block_2', 'crimson', 'blue_block'] });
    const settled = task(blocks().slice(1), { success: { type: 'settle@1' } });
    expect(settled.success).toMatchObject({ object: 'red_block_2' });
    expect(() => task(blocks(), { success: { type: 'settle@1', object: 'green_block' } })).toThrow('Name an object the scene places');
    expect(() => readGoal({ type: 'settle@1', object: 'crimson' }, ['red_block'], spec)).toThrow('Name an object the scene places');
    expect(readGoal({ type: 'settle@1', object: 'crimson' }, [{ name: 'crimson', asset: 'red_block' }], spec)).toMatchObject({
      object: 'crimson',
    });
    const scored = sceneOf(instantiate(stacked, 1), spec);
    expect(scored.objects.map((o) => [o.name, o.catalog.name, o.catalog.color])).toEqual([
      ['red_block', 'red_block', '#c4382b'],
      ['red_block_2', 'red_block_2', '#c4382b'],
      ['crimson', 'crimson', '#00FF80'],
      ['blue_block', 'blue_block', spec.objects.find((o) => o.name === 'blue_block')!.color],
    ]);
    expect(scored.objects[2].catalog.boundsM).toEqual(spec.objects.find((o) => o.name === 'red_block')!.boundsM);
  });

  test('the workbench words an instance the locale does not name as its catalog object', () => {
    // A program names its objects in the locale. The catalog's own blocks read as their names.
    const strings = { ...locales.en, object_red_block: 'Red cube' } as (typeof locales)['en'];
    const words = wording(
      () => strings,
      () => spec
    );
    const red = words.objectName('red_block');
    expect(red).toBe('Red cube');
    expect(words.objectName('blue_block')).toBe('blue block');
    expect(words.objectName('red_block_2')).toBe('red block 2');
    const scene = words.within([{ name: 'red_block' }, { name: 'red_block_2', asset: 'red_block' }, { name: 'knob', asset: 'spring_button' }]);
    expect(scene.objectName('red_block_2')).toBe(red);
    expect(scene.objectName('red_block')).toBe(red);
    expect(scene.objectName('knob')).toBe('spring button');
    // A joint of an instance has the kind of its asset's: the button slides, in millimeters.
    expect(scene.jointValue('knob', 'button', -0.004)).toBe('-4 mm');
    expect(words.jointValue('knob', 'button', -0.004)).not.toBe('-4 mm');
  });
});

describe('an instance document', () => {
  for (const { title, asset, name, includeAssets, color, expected } of documents.cases as {
    title: string;
    asset: string;
    name: string;
    includeAssets: boolean;
    color?: string;
    expected: string;
  }[])
    test(title, () => {
      expect(instanceDocument(documents.xml, asset, name, includeAssets, color)).toBe(expected);
    });

  test('only bodies, joints, geoms and constraints change, and only by their names and colors', () => {
    const { xml } = documents;
    expect(instanceDocument(xml, 'cup', 'cup', true)).toBe(xml);
    const first = instanceDocument(xml, 'cup', 'mug', true),
      later = instanceDocument(xml, 'cup', 'mug_2', false, '#00ff80');
    // The first instance of an asset brings its meshes, textures and materials, under their own names.
    expect(first.match(/<asset>[\s\S]*<\/asset>/)?.[0]).toBe(xml.match(/<asset>[\s\S]*<\/asset>/)![0]);
    expect(later).not.toContain('<asset');
    for (const made of [first, later]) {
      expect(made).toContain('mesh="object_cup_0_visual" material="object_cup_0_visual"');
      expect(made).toContain('material="object_cup_finish"');
      // A name that only begins like the asset's is another name.
      expect(made).toContain('name="cupboard"');
      expect(made).not.toMatch(/\s(name|body1|body2)="cup(_[^"]*)?"/);
    }
    expect(first).toContain('<connect name="mug_seam_0" body1="mug_lid" body2="mug"');
    // A mesh and a textured shape keep their look, a primitive takes the color and keeps its opacity, and one
    // without a color gets it opaque.
    expect(later).toContain('name="mug_2_0_visual" type="mesh" mesh="object_cup_0_visual" material="object_cup_0_visual" rgba="1 1 1 1"');
    expect(later).toContain('name="mug_2_2" mass="0.1" contype="1" conaffinity="3" type="box" size="0.03 0.03 0.04" group="3" rgba="0 1 0.501961 0"');
    expect(later).toContain('name="mug_2_3" mass="0.05" contype="1" conaffinity="3" type="sphere" size="0.01" material="object_cup_finish" rgba="0 1 0.501961 1" />');
    expect(later).toContain('name="mug_2_lid_0" mass="0.02" contype="1" conaffinity="3" type="box" size="0.03 0.03 0.002" rgba="0 1 0.501961 0.5"');
  });
});

describe('the MuJoCo world', () => {
  test('holds several instances of one block, each with its own body, geoms, pose and color', () => {
    const multi = task(blocks());
    const episode = openEpisode(world, multi, 1, { horizonTicks: 600 });
    expect(world.objects.map(({ name, asset, color }) => ({ name, asset, color }))).toEqual([
      { name: 'red_block', asset: 'red_block', color: undefined },
      { name: 'red_block_2', asset: 'red_block', color: undefined },
      { name: 'crimson', asset: 'red_block', color: '#00FF80' },
      { name: 'blue_block', asset: 'blue_block', color: undefined },
    ]);
    expect(world.model.nq).toBe(spec.joints.length + 7 * 4);
    expect(new Set(world.objects.map((o) => o.body)).size).toBe(4);
    for (const name of ['red_block_0', 'red_block_2_0', 'crimson_0', 'blue_block_0']) expect(world.geomNames).toContain(name);
    // The instances share their asset's shape and mass, and one of them draws in its own color.
    const red = [0.768627, 0.219608, 0.168627, 1];
    expect(rgbaOf(world, 'red_block_0')).toEqual(red);
    expect(rgbaOf(world, 'red_block_2_0')).toEqual(red);
    expect(rgbaOf(world, 'crimson_0')).toEqual([0, 1, 0.501961, 1]);
    expect(world.boxes('crimson')).toEqual(world.boxes('red_block'));
    expect(world.hull('red_block_2')).toEqual(world.hull('red_block'));
    for (const { body } of world.objects.slice(0, 3)) expect(world.model.body_subtreemass[body]).toBeCloseTo(0.1, 12);
    episode.advance(600);
    const { objects } = episode.measured;
    expect(objects.map((o) => o.pose.slice(0, 2).map((v) => Math.round(v * 1e3) / 1e3))).toEqual([
      [0.5, -0.2],
      [0.5, 0],
      [0.5, 0.2],
      [0.7, 0],
    ]);
    for (const o of objects) {
      expect(o.pose[2]).toBeCloseTo(tableTopM + 0.025, 3);
      expect(o).toMatchObject({ table: true, robot: [], touching: [] });
    }
  });

  test('tells the instances apart in contact, and an instance scores as any object does', () => {
    // One instance stands on another: each touches the other by its place in the scene.
    const stacked = task(
      [block('red_block', 0.5, 0), block('red_block_2', 0.5, 0, { positionM: [0.5, 0, tableTopM + 0.0765] }), block('crimson', 0.5, 0.2)],
      { success: { type: 'stack@1', objects: ['red_block', 'red_block_2'] } }
    );
    const episode = openEpisode(world, stacked, 1, { horizonTicks: 600 });
    episode.advance(600);
    const [lower, upper, apart] = episode.measured.objects;
    expect(lower).toMatchObject({ table: true, touching: [1] });
    expect(upper).toMatchObject({ table: false, touching: [0] });
    expect(apart).toMatchObject({ table: true, touching: [] });
    expect(upper.pose[2]).toBeCloseTo(tableTopM + 0.075, 3);
    // A dropped instance settles, by its own name.
    const dropped = task([block('red_block', 0.5, -0.2), block('crimson', 0.5, 0.2, { positionM: [0.5, 0.2, tableTopM + 0.1] })], {
      success: { type: 'settle@1', object: 'crimson' },
    });
    const fall = openEpisode(world, dropped, 1, { horizonTicks: 900 });
    fall.advance(900);
    expect(fall.result()).toMatchObject({ success: true });
  });

  test('compiles a scene once for the same names, assets and colors, and again when one changes', () => {
    const ground = groundOf();
    world.scene(ground, sceneRefs(blocks()));
    const model = world.model;
    // The objects themselves, with their poses, name the same scene.
    world.scene(ground, blocks());
    expect(world.model).toBe(model);
    const recolored = blocks().map((o) => (o.name === 'crimson' ? { ...o, color: '#00FF81' } : o));
    world.scene(ground, recolored);
    expect(world.model).not.toBe(model);
    expect(rgbaOf(world, 'crimson_0')).toEqual([0, 1, 0.505882, 1]);
    const next = world.model;
    world.scene(ground, recolored.map((o) => (o.name === 'crimson' ? { ...o, asset: 'green_block' } : o)));
    expect(world.model).not.toBe(next);
    // Names alone stay a scene of catalog objects, and one is the same scene as its object stated in full.
    world.scene(ground, ['red_block', 'blue_block']);
    const plain = world.model;
    world.scene(ground, [{ name: 'red_block', asset: 'red_block' }, { name: 'blue_block' }]);
    expect(world.model).toBe(plain);
    expect(world.objects.map((o) => o.name)).toEqual(['red_block', 'blue_block']);
    // The catalog object in another color, and after another instance of it, composes too.
    world.scene(ground, [
      { name: 'first', asset: 'red_block' },
      { name: 'red_block', color: '#0000ff' },
    ]);
    expect(rgbaOf(world, 'red_block_0')).toEqual([0, 0, 1, 1]);
    expect(rgbaOf(world, 'first_0')).toEqual([0.768627, 0.219608, 0.168627, 1]);
    for (const refused of [
      ['red_block', 'red_block'],
      [{ name: 'twin', asset: 'red_block' }, { name: 'twin', asset: 'blue_block' }],
      [{ name: 'crimson', asset: 'no_such_block' }],
      [{ name: 'crimson' }],
      [{ name: 'Crimson', asset: 'red_block' }],
      [{ name: 'crimson', asset: 'red_block', color: 'red' }],
    ])
      expect(() => world.scene(ground, refused)).toThrow('Unknown or repeated workcell object');
  });

  test('an independent state holds the same instances, and its own start', () => {
    const multi = task(blocks());
    const first = openEpisode(world, multi, 1, { horizonTicks: 300 });
    const other = world.independentState();
    try {
      expect(other.objects.map(({ name, asset, color }) => ({ name, asset, color }))).toEqual(
        world.objects.map(({ name, asset, color }) => ({ name, asset, color }))
      );
      const again = openEpisode(other, multi, 1, { horizonTicks: 300 });
      first.advance(300);
      again.advance(300);
      expect(again.measured.objects.map((o) => o.pose)).toEqual(first.measured.objects.map((o) => o.pose));
    } finally {
      other.close();
    }
  });

  test('holds instances of jointed, sealed and container objects, each with its own parts', () => {
    // Two sprung buttons, one pressed at the start, and two sealed cases.
    const jointed = task(
      [
        { name: 'spring_button', positionM: [0.4, -0.3, tableTopM + 0.0205], joints: { button: -0.008 } },
        { name: 'knob', asset: 'spring_button', color: '#123456', positionM: [0.4, 0.3, tableTopM + 0.0205] },
        { name: 'sealed_case', positionM: [0.62, -0.2, tableTopM] },
        { name: 'case_b', asset: 'sealed_case', positionM: [0.62, 0.2, tableTopM] },
      ],
      { success: { type: 'settle@1', object: 'knob' } }
    );
    const start = openEpisode(world, jointed, 1, { horizonTicks: 1200, capture: true });
    expect(start.measured.objects.map((o) => o.joints)).toEqual([[-0.008], [0], [0, 0], [0, 0]]);
    expect(world.objects.map((o) => o.parts.map((p) => p.name))).toEqual([['button'], ['button'], ['lid', 'tongue'], ['lid', 'tongue']]);
    // Each instance has the bodies of its own parts, and each sealed case the constraints of its own seam.
    const parts = world.objects.flatMap((o) => o.parts.map((p) => p.body));
    expect(new Set(parts).size).toBe(6);
    const [, , sealed, other] = world.objects;
    expect(sealed.seam!.held).toHaveLength(24);
    expect(other.seam!.held).toHaveLength(24);
    expect(new Set([...sealed.seam!.held, ...other.seam!.held]).size).toBe(48);
    expect(other.seam!.bodies).not.toEqual(sealed.seam!.bodies);
    expect(world.part('knob', 'button')).toEqual(world.part('spring_button', 'button'));
    // The instance's color reaches the primitives of its base and of its part.
    expect(rgbaOf(world, 'knob_0')).toEqual([0.070588, 0.203922, 0.337255, 1]);
    expect(rgbaOf(world, 'knob_button_0')).toEqual([0.070588, 0.203922, 0.337255, 1]);
    expect(rgbaOf(world, 'spring_button_button_0')).toEqual([0.784314, 0.062745, 0.180392, 1]);
    start.advance(1200);
    const [pressed, released, caseA, caseB] = start.measured.objects;
    // The pressed button springs back, and the seams hold both lids closed and stay whole.
    expect(pressed.joints![0]).toBeGreaterThan(-0.002);
    expect(released.joints![0]).toBeGreaterThan(-0.002);
    expect(caseA.rupture).toEqual(Array(24).fill(0));
    expect(caseB.rupture).toEqual(Array(24).fill(0));
    expect(Math.abs(caseA.joints![0])).toBeLessThan(0.02);
    caseB.joints!.forEach((q, k) => expect(q).toBeCloseTo(caseA.joints![k], 9));
    const recording = JSON.parse(JSON.stringify(start.recording()));
    const source = readRecording(recording, spec, readTrace);
    expect(source.samples.at(-1)!.objectJoints!.map((q) => q.length)).toEqual([1, 1, 2, 2]);
    const replay = replayEpisode(world, source);
    replay.advance(1200);
    expect(compareRecording(source, replay.recording())).toMatchObject({ matches: true, sameOutcome: true });
  });

  test('holds two containers of one asset, each with a block instance inside it', () => {
    // The tray's document brings a material, which the scene's model names once for both trays.
    const trays = task([
      { name: 'open_tray', positionM: [0.5, -0.2, tableTopM + 0.0005] },
      { name: 'bin', asset: 'open_tray', color: '#3366cc', positionM: [0.5, 0.2, tableTopM + 0.0005] },
      block('red_block', 0.5, -0.2, { positionM: [0.5, -0.2, tableTopM + 0.009 + 0.025], jitterWith: 'open_tray' }),
      block('crimson', 0.5, 0.2, { positionM: [0.5, 0.2, tableTopM + 0.009 + 0.025], jitterWith: 'bin', color: '#00ff80' }),
    ]);
    const episode = openEpisode(world, trays, 1, { horizonTicks: 900 });
    const material = world.mj.mj_name2id(world.model, world.mj.mjtObj.mjOBJ_MATERIAL.value, 'object_open_tray_finish');
    expect(material).toBeGreaterThanOrEqual(0);
    for (const geom of ['open_tray_0', 'bin_0', 'bin_5_visual'])
      expect(world.model.geom_matid[world.geomNames.indexOf(geom)]).toBe(material);
    // Both trays draw in the one material their asset brings.
    expect(objectMaterials(world)).toEqual(['object_open_tray_finish']);
    // The tray's walls and its drawn marking take the instance's color.
    expect(rgbaOf(world, 'open_tray_0')).toEqual([0.690196, 0.705882, 0.721569, 1]);
    expect(rgbaOf(world, 'bin_0')).toEqual([0.2, 0.4, 0.8, 1]);
    expect(rgbaOf(world, 'bin_5_visual')).toEqual([0.2, 0.4, 0.8, 1]);
    // An affordance of an instance lies on the instance's own geoms.
    expect(world.affordance('bin', 'handle').boxes).toEqual(world.affordance('open_tray', 'handle').boxes);
    expect(world.affordance('bin', 'handle').boxes).toHaveLength(2);
    episode.advance(900);
    const [tray, bin, inTray, inBin] = episode.measured.objects;
    expect(tray).toMatchObject({ table: true, touching: [2] });
    expect(bin).toMatchObject({ table: true, touching: [3] });
    expect(inTray).toMatchObject({ table: false, touching: [0] });
    expect(inBin).toMatchObject({ table: false, touching: [1] });
    expect(inBin.pose[2]).toBeCloseTo(tableTopM + 0.008 + 0.025, 3);
    // The start check reads each instance's bounds from its asset.
    const check = checkStart(world, trays, [1], 300);
    expect(check.objects.map((o) => o.name)).toEqual(['open_tray', 'bin', 'red_block', 'crimson']);
    expect(check.objects.flatMap((o) => o.findings.filter((f) => !f.includes('view') && !f.includes('hidden')))).toEqual([]);
  });

  test('a teacher stacks two instances of one block by their names', () => {
    const stack = resolveTask(
      {
        schemaVersion: 1,
        id: 'stack-blocks',
        robot: 'rokae-wuji',
        scene: {
          extends: 'workstation',
          objects: [
            { name: 'upper', asset: 'red_block', color: '#2f6fed', positionM: [0.52, 0.1, 0.525] },
            { name: 'red_block', positionM: [0.52, -0.08, 0.525] },
          ],
        },
        success: { type: 'stack@1', anytime: true },
        episodes: { seeds: [42] },
      },
      spec
    );
    const episode = openEpisode(world, stack, 42, { policy: policies.teacher, horizonTicks: 6000, capture: true });
    episode.advance(6000);
    expect(episode.result()).toMatchObject({ success: true, reason: 'stacked_at_rest' });
    const source = readRecording(JSON.parse(JSON.stringify(episode.recording())), spec, readTrace);
    expect(source.goal).toMatchObject({ objects: ['upper', 'red_block'] });
    const replay = replayEpisode(world, source);
    replay.advance(6000);
    expect(compareRecording(source, replay.recording())).toMatchObject({ matches: true, sameOutcome: true });
  }, 120_000);
});
// The materials the objects of the scene brought to its model.
function objectMaterials(on: Physics) {
  const { mj, model } = on;
  return Array.from({ length: model.nmat }, (_, m) => mj.mj_id2name(model, mj.mjtObj.mjOBJ_MATERIAL.value, m)).filter((name) =>
    name.startsWith('object_')
  );
}

describe('a recording of instances', () => {
  test('keeps each instance’s asset and color, reads back, replays and plays back', async () => {
    const multi = task(blocks(), { success: { type: 'settle@1', object: 'crimson' } });
    const run = (dynamics?: Dynamics) => {
      const episode = openEpisode(world, multi, 1, { horizonTicks: 600, capture: true, dynamics });
      episode.advance(600);
      return episode.recording();
    };
    const recording = run(),
      saved = JSON.parse(JSON.stringify(recording));
    expect(saved.spec.scene.objects.map((o: { name: string; asset?: string; color?: string }) => [o.name, o.asset, o.color])).toEqual([
      ['red_block', undefined, undefined],
      ['red_block_2', 'red_block', undefined],
      ['crimson', 'red_block', '#00FF80'],
      ['blue_block', undefined, undefined],
    ]);
    const source = readRecording(saved, spec, readTrace);
    expect(source.spec).toEqual(recording.spec);
    expect(JSON.parse(JSON.stringify(source))).toEqual(saved);
    expect(source.goal).toEqual({ type: 'settle@1', object: 'crimson' });
    const replay = replayEpisode(world, source);
    // The replay composes the recorded scene: the same instances in the same colors.
    expect(world.objects.map((o) => [o.name, o.asset, o.color])).toEqual([
      ['red_block', 'red_block', undefined],
      ['red_block_2', 'red_block', undefined],
      ['crimson', 'red_block', '#00FF80'],
      ['blue_block', 'blue_block', undefined],
    ]);
    replay.advance(600);
    const again = replay.recording();
    expect(compareRecording(source, again)).toMatchObject({ matches: true, sameOutcome: true, objectPositionErrorM: 0 });
    expect(again.spec).toEqual(recording.spec);
    // A recording that names an asset the workcell lacks, a color that is none or one name twice is refused.
    const tampered = (change: (objects: Record<string, unknown>[]) => void) => {
      const copy = JSON.parse(JSON.stringify(saved));
      change(copy.spec.scene.objects);
      return () => readRecording(copy, spec, readTrace);
    };
    expect(tampered((o) => (o[1].asset = 'no_such_block'))).toThrow('/spec/scene/objects/1');
    expect(tampered((o) => delete o[1].asset)).toThrow('/spec/scene/objects/1');
    expect(tampered((o) => (o[2].color = 'green'))).toThrow('/spec/scene/objects/2');
    expect(tampered((o) => (o[1].name = 'crimson'))).toThrow('/spec/scene/objects');
    expect(tampered((o) => (o[2].name = 'Crimson'))).toThrow('/spec/scene/objects/2');
    // A recording of another scene is another plan: an instance in another color does not compare.
    const other = JSON.parse(JSON.stringify(saved));
    other.spec.scene.objects[2].color = '#00FF81';
    expect(() => compareRecording(source, readRecording(other, spec, readTrace))).toThrow('Replay plan differs');
    // A recording from another engine plays back on a world that holds the same instances.
    const engine = await localPhysics(spec),
      view = await localPhysics(spec);
    try {
      const remote = readRecording(JSON.parse(JSON.stringify(run(second(engine)))), spec, readTrace);
      expect(remote.physics?.id).toBe('mujoco-native');
      const playback = new Playback(view, remote);
      expect(view.objects.map((o) => [o.name, o.asset, o.color])).toEqual(world.objects.map((o) => [o.name, o.asset, o.color]));
      playback.advance(600);
      expect(playback.done).toBe(true);
      expect(playback.measured.objects.map((o) => o.pose)).toEqual(remote.samples.at(-1)!.objectPoses);
      expect(playback.result()).toEqual(remote.result);
    } finally {
      engine.close();
      view.close();
    }
  });

  test('the native engine composes the same instances and integrates them as the default engine does', async () => {
    const native = (await openDynamics('mujoco-native', spec))!;
    try {
      const scenes = [
        task(
          blocks().map((o) => (o.name === 'crimson' ? { ...o, positionM: [0.5, 0.2, tableTopM + 0.1] } : o)),
          { success: { type: 'settle@1', object: 'crimson' } }
        ),
        task([
          { name: 'spring_button', positionM: [0.4, -0.3, tableTopM + 0.0205], joints: { button: -0.008 } },
          { name: 'knob', asset: 'spring_button', color: '#123456', positionM: [0.4, 0.3, tableTopM + 0.0205] },
          { name: 'sealed_case', positionM: [0.62, -0.2, tableTopM] },
          { name: 'case_b', asset: 'sealed_case', positionM: [0.62, 0.2, tableTopM] },
          { name: 'open_tray', positionM: [0.85, -0.45, tableTopM + 0.0005] },
          { name: 'bin', asset: 'open_tray', positionM: [0.85, 0.45, tableTopM + 0.0005] },
        ]),
      ];
      for (const scene of scenes) {
        const run = (dynamics?: Dynamics) => {
          const episode = openEpisode(world, scene, 1, { horizonTicks: 900, capture: true, dynamics });
          episode.advance(900);
          return episode.recording();
        };
        const local = run(),
          remote = run(native);
        expect(remote.physics?.id).toBe('mujoco-native');
        expect(remote.spec).toEqual(local.spec);
        expect(compareRecording(local, remote, true)).toMatchObject({ matches: true, sameOutcome: true, targetErrorRad: 0 });
        expect(remote.contacts.at(-1)!.objects).toEqual(local.contacts.at(-1)!.objects);
        // Its own recording replays on it.
        const source = readRecording(JSON.parse(JSON.stringify(remote)), spec, readTrace);
        const replay = replayEpisode(world, source, { dynamics: native });
        replay.advance(900);
        expect(compareRecording(source, replay.recording())).toMatchObject({ matches: true, objectPositionErrorM: 0 });
      }
      // The engine names what it refuses, and still serves the next scene.
      for (const refused of [
        ['red_block', 'red_block'],
        [{ name: 'crimson', asset: 'no_such_block' }],
        [{ name: 'crimson', asset: 'red_block', color: 'red' }],
      ])
        expect(() => native.scene(groundOf(), refused)).toThrow('Unknown or repeated workcell object');
      native.scene(groundOf(), [{ name: 'crimson', asset: 'red_block', color: '#00ff80' }, 'red_block']);
      native.reset([
        { name: 'red_block', positionM: [0.6, 0, 0.6] },
        { name: 'crimson', positionM: [0.6, 0.2, 0.6] },
      ]);
      expect(native.measure().objects.map((o) => o.pose.slice(0, 3))).toEqual([
        [0.6, 0, 0.6],
        [0.6, 0.2, 0.6],
      ]);
    } finally {
      native.close();
    }
  }, 180_000);
});

describe('Scene Builder instances', () => {
  test('names each further instance of an asset, within a name’s length', () => {
    expect(nextInstanceName('red_block', [])).toBe('red_block');
    expect(nextInstanceName('red_block', [{ name: 'blue_block' }])).toBe('red_block');
    expect(nextInstanceName('red_block', [{ name: 'red_block' }])).toBe('red_block_2');
    expect(nextInstanceName('red_block', [{ name: 'red_block' }, { name: 'red_block_2' }])).toBe('red_block_3');
    // The least free number, and the catalog name again once it is free.
    expect(nextInstanceName('red_block', [{ name: 'red_block' }, { name: 'red_block_3' }])).toBe('red_block_2');
    expect(nextInstanceName('red_block', [{ name: 'red_block_2' }])).toBe('red_block');
    const long = 'a'.repeat(32),
      taken = [{ name: long }];
    expect(nextInstanceName(long, taken)).toBe('a'.repeat(30) + '_2');
    for (let k = 2; k <= 10; k++) taken.push({ name: nextInstanceName(long, taken) });
    expect(taken.at(-1)!.name).toBe('a'.repeat(29) + '_10');
    expect(new Set(taken.map((o) => o.name)).size).toBe(taken.length);
    for (const { name } of taken) expect(name).toMatch(/^[a-z][a-z0-9_]{0,31}$/);
    const placed = [{ name: 'red_block' }, { name: 'red_block_2', asset: 'red_block' }, { name: 'blue_block' }];
    expect([...instanceCounts(placed)]).toEqual([
      ['red_block', 2],
      ['blue_block', 1],
    ]);
    expect(placed.map((o) => instanceOrdinal(o, placed))).toEqual([1, 2, undefined]);
  });

  test('places, moves, turns and exports instances with their asset and color', () => {
    const ground = groundOf(),
      red = spec.objects.find((o) => o.name === 'red_block')!;
    let objects: SandboxObject[] = [];
    for (let i = 0; i < 4; i++) {
      const spot = findFreeSpot(red, objects, spec, ground, [0.54, 0], 0, {
        name: nextInstanceName('red_block', objects),
        ...(i === 3 && { color: '#00ff80' }),
      });
      objects = [...objects, spot!];
    }
    expect(objects.map(({ name, asset, color }) => ({ name, asset, color }))).toEqual([
      { name: 'red_block', asset: undefined, color: undefined },
      { name: 'red_block_2', asset: 'red_block', color: undefined },
      { name: 'red_block_3', asset: 'red_block', color: undefined },
      { name: 'red_block_4', asset: 'red_block', color: '#00ff80' },
    ]);
    expect(validateSandboxObjects(objects, spec, ground)).toEqual({ ok: true });
    // No two stand on one spot.
    expect(new Set(objects.map((o) => o.positionM.slice(0, 2).join())).size).toBe(4);
    // A move and a turn keep the instance, and a repair finds it by its name.
    const moved = moveSandboxObject(objects, 'red_block_4', [0.7, 0.3], spec, ground)!;
    expect(moved.moved).toMatchObject({ name: 'red_block_4', asset: 'red_block', color: '#00ff80', positionM: [0.7, 0.3, objects[3].positionM[2]] });
    const turned = rotateSandboxObject(moved.objects, 'red_block_4', 0.5, spec, ground, { clampXY: true })!;
    expect(turned.rotated).toMatchObject({ name: 'red_block_4', asset: 'red_block', color: '#00ff80', yawRad: 0.5 });
    const repaired = findFreeSpotForExisting(turned.objects, 'red_block_4', objects[0].positionM.slice(0, 2) as [number, number], spec, ground)!;
    expect(repaired.find((o) => o.name === 'red_block_4')).toMatchObject({ asset: 'red_block', color: '#00ff80' });
    expect(validateSandboxObjects(repaired, spec, ground)).toEqual({ ok: true });
    // Two objects of one name, an unknown asset and a name that is none are refused.
    expect(validateSandboxObjects([objects[0], objects[0]], spec, ground)).toMatchObject({ ok: false, error: 'Duplicate object: red_block' });
    expect(validateSandboxObjects([{ ...objects[1], asset: 'no_such_block' }], spec, ground)).toMatchObject({ ok: false, error: 'Unknown catalog object: no_such_block' });
    expect(validateSandboxObjects([{ ...objects[1], name: 'Red' }], spec, ground)).toMatchObject({ ok: false, error: 'Invalid object name: Red' });
    // The placement omits an asset that is the name, and the task round-trips through its file.
    expect(toPlacement({ name: 'red_block', asset: 'red_block', positionM: [0.5, 0, 0.5], yawRad: 0 })).toEqual({ name: 'red_block', positionM: [0.5, 0, 0.5] });
    expect(toPlacement(turned.rotated)).toEqual({ name: 'red_block_4', asset: 'red_block', color: '#00ff80', positionM: turned.rotated.positionM, yawRad: 0.5 });
    const built = buildSandboxTask(sceneGround(ground), repaired, spec, { id: 'four-reds' });
    const resolved = resolveTask(JSON.parse(JSON.stringify(built)), spec);
    expect(resolved.scene.objects.map((o) => [o.name, o.asset, o.color])).toEqual([
      ['red_block', undefined, undefined],
      ['red_block_2', 'red_block', undefined],
      ['red_block_3', 'red_block', undefined],
      ['red_block_4', 'red_block', '#00ff80'],
    ]);
    expect(extractSandboxObjects(resolved, 0).map(({ name, asset, color }) => ({ name, asset, color }))).toEqual(
      repaired.map(({ name, asset, color }) => ({ name, asset, color }))
    );
    // The built scene runs.
    const episode = openEpisode(world, resolved, 0, { horizonTicks: 300 });
    episode.advance(300);
    expect(episode.measured.objects.every((o) => o.table)).toBe(true);
  });

  test('puts an instance inside an instance of a container', () => {
    const ground = groundOf(),
      tray = spec.objects.find((o) => o.name === 'open_tray')!;
    const z = tableTopM + 0.0005;
    let objects: SandboxObject[] = [
      { name: 'open_tray', positionM: [0.5, -0.2, z], yawRad: 0 },
      { name: 'bin', asset: 'open_tray', color: '#3366cc', positionM: [0.5, 0.2, z], yawRad: 0 },
    ];
    expect(tray.interiorM).toBeDefined();
    // The container under a point is the instance there, by its name.
    expect(findContainerUnder('red_block_2', 0.51, 0.21, objects, spec)).toBe('bin');
    expect(findContainerUnder('red_block_2', 0.51, -0.21, objects, spec)).toBe('open_tray');
    expect(findContainerUnder('bin', 0.51, 0.21, objects, spec)).toBeUndefined();
    // A new item is the catalog object of its name, or an instance of the asset it is given.
    const first = placeInsideContainer('red_block', 'open_tray', objects, spec, ground);
    expect(first.ok).toBe(true);
    objects = (first as { objects: SandboxObject[] }).objects;
    const second = placeInsideContainer('red_block_2', 'bin', objects, spec, ground, { asset: 'red_block', color: '#00ff80' });
    expect(second.ok).toBe(true);
    objects = (second as { objects: SandboxObject[] }).objects;
    expect(objects.slice(2).map(({ name, asset, color, positionM }) => ({ name, asset, color, xy: positionM.slice(0, 2) }))).toEqual([
      { name: 'red_block', asset: undefined, color: undefined, xy: [0.5, -0.2] },
      { name: 'red_block_2', asset: 'red_block', color: '#00ff80', xy: [0.5, 0.2] },
    ]);
    expect(objects[3].positionM[2]).toBeCloseTo(z + 0.008 + 0.025 + 0.0005, 6);
    expect(validateSandboxObjects(objects, spec, ground)).toEqual({ ok: true });
    // An item of the scene moves to the other container as itself.
    const swapped = placeInsideContainer('red_block_2', 'open_tray', objects.filter((o) => o.name !== 'red_block'), spec, ground);
    expect(swapped.ok && swapped.objects.find((o) => o.name === 'red_block_2')).toMatchObject({ asset: 'red_block', color: '#00ff80', positionM: [0.5, -0.2, objects[2].positionM[2]] });
    expect(placeInsideContainer('red_block_3', 'bin', objects, spec, ground)).toMatchObject({ ok: false });
    expect(placeInsideContainer('red_block', 'red_block_2', objects, spec, ground)).toMatchObject({ ok: false });
  });

  test('the composer places one instance per placement of a catalog object', async () => {
    const ground = groundOf();
    const req = { instruction: 'three red blocks in a tray', spec, ground };
    const plan = {
      id: 'three-reds',
      placements: [
        { name: 'red_block', x: 0.5, y: -0.2 },
        { name: 'open_tray', x: 0.6, y: 0.25 },
        { name: 'red_block', x: 0.5, y: 0 },
        { name: 'red_block', inside: 'open_tray' },
        { name: 'open_tray', x: 0.6, y: -0.3 },
        { name: 'no_such_block', x: 0.7, y: 0 },
      ],
    };
    const made = materializeScenePlan(plan, req);
    expect(made.skipped).toEqual([{ name: 'no_such_block', reason: 'unknown catalog object' }]);
    expect(made.objects.map(({ name, asset, jitterWith }) => ({ name, asset, jitterWith }))).toEqual([
      { name: 'red_block', asset: undefined, jitterWith: undefined },
      { name: 'open_tray', asset: undefined, jitterWith: undefined },
      { name: 'red_block_2', asset: 'red_block', jitterWith: undefined },
      { name: 'open_tray_2', asset: 'open_tray', jitterWith: undefined },
      { name: 'red_block_3', asset: 'red_block', jitterWith: undefined },
    ]);
    expect(made.objects[4].positionM.slice(0, 2)).toEqual(made.objects[1].positionM.slice(0, 2));
    expect(validateSandboxObjects(made.objects, spec, ground)).toEqual({ ok: true });
    expect(resolveTask(JSON.parse(JSON.stringify(made.task)), spec).scene.objects.map((o) => o.name)).toEqual(made.objects.map((o) => o.name));
    // A plan that names the instances of the current scene keeps them, with their asset and color.
    const current: SandboxObject[] = [
      { name: 'crimson', asset: 'red_block', color: '#00ff80', positionM: [0.5, 0, tableTopM + 0.0255], yawRad: 0 },
    ];
    const kept = materializeScenePlan(
      { placements: [{ name: 'crimson', x: 0.6, y: 0.1 }, { name: 'crimson', x: 0.6, y: -0.1 }, { name: 'red_block', x: 0.5, y: 0.3 }] },
      { ...req, currentObjects: current }
    );
    expect(kept.objects.map(({ name, asset, color }) => ({ name, asset, color }))).toEqual([
      { name: 'crimson', asset: 'red_block', color: '#00ff80' },
      { name: 'red_block', asset: undefined, color: undefined },
      { name: 'red_block_2', asset: 'red_block', color: undefined },
    ]);
    // The agent's tools: place_object moves an object of the table by its name, and adds another instance on request.
    const turns: { name: string; arguments: object }[][] = [
      [{ name: 'set_scene', arguments: { id: 'reds', placements: [{ name: 'red_block', x: 0.5, y: -0.2 }, { name: 'red_block', x: 0.5, y: 0.2 }] } }],
      [{ name: 'place_object', arguments: { name: 'red_block', x: 0.7, y: 0 } }],
      [{ name: 'place_object', arguments: { name: 'red_block', another: true, x: 0.6, y: 0 } }],
      [{ name: 'place_object', arguments: { name: 'red_block_2', x: 0.45, y: 0.3 } }],
      [{ name: 'remove_object', arguments: { name: 'red_block' } }],
      [{ name: 'place_object', arguments: { name: 'red_block', x: 0.7, y: -0.3 } }],
      [{ name: 'get_scene', arguments: {} }],
      [],
    ];
    const replies: string[] = [];
    let turn = 0;
    const result = await runSceneAgent(
      req,
      async (messages): Promise<SceneTurnOutput> => {
        replies.push(...messages.filter((m) => m.role === 'tool').map((m) => m.content ?? ''));
        const calls = turns[turn++] ?? [];
        return {
          content: calls.length ? '' : 'Done.',
          toolCalls: calls.map((call, i) => ({ id: `call-${turn}-${i}`, name: call.name, arguments: JSON.stringify(call.arguments) })),
        } as SceneTurnOutput;
      },
      { maxTurns: 8 }
    );
    expect(result.objects.map(({ name, asset, positionM }) => ({ name, asset, xy: positionM.slice(0, 2) }))).toEqual([
      { name: 'red_block_2', asset: 'red_block', xy: [0.45, 0.3] },
      { name: 'red_block_3', asset: 'red_block', xy: [0.6, 0] },
      { name: 'red_block', asset: undefined, xy: [0.7, -0.3] },
    ]);
    const scene = JSON.parse(replies.at(-1)!);
    expect(scene.objects.map((o: { name: string; asset?: string }) => [o.name, o.asset])).toEqual([
      ['red_block_2', 'red_block'],
      ['red_block_3', 'red_block'],
      ['red_block', undefined],
    ]);
    expect(replies.some((r) => r === JSON.stringify({ ok: true, name: 'red_block_3' }))).toBe(true);
  });

  test('CLI scene build places an instance for each further --place of a catalog object', async () => {
    const out = await mkdtemp(join(tmpdir(), 'ymir-instances-'));
    const cli = async (args: string[]) => {
      const proc = Bun.spawn(['bun', 'src/host/cli.ts', ...args], { cwd: root, stdout: 'pipe', stderr: 'pipe' });
      const [stdout, stderr, code] = await Promise.all([new Response(proc.stdout).text(), new Response(proc.stderr).text(), proc.exited]);
      return { code, stdout, stderr };
    };
    try {
      const file = join(out, 'reds.json');
      const built = await cli([
        'scene', 'build',
        '--place', 'red_block@0.50,-0.20',
        '--place', 'red_block@0.50,0.00,45',
        '--place', 'blue_block@0.70,0.00',
        '--place', 'red_block@0.50,0.20',
        '--out', file,
      ]);
      expect(built.code).toBe(0);
      const report = JSON.parse(built.stdout);
      expect(report.objects.map((o: SandboxObject) => [o.name, o.asset, o.positionM.slice(0, 2)])).toEqual([
        ['red_block', undefined, [0.5, -0.2]],
        ['red_block_2', 'red_block', [0.5, 0]],
        ['blue_block', undefined, [0.7, 0]],
        ['red_block_3', 'red_block', [0.5, 0.2]],
      ]);
      expect(report.objects[1].yawRad).toBeCloseTo(Math.PI / 4, 9);
      const saved = await Bun.file(file).json();
      expect(saved.scene.objects.map((o: { name: string; asset?: string }) => [o.name, o.asset])).toEqual([
        ['red_block', undefined],
        ['red_block_2', 'red_block'],
        ['blue_block', undefined],
        ['red_block_3', 'red_block'],
      ]);
      expect((await cli(['validate', file])).code).toBe(0);
      // Editing it: the first --place of a name on the table moves that object, an instance by its own name, and
      // a further --place of the catalog object adds one more. --objects counts the instances it asks for.
      const edited = await cli([
        'scene', 'build', '--from', file,
        '--place', 'red_block_2@0.60,0.30',
        '--place', 'red_block@0.45,-0.30',
        '--place', 'red_block@0.80,0.30',
        '--objects', 'green_block,green_block,red_block',
        '--inside', 'green_block:no_such_tray',
      ]);
      expect(edited.code).not.toBe(0);
      const again = await cli([
        'scene', 'build', '--from', file,
        '--place', 'red_block_2@0.60,0.30',
        '--place', 'red_block@0.45,-0.30',
        '--place', 'red_block@0.80,0.30',
        '--objects', 'green_block,green_block,red_block',
      ]);
      expect(again.code).toBe(0);
      const next = JSON.parse(again.stdout);
      expect(next.objects.map((o: SandboxObject) => [o.name, o.asset, o.positionM.slice(0, 2)]).slice(0, 5)).toEqual([
        ['red_block', undefined, [0.45, -0.3]],
        ['red_block_2', 'red_block', [0.6, 0.3]],
        ['blue_block', undefined, [0.7, 0]],
        ['red_block_3', 'red_block', [0.5, 0.2]],
        ['red_block_4', 'red_block', [0.8, 0.3]],
      ]);
      expect(next.objects.slice(5).map((o: SandboxObject) => [o.name, o.asset])).toEqual([
        ['green_block', undefined],
        ['green_block_2', 'green_block'],
      ]);
      expect((await cli(['scene', 'build', '--place', 'no_such_block@0.5,0'])).code).not.toBe(0);
    } finally {
      await rm(out, { recursive: true, force: true });
    }
  }, 120_000);
});
