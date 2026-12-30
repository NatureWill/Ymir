import { afterAll, beforeAll, expect, test } from 'bun:test';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { localManifest, localPhysics, root } from '../src/host/local';
import { checkGripEngine, chooseGloveGrip, parseGloveGrip, type GloveGrip } from '../src/physics/glove-grip';
import type { Physics } from '../src/physics/mujoco';
import { readTrace } from '../src/policy/remote-policy/recording';
import { policies, type Workcell } from '../src/sim/contract';
import { Playback } from '../src/sim/playback';
import { compareRecording, readRecording, type Recording } from '../src/sim/recording';
import { openEpisode, replayEpisode } from '../src/task/open';
import { resolveTask } from '../src/task/task';
import pushInput from '../examples/push.json';
// The example tasks register their teachers.
import '../examples';

const high: GloveGrip = { friction: [1.8, 0.03, 0.003], condim: 6, noslipIterations: 2 };
const directory = mkdtempSync(join(tmpdir(), 'ymir-glove-grip-'));
let spec: Workcell, world: Physics;
beforeAll(async () => {
  spec = await localManifest();
  world = await localPhysics(spec);
});
afterAll(() => {
  world?.close();
  rmSync(directory, { recursive: true, force: true });
});
// The contact settings of every geom by its name, and the solver's passes against slip.
function contacts({ model, geomNames }: Physics) {
  const geoms = geomNames.map((name, g) => ({
    name,
    contype: model.geom_contype[g] as number,
    condim: model.geom_condim[g] as number,
    friction: Array.from(model.geom_friction.subarray(3 * g, 3 * g + 3) as Float64Array),
  }));
  return { geoms, noslip: model.opt.noslip_iterations as number };
}
function push(gloveGrip?: GloveGrip) {
  const episode = openEpisode(world, resolveTask(pushInput, spec), 42, { policy: policies.teacher, capture: true, gloveGrip });
  episode.advance(episode.horizonTicks);
  return episode.recording();
}
function replayed(source: Recording) {
  const episode = replayEpisode(world, source);
  episode.advance(episode.horizonTicks);
  return episode.recording();
}
const reread = (recording: unknown) => readRecording(JSON.parse(JSON.stringify(recording)), spec, readTrace);

test('a glove grip is a preset or three positive coefficients', () => {
  for (const off of [undefined, 'off', 'default', 'none']) expect(parseGloveGrip(off)).toBeUndefined();
  expect(parseGloveGrip('high')).toEqual(high);
  expect(parseGloveGrip('strong')).toEqual({ ...high, friction: [2.2, 0.035, 0.004] });
  expect(parseGloveGrip('1.5, 0.02,0.001')).toEqual({ ...high, friction: [1.5, 0.02, 0.001] });
  for (const wrong of ['', 'extreme', 'toString', '1.8', '1,2', '1,2,3,4', '1,,3', '0,1,1', '1,-1,1', '1,NaN,1', '1,Infinity,1'])
    expect(() => parseGloveGrip(wrong)).toThrow('/glove-grip');
});

test('a command without the option grips high on the default engine and not at all beside another', () => {
  expect(chooseGloveGrip(undefined)).toEqual(high);
  expect(chooseGloveGrip(undefined, ['mujoco-wasm'])).toEqual(high);
  for (const engines of [['mujoco-native'], ['mujoco-wasm', 'mujoco-native']]) expect(chooseGloveGrip(undefined, engines)).toBeUndefined();
  for (const off of ['off', 'default', 'none']) expect(chooseGloveGrip(off)).toBeUndefined();
  // A stated grip stands whatever the engines, and is refused where one of them cannot apply it.
  expect(chooseGloveGrip('strong', ['mujoco-native'])).toEqual({ ...high, friction: [2.2, 0.035, 0.004] });
  expect(() => chooseGloveGrip('extreme')).toThrow('/glove-grip');
});

test('a grip changes the hand geoms that touch objects and nothing else, on the state that asks for it', () => {
  world.scene(undefined, ['blue_block']);
  const before = contacts(world),
    // It shares the compiled model until one of the two changes its scene.
    other = world.independentState();
  try {
    world.scene(undefined, ['blue_block'], high);
    const gripped = contacts(world),
      hands = new Set(Object.values(spec.hands).flatMap(({ palm, fingers }) => [...palm, ...fingers]));
    expect(gripped.noslip).toBe(2);
    expect(gripped.geoms).toEqual(
      before.geoms.map((geom) => (hands.has(geom.name) ? { ...geom, condim: 6, friction: high.friction } : geom))
    );
    // The hands' contacts among their own fingers are of the geoms left alone.
    expect(gripped.geoms.filter((g) => /^[lr]_.*_self$/.test(g.name) && g.contype !== 0 && g.condim === 1).length).toBeGreaterThan(0);
    expect(contacts(other)).toEqual(before);
    // An independent state and a compile of another scene keep the grip, and a scene without one drops it.
    const second = world.independentState();
    try {
      expect(contacts(second)).toEqual(gripped);
      second.scene(undefined, ['blue_block']);
      expect(contacts(second)).toEqual(before);
      expect(contacts(world)).toEqual(gripped);
    } finally {
      second.close();
    }
    world.scene(undefined, [], high);
    expect(contacts(world).geoms.filter((g) => g.condim === 6)).toHaveLength(hands.size);
  } finally {
    other.close();
  }
});

test('a recording keeps its grip and replays with it, and a run without one records as before', () => {
  const plain = push(),
    gripped = push(high);
  expect('gloveGrip' in plain).toBe(false);
  expect(JSON.stringify(push(parseGloveGrip('off')))).toBe(JSON.stringify(plain));
  expect(gripped.gloveGrip).toEqual(high);
  // The fields of a run without a grip, in their order, and one more.
  expect(Object.keys(gripped).filter((key) => key !== 'gloveGrip')).toEqual(Object.keys(plain));
  const source = reread(gripped),
    again = replayed(source);
  expect(JSON.stringify(again)).toBe(JSON.stringify(gripped));
  expect(compareRecording(source, again)).toMatchObject({ matches: true, objectPositionErrorM: 0, jointErrorRad: 0 });
  // Without the field the same commands move the block otherwise, and the two are not one plan.
  const { gloveGrip: _, ...stripped } = gripped,
    without = replayed(reread(stripped));
  expect(compareRecording(reread(stripped), without).matches).toBe(false);
  expect(() => compareRecording(source, without)).toThrow('Replay plan differs');
  // A playback holds the recorded scene, the grip with it.
  new Playback(world, source);
  expect(contacts(world).noslip).toBe(2);
  new Playback(world, reread(plain));
  expect(contacts(world).noslip).toBe(0);
});

test('a reader refuses a grip no run records, and an engine that does not apply one', () => {
  const recording = push(high),
    native = { id: 'mujoco-native', engine: 'mujoco', version: '4.2.0', device: 'cpu' };
  for (const gloveGrip of [
    null,
    'high',
    {},
    { ...high, friction: [1.8, 0.03] },
    { ...high, friction: [1.8, 0, 0.003] },
    { ...high, condim: 4 },
    { ...high, noslipIterations: 1e9 },
    { ...high, margin: 1 },
  ])
    expect(() => reread({ ...recording, gloveGrip })).toThrow('/gloveGrip');
  expect(() => reread({ ...recording, physics: native })).toThrow('mujoco-native does not support a glove grip');
  expect(() => checkGripEngine(high, 'mujoco-native')).toThrow('mujoco-native does not support a glove grip');
  expect(() => checkGripEngine(undefined, 'mujoco-native')).not.toThrow();
  // The episode refuses such an engine whoever opens it.
  const dynamics = new Proxy(world, {
    get: (target, key) => (key === 'backend' ? native : Reflect.get(target, key, target)),
  });
  expect(() => openEpisode(world, resolveTask(pushInput, spec), 42, { dynamics, gloveGrip: high })).toThrow('/glove-grip');
});

// One command of the CLI, with the JSON it printed.
async function sim(...args: string[]) {
  const child = Bun.spawn([process.execPath, resolve(root, 'src/host/cli.ts'), ...args], { stdout: 'pipe', stderr: 'pipe' });
  const [output, diagnostic, code] = await Promise.all([
    new Response(child.stdout).text(),
    new Response(child.stderr).text(),
    child.exited,
  ]);
  return { code, reply: JSON.parse((code ? diagnostic : output).trim().split('\n').at(-1)!) };
}

test('the CLI records and replays a grip, and refuses it on another engine before anything starts', async () => {
  const file = resolve(root, 'examples/push.json'),
    recording = join(directory, 'push.json'),
    out = join(directory, 'batch');
  const run = await sim('run', file, '--policy', 'teacher', '--glove-grip', 'high', '--record', recording);
  expect(run).toMatchObject({ code: 0, reply: { gloveGrip: high } });
  expect((await Bun.file(recording).json()).gloveGrip).toEqual(high);
  expect(await sim('replay', recording)).toMatchObject({
    code: 0,
    reply: { gloveGrip: high, episodes: [{ comparison: { matches: true, objectPositionErrorM: 0 } }] },
  });
  const refused = { code: 1, reply: { field: '/glove-grip' } };
  expect(await sim('replay', recording, '--physics', 'mujoco-native')).toMatchObject(refused);
  expect(await sim('run', file, '--glove-grip', 'high', '--physics', 'mujoco-native')).toMatchObject(refused);
  expect(await sim('run', file, '--glove-grip', 'extreme')).toMatchObject(refused);
  expect(await sim('batch', file, '--out', out, '--glove-grip', 'high', '--physics', 'mujoco-wasm,mujoco-native')).toMatchObject(refused);
  expect(existsSync(out)).toBe(false);
  const batch = await sim('batch', file, '--out', out, '--policy', 'teacher', '--glove-grip', '1.5,0.02,0.001');
  expect(batch).toMatchObject({ code: 0, reply: { gloveGrip: { friction: [1.5, 0.02, 0.001] }, errors: 0 } });
}, 120_000);

test('without the option the CLI grips high on the default engine, and off turns it off', async () => {
  const file = resolve(root, 'examples/push.json'),
    recording = join(directory, 'default.json'),
    plain = join(directory, 'plain.json');
  const run = await sim('run', file, '--policy', 'teacher', '--record', recording);
  expect(run).toMatchObject({ code: 0, reply: { gloveGrip: high } });
  expect((await Bun.file(recording).json()).gloveGrip).toEqual(high);
  for (const engine of [[], ['--physics', 'mujoco-wasm']]) {
    const off = await sim('run', file, '--ticks', '1', '--glove-grip', 'off', ...engine);
    expect(off.code).toBe(0);
    expect('gloveGrip' in off.reply).toBe(false);
  }
  expect(await sim('run', file, '--ticks', '1', '--physics', 'mujoco-wasm')).toMatchObject({ code: 0, reply: { gloveGrip: high } });
  const off = await sim('run', file, '--policy', 'teacher', '--glove-grip', 'off', '--record', plain);
  expect(off.code).toBe(0);
  expect('gloveGrip' in (await Bun.file(plain).json())).toBe(false);
}, 120_000);

test('a command that names another engine runs without a grip unless it states one', async () => {
  const file = resolve(root, 'examples/push.json'),
    out = join(directory, 'engines');
  const native = await sim('run', file, '--ticks', '1', '--physics', 'mujoco-native');
  expect(native).toMatchObject({ code: 0, reply: { physics: { id: 'mujoco-native' } } });
  expect('gloveGrip' in native.reply).toBe(false);
  expect(await sim('run', file, '--ticks', '1', '--glove-grip', 'off', '--physics', 'mujoco-native')).toMatchObject({ code: 0 });
  // Every engine of a batch runs the package's friction, the default engine included.
  const batch = await sim('batch', file, '--out', out, '--policy', 'teacher', '--physics', 'mujoco-wasm,mujoco-native');
  expect(batch).toMatchObject({ code: 0, reply: { errors: 0 } });
  expect('gloveGrip' in batch.reply).toBe(false);
  for (const engine of ['mujoco-wasm', 'mujoco-native'])
    expect('gloveGrip' in (await Bun.file(join(out, 'push-block', engine, '42.json')).json())).toBe(false);
}, 180_000);
