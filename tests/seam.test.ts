import { afterAll, beforeAll, expect, test } from 'bun:test';
import { installation, localManifest, localPhysics } from '../src/host/local';
import { openDynamics } from '../src/host/sidecar';
import { readTrace } from '../src/policy/natura-1/recording';
import type { Dynamics } from '../src/physics/backend';
import type { Physics } from '../src/physics/mujoco';
import { readWorkcell, type ObjectSeam, type Vec3, type Workcell } from '../src/sim/contract';
import { Playback } from '../src/sim/playback';
import { compareRecording, readRecording } from '../src/sim/recording';
import { openEpisode, replayEpisode } from '../src/task/open';
import { resolveTask } from '../src/task/task';

// Objects of the library `seams`, which `bun run test` builds from tests/fixtures/seams. `sealed_case` is a fixed box
// whose sprung lid is sealed to a sprung tongue along 0.24 m in 24 cells. `seam_cutter` is a rig whose carriage a
// spring drives along the seam at 0.19 to 0.08 m/s, with a knife that rides on the lid under its weight and a spring.
let spec: Workcell, world: Physics, native: Dynamics;
beforeAll(async () => {
  spec = await localManifest('nominal', ['seams']);
  world = await localPhysics(spec);
  native = (await openDynamics('mujoco-native', spec))!;
});
afterAll(() => {
  native?.close();
  world?.close();
});

const at: Vec3 = [0.62, 0.1, 0.5];
const sealed = { name: 'sealed_case', positionM: at },
  cutter = (aheadM = 0) => ({ name: 'seam_cutter', positionM: [at[0] + aheadM, at[1], at[2]], joints: { carriage: -0.125 - aheadM } });
const task = (objects: object[], workcell = spec) =>
  resolveTask(
    { schemaVersion: 1, id: 'seam', robot: 'rokae-wuji', scene: { extends: 'workstation', objects }, episodes: { seeds: [1] } },
    workcell
  );
const run = (objects: object[], horizonTicks: number, dynamics?: Dynamics, on = world) => {
  const episode = openEpisode(on, task(objects, on.spec), 1, { capture: true, horizonTicks, dynamics }),
    curve = [episode.measured.objects[0].rupture!];
  while (!episode.done) {
    episode.advance(1);
    curve.push(episode.measured.objects[0].rupture!);
  }
  return { recording: episode.recording(), curve, lid: episode.measured.objects[0].joints?.[0] ?? NaN };
};
const whole = Array(24).fill(0),
  severed = Array(24).fill(1);
// A world on a manifest whose objects differ in what a host reads from it.
const altered = (change: (object: Workcell['objects'][number]) => object) =>
  localPhysics({ ...spec, objects: spec.objects.map((o) => ({ ...o, ...change(o) })) });
const tough = (toughnessJPerM: number) => (o: Workcell['objects'][number]) => o.seam ? { seam: { ...o.seam, toughnessJPerM } } : {};

test('the manifest carries a seam and a blade, and refuses ones that name nothing or hold nothing', () => {
  const object = (name: string) => spec.objects.find((o) => o.name === name)!,
    { seam } = object('sealed_case'),
    { blade } = object('seam_cutter');
  expect(seam).toEqual({ parts: ['lid', 'tongue'], line: ['head', 'tail'], cells: 24, reachM: 0.006, minLoadN: 0.5, toughnessJPerM: 1 });
  expect(blade).toEqual({ site: 'edge', radiusM: 0.012 });
  const read = (name: string, change: object) =>
    readWorkcell({ ...spec, objects: spec.objects.map((o) => (o.name === name ? { ...o, ...change } : o)) }, installation);
  const glued = (change: Partial<Record<keyof ObjectSeam, unknown>>) => () => read('sealed_case', { seam: { ...seam, ...change } });
  expect(glued({})).not.toThrow();
  for (const change of [
    { parts: ['lid', 'hinge'] },
    { parts: ['lid', 'lid'] },
    { parts: ['lid'] },
    // The line lies on the first part.
    { parts: ['tongue', 'lid'] },
    { line: ['head', 'middle'] },
    { line: ['head', 'head'] },
    { cells: 0 },
    { cells: 2.5 },
    { cells: 65 },
    { reachM: 0 },
    { minLoadN: -1 },
    { toughnessJPerM: 0 },
  ])
    expect(glued(change)).toThrow('/workcell');
  for (const change of [{ site: 'handle', radiusM: 0.01 }, { site: 'edge', radiusM: 0 }])
    expect(() => read('seam_cutter', { blade: change })).toThrow('/workcell');
});

test('a seam starts closed, so a task cannot start its parts apart', () => {
  expect(() => task([{ ...sealed, joints: { lid: 0.2 } }])).toThrow('/scene/objects/0/joints/lid: A seam starts closed');
  expect(() => task([{ ...sealed, joints: { lid: 0, tongue: 0 } }])).not.toThrow();
});

test('an intact seam holds its sprung parts closed and stays whole on both engines', () => {
  for (const dynamics of [undefined, native]) {
    const { recording, curve } = run([sealed], 1800, dynamics);
    expect(curve.every((r) => r.length === 24 && r.every((v) => v === 0))).toBe(true);
    // The springs pull the parts open with 0.06 and 0.01 N m.
    expect(Math.max(...recording.samples.flatMap((s) => s.objectJoints![0].map(Math.abs)))).toBeLessThan(1e-3);
  }
});

test('a blade drawn along the seam severs its cells in order for good, and the parts then open', () => {
  const [wasm, other] = [undefined, native].map((dynamics) => run([sealed, cutter()], 2400, dynamics));
  for (const { curve, lid, recording } of [wasm, other]) {
    expect(curve[0]).toEqual(whole);
    expect(curve.at(-1)).toEqual(severed);
    expect(curve.every((r, t) => t === 0 || r.every((v, i) => v >= curve[t - 1][i] && v <= 1))).toBe(true);
    const gone = whole.map((_, i) => curve.findIndex((r) => r[i] === 1));
    expect(gone).toEqual([...gone].sort((a, b) => a - b));
    // The last cell holds the lid down. Without it the lid swings up on its spring.
    const open = recording.samples.find((s) => s.objectJoints![0][0] > 0.05)!;
    expect(open.tick).toBeGreaterThan(gone[23]);
    expect(lid).toBeGreaterThan(0.9);
  }
  // The two builds of one engine give the same curve.
  expect(compareRecording(wasm.recording, other.recording, true)).toMatchObject({ matches: true, sameContacts: true });
  expect(Math.max(...wasm.curve.flatMap((r, t) => r.map((v, i) => Math.abs(v - other.curve[t][i]))))).toBeLessThan(1e-7);
}, 60_000);

test('a cell spends the blade’s load over its slip, and a tougher seam holds after one pass', async () => {
  const hard = await altered(tough(4));
  try {
    const { curve, lid } = run([sealed, cutter()], 1400, undefined, hard),
      final = curve.at(-1)!;
    expect(final.every((v) => v > 0.4 && v < 0.8)).toBe(true);
    expect(Math.abs(lid)).toBeLessThan(2e-3);
    // The knife presses with its weight and its spring, 50 N/m from 9.5 mm below where it rides, over the 22 cells
    // it crosses whole. The end cells also take what it does just off the line's ends.
    const loadN = 0.15 * 9.81 + 50 * 0.0095,
      spentJ = final.slice(1, 23).reduce((sum, v) => sum + v * 4 * 0.01, 0);
    expect(Math.abs(spentJ / (loadN * 0.22) - 1)).toBeLessThan(0.05);
  } finally {
    hard.close();
  }
});

test('neither a blunt tool, a blade under too little load nor one that rests on the seam cuts it', async () => {
  const blunt = await altered((o) => (o.blade ? { blade: undefined } : {})),
    light = await altered((o) => (o.seam ? { seam: { ...o.seam, minLoadN: 1000 } } : {}));
  try {
    for (const on of [blunt, light]) expect(run([sealed, cutter()], 1300, undefined, on).curve.at(-1)).toEqual(whole);
  } finally {
    blunt.close();
    light.close();
  }
  // Set 0.1 m back, the carriage meets its stop with the knife on the lid, 6 cm past the seam's middle, and stays:
  // two newtons on a cell severed to a third.
  const { curve } = run([sealed, cutter(-0.1)], 2400);
  expect(curve[1800].slice(0, 17)).toEqual(severed.slice(0, 17));
  expect(curve[1800].slice(19)).toEqual(whole.slice(19));
  expect(curve[1800][18]).toBeGreaterThan(0.2);
  expect(curve[2400][18] - curve[1800][18]).toBeLessThan(1e-3);
  expect(curve[2400][18]).toBeLessThan(0.5);
}, 60_000);

test('a recording keeps the rupture, replays to it and plays it back', () => {
  const { recording } = run([sealed, cutter()], 900),
    saved = JSON.parse(JSON.stringify(recording)),
    source = readRecording(saved, spec, readTrace);
  expect(source.samples[0].objectRupture).toEqual([whole, []]);
  const last = source.samples.at(-1)!.objectRupture![0];
  expect(last.filter((v) => v === 1).length).toBeGreaterThan(10);
  const replay = replayEpisode(world, source);
  replay.advance(900);
  expect(compareRecording(source, replay.recording())).toMatchObject({ matches: true, ruptureError: 0 });
  const playback = new Playback(world, source);
  playback.advance(900);
  expect(playback.measured.objects.map((o) => o.rupture)).toEqual([last, undefined]);
  // A seam neither heals nor goes unrecorded, and another seam's cells are another replay.
  const broken = (rupture: unknown) => () =>
    readRecording({ ...saved, samples: [...saved.samples.slice(0, -1), { ...saved.samples.at(-1), objectRupture: rupture }] }, spec, readTrace);
  for (const rupture of [undefined, [whole, []], [severed.map(() => 1.5), []], [severed.slice(1), []]])
    expect(broken(rupture)).toThrow('/samples');
  // An episode without a seam records none.
  const plain = run([{ name: 'blue_block', positionM: [0.55, 0, 0.55] }], 24);
  expect(plain.curve.at(-1)).toBeUndefined();
  expect(plain.recording.samples.some((s) => 'objectRupture' in s)).toBe(false);
});
