import { afterAll, expect, test } from 'bun:test';
import { existsSync, mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { availableParallelism, tmpdir } from 'node:os';
import { join } from 'node:path';
import { interval95, jobsOf, runBatch } from '../src/host/batch';
import { localManifest, localPhysics } from '../src/host/local';
import { largestMotion, motionOf } from '../src/host/motion';
import { policies } from '../src/sim/contract';
import { openEpisode } from '../src/task/open';
import { resolveTask } from '../src/task/task';
import { readTrace } from '../src/policy/remote-policy/recording';
import { compareRecording, readRecording } from '../src/sim/recording';
import pushInput from '../examples/push.json';
import remotePolicyPushInput from '../examples/remote-policy-push.json';
import pushBlock from '../assets/scenes/push-block.json';
// The example tasks register their teachers.
import '../examples';

const directory = mkdtempSync(join(tmpdir(), 'ymir-batch-test-'));
afterAll(() => rmSync(directory, { recursive: true, force: true }));
const cli = join(import.meta.dir, '../src/host/cli.ts');
const example = (name: string) => join(import.meta.dir, '../examples', name);

test('the interval of a rate is the Wilson score interval', () => {
  expect(interval95(0, 0)).toBeUndefined();
  const near = (got: [number, number] | undefined, low: number, high: number) => {
    expect(got![0]).toBeCloseTo(low, 4);
    expect(got![1]).toBeCloseTo(high, 4);
  };
  near(interval95(5, 5), 0.5655, 1);
  near(interval95(0, 5), 0, 0.4345);
  near(interval95(8, 10), 0.4902, 0.9433);
});
test('a batch runs every seed of each task, records it and counts the verdicts', async () => {
  const spec = await localManifest();
  // The push task at two seeds, where the teacher succeeds, and the other push example at a time limit the teacher
  // cannot make.
  const two = join(directory, 'two.json'),
    short = join(directory, 'short.json');
  // The scene inline, so the files in the temporary directory name no scene beside them.
  const push = { ...pushInput, scene: { extends: 'workstation', objects: pushBlock.objects } };
  await Bun.write(two, JSON.stringify({ ...push, episodes: { seeds: [42, 43] } }));
  await Bun.write(short, JSON.stringify({ ...remotePolicyPushInput, scene: push.scene, horizonTicks: 60 }));
  const out = join(directory, 'out');
  const summary = await runBatch([two, short], spec, { out, run: ['--policy', 'teacher'], jobs: 3 });
  expect(summary).toMatchObject({
    run: ['--policy', 'teacher'],
    jobs: 3,
    policy: { id: 'teacher' },
    station: { id: 'nominal' },
    episodes: 3,
    judged: 3,
    errors: 0,
    successes: 2,
    successRate: 2 / 3,
  });
  expect(summary.tasks.map((t) => [t.task, t.horizonTicks, t.successes, t.judged, t.reasons])).toEqual([
    ['push-block', 900, 2, 2, { pushed_on_table: 2 }],
    ['natura-1-push', 60, 0, 1, { not_settled_on_table: 1 }],
  ]);
  expect(summary.tasks[0].results.map((r) => [r.seed, r.success, r.recording])).toEqual([
    [42, true, 'push-block/42.json'],
    [43, true, 'push-block/43.json'],
  ]);
  expect(await Bun.file(join(out, 'summary.json')).json()).toEqual(JSON.parse(JSON.stringify(summary)));
  // A batch's recording is the recording of that seed run alone.
  const world = await localPhysics(spec);
  try {
    const source = await readRecording(await Bun.file(join(out, 'push-block/43.json')).json(), spec, readTrace);
    const task = resolveTask(await Bun.file(two).json(), spec);
    // A run of the default engine grips high where its command names no grip.
    expect(source.gloveGrip?.friction).toEqual([1.8, 0.03, 0.003]);
    const alone = openEpisode(world, task, 43, { policy: policies.teacher, capture: true, gloveGrip: source.gloveGrip });
    alone.advance(900);
    expect(compareRecording(source, alone.recording(), false).matches).toBe(true);
  } finally {
    world.close();
  }
  // The directory is new, the tasks differ, and an episode that cannot run is an error beside the verdicts.
  await expect(runBatch([two], spec, { out, run: [], jobs: 1 })).rejects.toThrow('/out');
  await expect(runBatch([two, two], spec, { out: join(directory, 'twice'), run: [], jobs: 1 })).rejects.toThrow('/tasks');
  const failed = await runBatch([example('drop.json')], spec, {
    out: join(directory, 'failed'),
    run: ['--policy', 'natura-1'],
    jobs: 1,
  });
  expect(failed).toMatchObject({ episodes: 1, judged: 0, errors: 1, successes: 0 });
  expect(failed.successRate).toBeUndefined();
  expect(failed.tasks[0].results[0].error).toContain('Natura-1 requires');
}, 300_000);

test('a batch over several engines runs every episode on each and compares the others with the first', async () => {
  const spec = await localManifest();
  const file = join(directory, 'engines.json');
  const push = { ...pushInput, scene: { extends: 'workstation', objects: pushBlock.objects } };
  await Bun.write(file, JSON.stringify({ ...push, episodes: { seeds: [42, 43] } }));
  const physics = ['mujoco-native', 'mujoco-wasm'];
  const options = { run: ['--policy', 'teacher'], jobs: 4, physics, repeat: 2 };
  const summary = await runBatch([file], spec, { ...options, out: join(directory, 'engines') });
  // The engines are not a setting the runs share: each stands with its own counts.
  expect('physics' in summary).toBe(false);
  expect(summary.engines!.map((engine) => (engine.physics as { id: string }).id)).toEqual(physics);
  const [native, wasm] = summary.tasks[0].engines!;
  expect(native).toMatchObject({ physics: 'mujoco-native', episodes: 2, successes: 2 });
  expect('agreement' in native).toBe(false);
  // MuJoCo repeats itself, so each of its episodes runs once. The two builds push the block alike within millimetres.
  expect(wasm).toMatchObject({ episodes: 2, successes: 2, agreement: { compared: 2, sameVerdict: 2 } });
  expect(wasm.agreement!.largestGaps.pushM).toBeLessThan(0.01);
  expect(summary.tasks[0].results.slice(0, 2).map((r) => [r.seed, r.physics, r.repeat, r.recording])).toEqual([
    [42, 'mujoco-native', undefined, 'push-block/mujoco-native/42.json'],
    [42, 'mujoco-wasm', undefined, 'push-block/mujoco-wasm/42.json'],
  ]);
  const refused = (changed: object, field: string) =>
    expect(runBatch([file], spec, { ...options, out: join(directory, 'refused'), ...changed })).rejects.toThrow(field);
  await refused({ physics: ['mujoco-native', 'mujoco-native'] }, '/physics');
  await refused({ physics: ['bullet'] }, '/physics');
  await refused({ repeat: 0 }, '/repeat');
}, 600_000);

test('a batch with a motion summary lists what each recording shows and the largest of each task', async () => {
  const spec = await localManifest();
  const push = join(directory, 'motion-push.json');
  const scene = { extends: 'workstation', objects: pushBlock.objects };
  await Bun.write(push, JSON.stringify({ ...pushInput, scene, episodes: { seeds: [42, 43] } }));
  const out = join(directory, 'motion');
  // The tasks hold different objects, so the one model changes its scene between their recordings.
  const summary = await runBatch([push, example('stack.json')], spec, {
    out,
    run: ['--policy', 'teacher'],
    jobs: 'auto',
    motionSummary: true,
  });
  expect(summary).toMatchObject({ jobs: Math.min(availableParallelism(), 3), judged: 3, errors: 0 });
  const measured = [];
  for (const { recording } of summary.tasks.flatMap((task) => task.results)) {
    // Each beside a model of its own, as `sim motion` measures it.
    const world = await localPhysics(spec);
    try {
      measured.push(motionOf(world, readRecording(await Bun.file(join(out, recording as string)).json(), spec, readTrace)));
    } finally {
      world.close();
    }
  }
  const largest = (values: number[]) => Math.max(...values);
  const expected = measured.map(({ hands, objects }) => {
    const untouched = objects.filter((o) => !o.robotTouched).map((o) => o.movedM);
    return {
      maxWristSpeedMS: largest(hands.map((hand) => hand.peakSpeedMS)),
      maxWristAccelerationMS2: largest(hands.map((hand) => hand.peakAccelerationMS2)),
      maxFingerSpeedRadS: largest(hands.map((hand) => hand.peakFingerJointSpeedRadS)),
      dropMByObject: Object.fromEntries(objects.filter((o) => o.dropM !== undefined).map((o) => [o.name, o.dropM!])),
      ...(untouched.length && { untouchedMaxMovedM: largest(untouched) }),
    };
  });
  expect(summary.tasks.flatMap((task) => task.results.map((r) => r.motion!))).toEqual(expected);
  const [first, second] = expected;
  expect(first.maxWristSpeedMS).toBeGreaterThan(0.1);
  expect(summary.tasks[0].motion).toMatchObject({
    episodes: 2,
    maxWristSpeedMS: largest([first.maxWristSpeedMS, second.maxWristSpeedMS]),
    maxWristAccelerationMS2: largest([first.maxWristAccelerationMS2, second.maxWristAccelerationMS2]),
    maxFingerSpeedRadS: largest([first.maxFingerSpeedRadS, second.maxFingerSpeedRadS]),
  });
  expect(Object.keys(summary.tasks[1].motion!.maxDropMByObject).length).toBeGreaterThan(0);
  expect((await Bun.file(join(out, 'summary.json')).json()).tasks[1].motion).toEqual(summary.tasks[1].motion);
}, 300_000);
test('the largest motion of several episodes says how many it covers and leaves out what none could tell', () => {
  const motion = { maxWristSpeedMS: 1, maxWristAccelerationMS2: 5, maxFingerSpeedRadS: 2, dropMByObject: {} };
  expect(largestMotion([{}])).toBeUndefined();
  // Neither has the steps of a teacher or an object the robot left alone.
  expect(largestMotion([{ motion }, {}])).toEqual({
    episodes: 1,
    maxWristSpeedMS: 1,
    maxWristAccelerationMS2: 5,
    maxFingerSpeedRadS: 2,
    maxDropMByObject: {},
  });
  expect(
    largestMotion([
      { motion: { ...motion, dropMByObject: { cup: -0.01, lid: 0.02 }, untouchedMaxMovedM: 0.003 }, steps: [{ onTable: ['l_palm'] }, {}] },
      { motion: { ...motion, maxWristSpeedMS: 0.5, dropMByObject: { lid: 0.05 }, untouchedMaxMovedM: 0.001 }, steps: [{}] },
    ])
  ).toMatchObject({
    episodes: 2,
    maxWristSpeedMS: 1,
    maxDropMByObject: { cup: -0.01, lid: 0.05 },
    onTableEpisodes: 1,
    untouchedMaxMovedM: 0.003,
  });
});
test('jobs are a positive number, or auto for the processors of the host up to the episodes', async () => {
  expect(jobsOf('auto', 1)).toBe(1);
  expect(jobsOf('auto', 0)).toBe(1);
  expect(jobsOf('auto', 1e6)).toBe(availableParallelism());
  expect(jobsOf(5, 2)).toBe(5);
  // The command line passes each on, and refuses a wrong one before it makes the directory.
  const out = join(directory, 'jobs');
  for (const jobs of ['0', '-1', '1.5', 'many', '']) {
    const run = Bun.spawnSync([process.execPath, cli, 'batch', example('push.json'), '--out', out, `--jobs=${jobs}`]);
    expect([run.exitCode, JSON.parse(run.stderr.toString()).field]).toEqual([1, '/jobs']);
  }
  expect(existsSync(out)).toBe(false);
}, 60_000);

// Stands in for the command line an episode's process runs, so that gateway backpressure and repeats show cleanly.
const standIn = `
import { existsSync, mkdirSync, rmdirSync } from 'node:fs';
import { join } from 'node:path';
const here = import.meta.dir, args = process.argv, of = (name) => args[args.indexOf(name) + 1];
const id = of('--physics') ?? 'mujoco-wasm';
const refuse = (error) => { console.error(JSON.stringify({ error })); process.exit(1); };
const session = join(here, 'session');
if (existsSync(join(here, 'gateway')))
  try { mkdirSync(session); } catch { refuse('Unexpected status HTTP 429'); }
await Bun.sleep(80);
if (existsSync(session)) rmdirSync(session);
console.log(JSON.stringify({ horizonTicks: 1, physics: { id, repeatable: false }, episodes: [{ success: true }] }));
`;
test('a batch backs off when a model gateway admits one session at a time and repeats unrepeatable runs', async () => {
  const spec = await localManifest();
  const file = join(directory, 'pools.json');
  const scene = { extends: 'workstation', objects: pushBlock.objects };
  await Bun.write(file, JSON.stringify({ ...pushInput, scene, episodes: { seeds: [1, 2, 3] } }));
  const here = join(directory, 'stand-in-0');
  mkdirSync(here);
  await Bun.write(join(here, 'entry.js'), standIn);
  await Bun.write(join(here, 'gateway'), '');
  const summary = await runBatch([file], spec, {
    out: join(here, 'out'),
    run: [],
    entry: join(here, 'entry.js'),
    jobs: 3,
    repeat: 2,
  });
  expect(summary).toMatchObject({ episodes: 6, judged: 6, errors: 0 });
  expect(summary.refused).toBeGreaterThan(0);
}, 120_000);

test('run and batch share stop-on-success seconds, policy defaults and complete-run validation', async () => {
  const invoke = (...args: string[]) => Bun.spawnSync([process.execPath, cli, ...args]);
  const result = (...args: string[]) => {
    const proc = invoke(...args);
    expect(proc.exitCode, proc.stderr.toString()).toBe(0);
    return JSON.parse(proc.stdout.toString());
  };
  const drop = example('drop.json');
  const run = (...args: string[]) => result('run', drop, ...args).episodes[0];
  const first = run('--end-after-success', '0');
  expect(first.success).toBe(true);
  expect(first.tick).toBeLessThan(600);
  expect(run('--end-after-success', '0.011').tick).toBe(first.tick + 7);
  expect(run().tick).toBe(600);
  expect(run('--end-after-success', 'off').tick).toBe(600);
  expect(result('run', example('push.json'), '--policy', 'teacher', '--end-after-success', '0').episodes[0].tick).toBe(900);
  const actions = result('run', example('push.json'), '--actions', example('push.actions.json'), '--end-after-success', '0');
  expect(actions.episodes[0].tick).toBeLessThan(900);
  const teleop = join(directory, 'hold.teleop.json');
  await Bun.write(teleop, JSON.stringify({ format: 'ymir-jog@1', steps: [] }));
  expect(run('--teleop', teleop, '--end-after-success', '0').tick).toBe(first.tick);
  const out = join(directory, 'early');
  const batch = result('batch', drop, '--out', out, '--end-after-success', '0.01');
  expect(batch.tasks[0].results[0].tick).toBe(first.tick + 6);
  const replay = result('replay', join(out, batch.tasks[0].results[0].recording));
  expect(replay.episodes[0].comparison.matches).toBe(true);
  for (const args of [['bad'], [''], ['-0.0001'], ['Infinity'], ['off', '--ticks', '1'], ['0', '--policy', 'natura-1', '--ticks', '1']]) {
    const proc = invoke('run', drop, '--end-after-success=' + args[0], ...args.slice(1));
    expect(proc.exitCode).toBe(1);
    expect(proc.stdout.toString()).toBe('');
    expect(proc.stderr.toString()).toContain('/end-after-success');
  }
}, 120_000);
