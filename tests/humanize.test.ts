import { afterAll, beforeAll, expect, test } from 'bun:test';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { localManifest, localPhysics } from '../src/host/local';
import { smoothWave, warpTime } from '../src/ir/humanize';
import { conform, glide, home, irTeacher, sync, unpress } from '../src/ir/motion';
import { readTrace } from '../src/policy/remote-policy/recording';
import type { Physics } from '../src/physics/mujoco';
import { humanTeacherPolicy, InputError, policies, type Workcell } from '../src/sim/contract';
import { compareRecording, readRecording, type Recording } from '../src/sim/recording';
import { openEpisode, replayEpisode } from '../src/task/open';
import { resolveTask } from '../src/task/task';
import { addTaskTeacher } from '../src/task/teachers';
import { scripted, type ScriptedTeacher } from '../src/task/teachers/script';
import { readTeacherStyle } from '../src/task/teachers/source';
import { Pinch } from '../src/task/teachers/steps';
import push from '../examples/push.json';
import stack from '../examples/stack.json';
import stackThree from '../examples/stack-three.json';
// The example tasks register their teachers.
import '../examples';

let spec: Workcell, world: Physics;
const directory = mkdtempSync(join(tmpdir(), 'ymir-humanize-test-'));
beforeAll(async () => {
  spec = await localManifest();
  world = await localPhysics(spec);
});
afterAll(() => {
  world?.close();
  rmSync(directory, { recursive: true, force: true });
});
function run(input: object, policy: typeof policies.teacher | typeof humanTeacherPolicy, horizonTicks?: number, seed = 42) {
  const episode = openEpisode(world, resolveTask(input, spec), seed, { policy, capture: true, horizonTicks });
  episode.advance(episode.spec.horizonTicks);
  return { episode, recording: episode.recording() };
}
// The arms a run issued targets for.
const arms = ({ issued }: Recording) =>
  ['left', 'right'].filter((side) => issued.some(({ targets }) => `${side}_joint1` in targets));

test('the time warp and the wave are smooth, bounded and fixed at their ends', () => {
  for (const skew of [0, 0.2, 0.38, 0.9]) {
    expect(warpTime(-1, skew)).toBe(0);
    expect(warpTime(0, skew)).toBe(0);
    expect(warpTime(1, skew)).toBe(1);
    expect(warpTime(2, skew)).toBe(1);
    const times = Array.from({ length: 101 }, (_, i) => warpTime(i / 100, skew));
    times.slice(1).forEach((t, i) => expect(t).toBeGreaterThan(times[i]));
    // The hand is ahead of the symmetric bell on the way.
    expect(times[50]).toBeCloseTo(0.5 + skew / 4, 12);
  }
  expect([0, 0.25, 0.5, 0.75, 1].map(smoothWave)).toEqual([-1, 0, 1, 0, -1]);
  for (let phase = -2; phase < 2; phase += 0.01) {
    expect(Math.abs(smoothWave(phase))).toBeLessThanOrEqual(1);
    expect(smoothWave(phase + 1)).toBeCloseTo(smoothWave(phase), 9);
    expect(Math.abs(smoothWave(phase + 0.01) - smoothWave(phase))).toBeLessThan(0.08);
  }
});

test('a run names its style, the environment gives it otherwise, and another value is refused', () => {
  expect(readTeacherStyle(undefined, undefined)).toBe('baseline');
  expect(readTeacherStyle(undefined, '')).toBe('baseline');
  expect(readTeacherStyle(undefined, 'baseline')).toBe('baseline');
  expect(readTeacherStyle(undefined, 'human')).toBe('human');
  expect(readTeacherStyle('baseline', 'human')).toBe('baseline');
  // What the environment holds does not matter to a run that names its style.
  expect(readTeacherStyle('human', 'robot')).toBe('human');
  for (const [option, environment] of [['robot', undefined], ['', 'human'], [undefined, 'robot']])
    expect(() => readTeacherStyle(option, environment)).toThrow(InputError);
});

test('the command line refuses a wrong style and records the one it ran', async () => {
  const cli = async (args: string[], style?: string) => {
    const { YMIR_TEACHER_STYLE: _, ...rest } = process.env;
    const child = Bun.spawn([process.execPath, join(import.meta.dir, '../src/host/cli.ts'), ...args], {
      stdout: 'pipe',
      stderr: 'pipe',
      env: { ...rest, ...(style !== undefined && { YMIR_TEACHER_STYLE: style }) },
    });
    const [out, err, code] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited]);
    return { code, output: JSON.parse((code ? err : out).trim().split('\n').at(-1)!) };
  };
  const file = join(import.meta.dir, '../examples/push.json'),
    teacher = [file, '--policy', 'teacher'],
    out = join(directory, 'refused');
  const [wrong, wrongInBatch, wrongEnvironment, noTeacher, human, inherited, named] = await Promise.all([
    cli(['run', ...teacher, '--teacher-style', 'robot']),
    cli(['batch', ...teacher, '--teacher-style', 'robot', '--out', out]),
    cli(['batch', ...teacher, '--out', out], 'robot'),
    cli(['run', file, '--teacher-style', 'human']),
    cli(['run', ...teacher, '--teacher-style', 'human']),
    cli(['batch', ...teacher, '--out', join(directory, 'inherited')], 'human'),
    cli(['run', ...teacher, '--teacher-style', 'baseline'], 'human'),
  ]);
  for (const refused of [wrong, wrongInBatch, wrongEnvironment, noTeacher])
    expect(refused).toMatchObject({ code: 1, output: { field: '/teacher-style' } });
  expect(await Bun.file(join(out, 'summary.json')).exists()).toBe(false);
  expect(human.output).toMatchObject({ policy: humanTeacherPolicy, episodes: [{ success: true }] });
  expect(inherited.output).toMatchObject({ policy: humanTeacherPolicy, successes: 1 });
  expect(named.output.policy).toEqual(policies.teacher);
}, 60_000);

test('a teacher without the style runs none of it, whatever the environment holds', () => {
  const plain = run(push, policies.teacher),
    before = process.env.YMIR_TEACHER_STYLE;
  process.env.YMIR_TEACHER_STYLE = 'human';
  try {
    expect(run(push, policies.teacher).recording).toEqual(plain.recording);
  } finally {
    if (before === undefined) delete process.env.YMIR_TEACHER_STYLE;
    else process.env.YMIR_TEACHER_STYLE = before;
  }
  expect(plain.recording.policy).toEqual(policies.teacher);
  // The teacher leaves the arm it does not use alone, and gives its last target when it withdraws.
  expect(arms(plain.recording)).toEqual(['left']);
  expect(plain.recording.issued.at(-1)!.tick).toBeLessThan(450);
  expect(arms(run(stack, policies.teacher, 3600).recording)).toEqual(['left']);
}, 60_000);

test('the human style repeats itself, differs from the baseline and completes the examples', () => {
  for (const [input, horizonTicks, reason] of [
    [push, 900, 'pushed_on_table'],
    [stackThree, 7200, 'stacked_at_rest'],
  ] as const) {
    const { recording } = run(input, humanTeacherPolicy, horizonTicks),
      baseline = run(input, policies.teacher, horizonTicks).recording;
    expect(recording.result).toMatchObject({ success: true, reason });
    expect(run(input, humanTeacherPolicy, horizonTicks).recording).toEqual(recording);
    expect(recording.issued).not.toEqual(baseline.issued);
    expect(recording.samples.at(-1)!.joints).not.toEqual(baseline.samples.at(-1)!.joints);
    // The free arm moves too, and no arm joint is asked for more than its speed limit.
    expect(arms(recording)).toEqual(['left', 'right']);
    const last = new Map(spec.joints.map((joint) => [joint.name, { tick: 0, target: joint.home }]));
    for (const { tick, targets } of recording.issued)
      for (const [name, target] of Object.entries(targets)) {
        const joint = spec.joints.find((j) => j.name === name)!,
          from = last.get(name)!;
        if (joint.kind === 'arm' && tick > from.tick)
          expect((Math.abs(target - from.target) * spec.physicsHz) / (tick - from.tick)).toBeLessThan(
            spec.armTracker.velocityRadS[Number(name.at(-1)) - 1]
          );
        last.set(name, { tick, target });
      }
    // The recording names the style and replays.
    const read = readRecording(JSON.parse(JSON.stringify(recording)), spec, readTrace);
    expect(read.policy).toEqual(humanTeacherPolicy);
    const replay = replayEpisode(world, read);
    replay.advance(horizonTicks);
    expect(compareRecording(read, replay.recording()).matches).toBe(true);
  }
}, 120_000);

test('each seed moves in its own way', () => {
  const task = { ...push, episodes: { seeds: [1, 2] } };
  const [one, two] = [1, 2].map((seed) => run(task, humanTeacherPolicy, 900, seed).recording);
  // The scene does not vary with the seed, so the baseline would issue the same targets.
  expect(one.spec.scene).toEqual(two.spec.scene);
  expect(one.issued).not.toEqual(two.issued);
}, 60_000);

test('scripted teachers work in the human style with the steps and with the motion combinators', () => {
  const block = 'blue_block';
  addTaskTeacher(
    'human-steps',
    scripted(function* (stage) {
      const hand = new Pinch(stage, stage.near(block)),
        [x, y] = stage.object(block).pose;
      yield* hand.reach(block);
      if (!(yield* hand.close(block))) return;
      yield* hand.carry(block, [x - 0.1, y, stage.context.tableTopM + 0.002], stage.context.tableTopM + 0.1);
      yield* hand.open(block);
      yield* hand.retract(stage.context.tableTopM + 0.2);
    })
  );
  const steps = run({ ...stack, id: 'human-steps' }, humanTeacherPolicy, 4800),
    controller = steps.episode.controller as ScriptedTeacher;
  expect(controller.steps.map((step) => step.outcome)).toEqual(['done', 'done', 'done', 'done', 'done']);
  expect(controller.steps.every((step) => step.onTable === undefined)).toBe(true);
  expect(controller.phase).toBe('hold');
  const slot = steps.recording.spec.scene.objects.findIndex((o) => o.name === block),
    [first, last] = [steps.recording.samples[0], steps.recording.samples.at(-1)!].map((s) => s.objectPoses[slot]);
  expect(first[0] - last[0]).toBeGreaterThan(0.09);
  // Once the script has ended, the free arm stands still too.
  expect(steps.recording.issued.at(-1)!.tick).toBeLessThan(controller.steps.at(-1)!.to! + 0.5 * spec.physicsHz);

  let ended: number | undefined;
  addTaskTeacher(
    'human-combinators',
    irTeacher(function* (stage) {
      const { left, right } = stage,
        up = (limb: typeof left) => {
          const { center, axes } = limb.frame();
          return { center: [center[0] + 0.05, center[1], center[2] + 0.05] as typeof center, axes };
        };
      yield* glide(stage, left, up(left), { arc: { lead: 0.2, above: 0.03, tail: 0.2, over: 0.03 } });
      yield* glide(stage, left, up(left), { space: 'joint' });
      yield* sync(stage, [left, right].map((limb) => ({ limb, to: up(limb) })));
      const { state } = yield* conform(stage, left, { object: block, timeoutS: 0.4 });
      yield* unpress(stage, left, state);
      yield* home(stage, left);
      yield* home(stage, right, { space: 'joint' });
      ended = stage.tick;
    })
  );
  const { episode, recording } = run({ ...stack, id: 'human-combinators' }, humanTeacherPolicy, 9000);
  expect(ended).toBeGreaterThan(0);
  expect(episode.controller.phase).toBe('hold');
  // Both arms come to rest beside home, not on it.
  const joints = recording.samples.at(-1)!.joints,
    off = spec.joints.flatMap((joint, i) => (joint.kind === 'arm' ? [Math.abs(joints[i] - joint.home)] : []));
  expect(Math.max(...off)).toBeGreaterThan(0.03);
  expect(Math.max(...off)).toBeLessThan(0.25);
}, 60_000);
