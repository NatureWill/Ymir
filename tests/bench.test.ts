import { afterAll, expect, test } from 'bun:test';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { benchFormat, readBench, reportBench, runBench, type BenchResult, type Timing } from '../src/host/bench';
import { cohortFormat } from '../src/host/e2e';

// The report of a bench, on made-up results: which changes it marks, and what it refuses to compare.
const hash = (n: number) => n.toString(16).padStart(64, '0');
const timed = (...rounds: number[]): Timing => {
  const sorted = [...rounds].sort((a, b) => a - b);
  return { median: sorted[sorted.length >> 1], min: sorted[0], max: sorted.at(-1)!, rounds };
};
const result = (stack: Timing, change: Partial<BenchResult> = {}): BenchResult => ({
  format: benchFormat,
  source: { commit: 'c0ffee', dirty: false },
  host: { platform: 'linux-x64', cpu: 'a cpu', cores: 192, bun: '1.4.4', load1: 1 },
  physics: { id: 'mujoco-wasm', engine: 'mujoco', version: '4.0.1', device: 'cpu' },
  rounds: 3,
  start: { case: 'stack', seconds: timed(2.0, 2.01, 2.02) },
  step: {
    stack: { ticks: 18000, usPerTick: stack, stagesUsPerTick: { control: 20, step: 380, measure: 25, observe: 5 }, episode: hash(1), motion: hash(2) },
  },
  episode: { case: 'stack', seconds: timed(9.7, 9.8, 9.9) },
  ...change,
});
type Row = { scenario: string; case?: string; changePercent?: number; marked?: boolean; spreadPercent: number; base?: number };

test('a report gives each timing as a row with its median, range and spread', () => {
  const report = reportBench(result(timed(428, 430, 436)));
  expect(report.rows.map((r) => (r as Row).scenario)).toEqual(['start', 'step', 'episode']);
  expect(report.rows[1]).toMatchObject({ case: 'stack', unit: 'us/tick', median: 430, min: 428, max: 436, ticks: 18000 });
  expect((report.rows[1] as Row).spreadPercent).toBeCloseTo((436 / 428 - 1) * 100, 9);
  expect('notComparable' in report).toBe(false);
  expect((report.rows[1] as Row).base).toBeUndefined();
});

test('beside a base, a row is marked only when its median moved past the mark and the rounds do not overlap', () => {
  const base = result(timed(428, 430, 436));
  const step = (now: Timing) => reportBench(result(now), base).rows[1] as Row;
  // A tenth slower, every round beyond the base's slowest.
  expect(step(timed(470, 473, 480))).toMatchObject({ base: 430, marked: true });
  expect(step(timed(470, 473, 480)).changePercent).toBeCloseTo(10, 9);
  // As much slower in the median, with one round inside the base's range: one stray round sets the median too.
  expect(step(timed(434, 473, 480)).marked).toBe(false);
  // Apart, by less than a run of the same source moves between two sessions.
  expect(step(timed(437, 440, 441)).marked).toBe(false);
  // Faster is marked as slower is.
  expect(step(timed(380, 385, 390)).marked).toBe(true);
  // One round of each has no range to hold apart.
  const single = reportBench(result(timed(473), { rounds: 1 }), result(timed(430), { rounds: 1 }));
  expect(single.rows[1]).toMatchObject({ marked: false });
  expect(single.warnings![0]).toContain('rounds: 1 and 1');
});

test('results of another host or engine get no change on any row, and a case of other work none on its rows', () => {
  const base = result(timed(428, 430, 436));
  const other = (change: Partial<BenchResult>) => reportBench(result(timed(470, 473, 480), change), base);
  const changes = (report: ReturnType<typeof reportBench>) => report.rows.map((r) => (r as Row).changePercent !== undefined);
  const host = other({ host: { ...base.host, cpu: 'another cpu' } });
  expect(host.notComparable![0]).toContain('host.cpu');
  expect(changes(host)).toEqual([false, false, false]);
  const engine = other({ physics: { ...base.physics, version: '4.0.2' } });
  expect(engine.notComparable![0]).toContain('physics');
  expect(changes(engine)).toEqual([false, false, false]);
  // Files that are not those of a commit are a warning: a change is timed before it is committed.
  const dirty = other({ source: { commit: 'c0ffee', dirty: true } });
  expect(dirty.warnings![0]).toContain('not those of a commit');
  expect(changes(dirty)).toEqual([true, true, true]);
  expect(other({ source: { commit: null, dirty: false } }).warnings![0]).toContain('not those of a commit');
  // A case that moved otherwise at the same task is compared, with a warning to pass the end-to-end check first.
  const drifted = other({ step: { stack: { ...base.step.stack, usPerTick: timed(470, 473, 480), motion: hash(3) } } });
  expect(drifted.warnings![0]).toContain('step stack: the motion differs');
  expect(changes(drifted)).toEqual([true, true, true]);
  // The same case asked to do something else is other work: its step, and the runs of that case, have no change,
  // whatever the clock says.
  const moved = other({ step: { stack: { ...base.step.stack, usPerTick: timed(470, 473, 480), episode: hash(3) } } });
  expect(moved.notComparable).toEqual([
    'step stack: the two results timed different work',
    'start: the two results ran other work, stack and stack',
    'episode: the two results ran other work, stack and stack',
  ]);
  expect(changes(moved)).toEqual([false, false, false]);
  // A case only one of the two timed is named from either side.
  const more = { ...base.step, push: { ...base.step.stack, ticks: 900, motion: hash(4) } };
  expect(reportBench(result(timed(428, 430, 436), { step: more }), base).notComparable).toEqual(['step push: the base did not time it']);
  expect(reportBench(base, result(timed(428, 430, 436), { step: more })).notComparable).toEqual(['step push: only the base timed it']);
  expect(() => readBench({ ...base, start: {} })).toThrow('/result');
  expect(() => readBench({ ...base, source: { commit: 'c0ffee' } })).toThrow('/result');
  expect(() => readBench({ ...base, step: { stack: { ...base.step.stack, episode: undefined } } })).toThrow('/result');
  expect(readBench(JSON.parse(JSON.stringify(base))).step.stack.motion).toBe(hash(2));
});

// One real case through the bench: a block that falls for a second.
const directory = mkdtempSync(join(tmpdir(), 'ymir-bench-test-'));
afterAll(() => rmSync(directory, { recursive: true, force: true }));
test(
  'a bench times the quick episodes of a cohort, and the stages of a tick add up to it',
  async () => {
    const cohort = join(directory, 'cohort.json'),
      drop = join(import.meta.dir, '../examples/drop.json');
    await Bun.write(cohort, JSON.stringify({ format: cohortFormat, tolerance: { lengthM: 0, angleDeg: 0, ticks: 0 }, cases: [{ id: 'drop', task: drop, quick: true, expect: 'settled_after_fall' }] }));
    const bench = await runBench({ cohort, physics: 'mujoco-wasm', rounds: 2, out: join(directory, 'bench') });
    expect(readBench(await Bun.file(join(directory, 'bench/result.json')).json())).toEqual(bench);
    expect(bench).toMatchObject({ rounds: 2, physics: { id: 'mujoco-wasm' }, episode: { case: 'drop' } });
    expect(bench.start).toMatchObject({ case: 'drop' });
    expect(bench.start.seconds.rounds).toHaveLength(2);
    const { ticks, usPerTick, stagesUsPerTick, motion } = bench.step.drop;
    expect(ticks).toBe(600);
    expect(motion).toMatch(/^[0-9a-f]{64}$/);
    // The clock reads between the stages cost little beside a tick.
    const stages = Object.values(stagesUsPerTick).reduce((a, b) => a + b, 0);
    expect(Math.abs(stages / usPerTick.median - 1)).toBeLessThan(0.1);
    // A run of the whole episode pays the start-up a step does not.
    expect(bench.episode.seconds.min).toBeGreaterThan((ticks * usPerTick.min) / 1e6);
    await expect(runBench({ cohort, physics: 'mujoco-wasm', rounds: 0, out: join(directory, 'none') })).rejects.toThrow('/rounds');
    await expect(runBench({ cohort, physics: 'mujoco-wasm', rounds: 1, out: join(directory, 'bench') })).rejects.toThrow('/out');
  },
  120000
);
