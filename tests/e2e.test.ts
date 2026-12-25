import { afterAll, expect, test } from 'bun:test';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  baselineFormat,
  calibrateE2e,
  checkE2e,
  cohortFormat,
  compareE2e,
  judge,
  observe,
  readBaseline,
  readCohort,
  type Baseline,
  type Cohort,
  type Observation,
  type Run,
} from '../src/host/e2e';
import type { Backend } from '../src/physics/backend';

// The judge of the end-to-end check, on made-up observations: what a passing run of the real cohort cannot show is
// that a run short of the reference fails.
const hash = (n: number) => n.toString(16).padStart(64, '0');
const physics: Backend = { id: 'mujoco-wasm', engine: 'mujoco', version: '4.0.1', device: 'cpu' };
const observation = (n: number, reason: string): Observation => ({
  digests: {
    workcell: hash(1),
    episode: hash(10 + n),
    issued: hash(20 + n),
    targets: hash(30 + n),
    motion: hash(40 + n),
    contacts: hash(50 + n),
  },
  result: {
    ...{ task: 'task', seed: 42, tick: 600, success: true, reason, pushM: 0.15, successTick: 2380, robotGeoms: ['l_thumb'] },
    ...{ finalObjectPoses: [[0.5, 0, 0.52, 1, 0, 0, 0]], finalJointsRad: [0.1, -0.2] },
  },
});
// A millimeter, two degrees and a tenth of a second at 600 Hz.
const tolerance = { lengthM: 0.001, angleDeg: 2, ticks: 60 };
const run = (n: number, reason: string): Run => ({ physics, ended: reason, ...observation(n, reason) });
const cohort: Cohort = {
  format: cohortFormat,
  tolerance,
  cases: [
    { id: 'push', task: 'push.json', teacher: true, quick: true, expect: 'pushed_on_table' },
    { id: 'stack', task: 'stack.json', teacher: true, expect: 'stacked_at_rest' },
  ],
};
const observed = () =>
  new Map<string, Run | { error: string }>([
    ['push', run(1, 'pushed_on_table')],
    ['stack', run(2, 'stacked_at_rest')],
  ]);
const baseline = (): Baseline => ({
  format: baselineFormat,
  physics,
  calibrated: { commit: 'c0ffee', dirty: false, date: '2026-12-14' },
  cases: { push: observation(1, 'pushed_on_table'), stack: observation(2, 'stacked_at_rest') },
});

test('a run that is its reference to the last bit passes, in either tier', () => {
  const full = judge(cohort, 'full', baseline(), observed());
  expect(full).toMatchObject({ passed: true, identical: 2, changed: 0 });
  const quick = judge(cohort, 'quick', baseline(), observed());
  expect(quick).toMatchObject({ passed: true, identical: 1 });
  expect(quick.cases.map((c) => c.id)).toEqual(['push']);
});

const moved = (change: object, digests: object = { motion: hash(99) }) => {
  const runs = observed(),
    push = runs.get('push') as Run;
  runs.set('push', { ...push, digests: { ...push.digests, ...digests }, result: { ...push.result, ...change } });
  return judge(cohort, 'full', baseline(), runs);
};
// Half a degree about the vertical axis.
const turned = [0.5, 0, 0.52, Math.cos(Math.PI / 720), 0, 0, Math.sin(Math.PI / 720)];

test('a run within the tolerance passes, and says what differs and how much of the tolerance it used', () => {
  // Every digest but the episode's may differ: the bits of a run are not what is held.
  const drifted = moved(
    { pushM: 0.1504, successTick: 2396, finalObjectPoses: [turned], finalJointsRad: [0.1001, -0.2] },
    { workcell: hash(98), issued: hash(97), motion: hash(99) }
  );
  expect(drifted).toMatchObject({ passed: true, identical: 1, within: 1, changed: 0 });
  expect(drifted.cases[0]).toMatchObject({ verdict: 'within', differs: ['workcell', 'issued', 'motion'], largest: { field: 'pushM' } });
  expect(drifted.cases[0].largest!.delta).toBeCloseTo(0.0004, 12);
  expect(drifted.cases[0].largest!.share).toBeCloseTo(0.4, 9);
  expect('changed' in drifted.cases[0]).toBe(false);
  // A last bit is within any tolerance, and so is another build of the engine that comes to the same.
  expect(moved({ pushM: 0.15 + 2 ** -55 }, {}).cases[0]).toMatchObject({ verdict: 'within' });
  const rebuilt = observed();
  rebuilt.set('stack', { ...run(2, 'stacked_at_rest'), physics: { ...physics, version: '4.0.2' } });
  expect(judge(cohort, 'full', baseline(), rebuilt).cases[1]).toMatchObject({ verdict: 'within', differs: ['physics'] });
});

test('a number beyond the tolerance of its unit fails, with how far it moved', () => {
  const beyond = (change: object, field: string, delta: number) => {
    const verdict = moved(change);
    expect(verdict).toMatchObject({ passed: false, identical: 1, changed: 1 });
    expect(verdict.cases[0]).toMatchObject({ verdict: 'changed', changed: [`result.${field}`] });
    expect(verdict.cases[0].deltas![field]).toBeCloseTo(delta, 9);
  };
  // A length by its meters, a tick by its ticks, a pose by the distance and the turn, joints by their angle.
  beyond({ pushM: 0.165 }, 'pushM', 0.015);
  beyond({ successTick: 2300 }, 'successTick', -80);
  beyond({ finalObjectPoses: [[0.5, 0.0011, 0.52, 1, 0, 0, 0]] }, 'finalObjectPoses.positionM', 0.0011);
  beyond({ finalObjectPoses: [[0.5, 0, 0.52, Math.cos(Math.PI / 120), 0, 0, Math.sin(Math.PI / 120)]] }, 'finalObjectPoses.rotationDeg', 3);
  beyond({ finalJointsRad: [0.1, -0.24] }, 'finalJointsRad', 0.04);
  // Opposite signs of a quaternion are one orientation.
  expect(moved({ finalObjectPoses: [[0.5, 0, 0.52, -1, 0, 0, 0]] }).cases[0].verdict).toBe('within');
  // What has no unit allows nothing: a verdict, the geoms that touched, a count, a tick that was none.
  for (const change of [{ success: false }, { robotGeoms: ['l_index'] }, { seed: 43 }, { successTick: null }])
    expect(moved(change).cases[0]).toMatchObject({ verdict: 'changed', changed: [`result.${Object.keys(change)[0]}`] });
  // A reference of another episode is of another case, however close the numbers.
  expect(moved({}, { episode: hash(96) }).cases[0]).toMatchObject({ verdict: 'changed', changed: ['episode'] });
  // A cohort that allows nothing holds a run to the last bit.
  const exact = judge({ ...cohort, tolerance: { lengthM: 0, angleDeg: 0, ticks: 0 } }, 'quick', baseline(), (() => {
    const runs = observed();
    runs.set('push', { ...run(1, 'pushed_on_table'), result: { ...run(1, 'pushed_on_table').result, pushM: 0.15 + 2 ** -55 } });
    return runs;
  })());
  expect(exact).toMatchObject({ passed: false, changed: 1 });
});

test('what a review constructed to slip through fails, and what it constructed to fail passes', async () => {
  const verdict = (change: object, reference: object = {}) => {
    const held = baseline();
    held.cases.push = { ...held.cases.push, result: { ...held.cases.push.result, ...reference } };
    const runs = observed(),
      push = runs.get('push') as Run;
    runs.set('push', { ...push, result: { ...push.result, ...reference, ...change } });
    return judge(cohort, 'quick', held, runs).cases[0];
  };
  // An object's own joint, a button's travel, is held as its pose is.
  const pressed = { finalObjectJoints: [[], [-0.000327]] };
  expect(verdict({ finalObjectJoints: [[], [-0.0009]] }, pressed).verdict).toBe('within');
  expect(verdict({ finalObjectJoints: [[], [-0.007]] }, pressed)).toMatchObject({ verdict: 'changed', changed: ['result.finalObjectJoints'] });
  expect(verdict({ finalObjectJoints: [[-0.000327], []] }, pressed).verdict).toBe('changed');
  // A quaternion that is not of unit length is still an orientation, and its opposite the same one.
  const quarter = { finalObjectPoses: [[0.5, 0, 0.52, 1, 1, 0, 0]] };
  expect(verdict({}, quarter).verdict).toBe('identical');
  expect(verdict({ finalObjectPoses: [[0.5, 0, 0.52, 1, 0, 0, 0]] }, quarter).deltas!['finalObjectPoses.rotationDeg']).toBeCloseTo(90, 9);
  const s = Math.SQRT1_2;
  const exact = { ...cohort, tolerance: { lengthM: 0, angleDeg: 0, ticks: 0 } };
  const flipped = observed();
  flipped.set('push', { ...run(1, 'pushed_on_table'), result: { ...run(1, 'pushed_on_table').result, finalObjectPoses: [[0.5, 0, 0.52, -s, -s, 0, 0]] } });
  const same = baseline();
  same.cases.push = { ...same.cases.push, result: { ...same.cases.push.result, finalObjectPoses: [[0.5, 0, 0.52, s, s, 0, 0]] } };
  expect(judge(exact, 'quick', same, flipped).cases[0].verdict).toBe('within');
  // A number that is none is no number within anything.
  expect(verdict({ seed: NaN }).verdict).toBe('changed');
  expect(verdict({ finalJointsRad: [3, NaN] })).toMatchObject({ verdict: 'changed', changed: ['result.finalJointsRad'] });
  expect(verdict({ successTick: null }, { successTick: Infinity }).verdict).toBe('changed');
  // A part that went missing or came to be differs, though it holds nothing, and so does a list that became a map.
  expect(verdict({}, { clipped: {} }).verdict).toBe('identical');
  const without = baseline();
  without.cases.push = { ...without.cases.push, result: { ...without.cases.push.result, clipped: {} } };
  expect(judge(cohort, 'quick', without, observed()).cases[0]).toMatchObject({ verdict: 'changed', changed: ['result.clipped'] });
  expect(verdict({ parts: [{ joint: 'j' }, {}] }, { parts: [{ joint: 'j' }] }).changed).toEqual(['result.parts.1']);
  expect(verdict({ parts: { 0: { joint: 'j' } } }, { parts: [{ joint: 'j' }] }).verdict).toBe('changed');
  expect(verdict({ a: { pushM: 10 }, 'a.pushM': 0 }, { a: { pushM: 0 }, 'a.pushM': 0 }).verdict).toBe('changed');
  // A count takes no unit from the statistic it lies under, and a statistic takes that of what it is of.
  expect(verdict({ errorsDeg: { samples: 2 } }, { errorsDeg: { samples: 1 } }).changed).toEqual(['result.errorsDeg.samples']);
  expect(verdict({ errorRad: { p95: 0.01 } }, { errorRad: { p95: 0 } }).verdict).toBe('within');
  expect(verdict({ errorRad: { p95: 0.04 } }, { errorRad: { p95: 0 } }).verdict).toBe('changed');
  // A difference that is the tolerance in decimals is within it.
  expect(verdict({ pushM: 0.151 }).verdict).toBe('within');
  expect(verdict({ pushM: 0.1511 }).verdict).toBe('changed');
  // A changed case gives every number that moved, beyond the tolerance or not.
  expect(Object.keys(verdict({ pushM: 0.165, successTick: 2381 }).deltas!)).toEqual(['pushM', 'successTick']);
  expect(verdict({ pushM: 0.165, successTick: 2381 }).changed).toEqual(['result.pushM']);
  // Fixed actions are what their case was asked to do: other actions are another episode. A teacher's commands are not.
  const recorded = (id: string, target: number) =>
    observe({
      ...{ workcell: 'nominal', spec: {}, policy: { id, version: 1 }, issued: [{ tick: 60, targets: { left_joint1: target } }] },
      ...{ samples: [{ tick: 0, joints: [0], targets: [0], objectPoses: [], objectJoints: [[], [0.001]] }], contacts: [], result: {} },
    } as unknown as Parameters<typeof observe>[0]);
  const [played, other, taught, retaught] = await Promise.all([recorded('actions', 1.5), recorded('actions', 1.65), recorded('teacher', 1.5), recorded('teacher', 1.65)]);
  expect(played.digests.episode).not.toBe(other.digests.episode);
  expect(taught.digests.episode).toBe(retaught.digests.episode);
  expect(taught.digests.issued).not.toBe(retaught.digests.issued);
  expect(played.result).toEqual({ finalJointsRad: [0], finalObjectJoints: [[], [0.001]] });
});

test('a case that did not run, failed to run or ended otherwise than the cohort expects cannot pass', () => {
  const absent = observed();
  absent.delete('stack');
  expect(judge(cohort, 'full', baseline(), absent)).toMatchObject({ passed: false, errors: 1 });
  const failed = observed();
  failed.set('stack', { error: 'Exit 1' });
  expect(judge(cohort, 'full', baseline(), failed).cases[1]).toMatchObject({ verdict: 'error', error: 'Exit 1' });
  // A reference recorded after the case stopped stacking would agree with the run. The cohort's expectation does not.
  const fell = observed(),
    stale = baseline();
  fell.set('stack', run(2, 'not_stacked'));
  stale.cases.stack = observation(2, 'not_stacked');
  expect(judge(cohort, 'full', stale, fell)).toMatchObject({ passed: false, unexpected: 1 });
  // No cases is no evidence.
  expect(judge({ ...cohort, cases: [cohort.cases[1]] }, 'quick', baseline(), observed()).passed).toBe(false);
});

test('a reference that is missing or of other cases cannot pass', () => {
  expect(judge(cohort, 'full', undefined, observed())).toMatchObject({ passed: false, uncalibrated: 2 });
  // A comparison that integrates nothing names no engine, and is held to its reference like any other.
  const bare = observed();
  bare.set('stack', { ended: 'stacked_at_rest', ...observation(2, 'stacked_at_rest') });
  expect(judge(cohort, 'full', baseline(), bare)).toMatchObject({ passed: true, identical: 2 });
  // The quick tier runs one case, and still refuses a reference that does not hold the whole cohort, or holds more.
  const short = baseline();
  delete short.cases.stack;
  expect(judge(cohort, 'quick', short, observed())).toMatchObject({ passed: false, identical: 1 });
  const long = baseline();
  long.cases.removed = observation(3, 'pushed_on_table');
  expect(judge(cohort, 'quick', long, observed()).problems![0]).toContain('left over removed');
});

test('nested results are held number by number to the tolerance of their unit', () => {
  const report = (leftArm: number, joint = 1.2, publications = 548, errorP95 = 0) => ({
    comparison: 'joint-tracking',
    publications,
    absoluteErrorRad: { p95: errorP95 },
    afterWarmup: { components: { leftArm: { simulatedMeasuredP95Deg: leftArm, joints: [{ joint: 'left_joint1', p95Deg: joint }] } } },
  });
  const nested: Cohort = {
    format: cohortFormat,
    tolerance: { lengthM: 0.001, angleDeg: 0.1, ticks: 60 },
    cases: [{ id: 'track', task: 'push.json', expect: 'joint-tracking' }],
  };
  const digests = { episode: hash(7), workcell: hash(1), motion: hash(8) };
  const reference: Baseline = { ...baseline(), cases: { track: { digests, result: report(0.722) } } };
  const ran = (result: Record<string, unknown>, motion = hash(9)) =>
    judge(nested, 'full', reference, new Map<string, Run>([['track', { physics, ended: 'joint-tracking', digests: { ...digests, motion }, result }]]));
  expect(ran(report(0.722), hash(8))).toMatchObject({ passed: true, identical: 1 });
  // 0.03 degrees further is within a tenth of a degree.
  expect(ran(report(0.752)).cases[0]).toMatchObject({ verdict: 'within', differs: ['motion'] });
  // One joint 0.15 degrees further is not, whatever the pooled error says.
  const worse = ran(report(0.722, 1.35));
  expect(worse.cases[0].changed).toEqual(['result.afterWarmup.components.leftArm.joints.0.p95Deg']);
  expect(worse.cases[0].deltas!['afterWarmup.components.leftArm.joints.0.p95Deg']).toBeCloseTo(0.15, 12);
  // An error in radians is held by the same angle, and a count by nothing.
  expect(ran(report(0.722, 1.2, 548, 0.001)).cases[0].verdict).toBe('within');
  expect(ran(report(0.722, 1.2, 548, 0.002)).cases[0].changed).toEqual(['result.absoluteErrorRad.p95']);
  expect(ran(report(0.722, 1.2, 547)).cases[0].changed).toEqual(['result.publications']);
  expect(() => readCohort({ ...cohort, cases: [{ ...cohort.cases[0], task: '' }] })).toThrow('/cohort/cases/0');
  expect(() => readCohort({ ...cohort, cases: [{ ...cohort.cases[0], unknownKey: true }] })).toThrow('/cohort/cases/0');
});

test('cohort and reference files are checked where they enter', () => {
  expect(readCohort(JSON.parse(JSON.stringify(cohort)))).toMatchObject({ tolerance, cases: [{ id: 'push' }, { id: 'stack' }] });
  for (const allowed of [undefined, {}, { ...tolerance, ticks: -1 }, { ...tolerance, speed: 1 }, { lengthM: 0.001, angleDeg: 2 }, { 'angleDeg,lengthM,ticks': 0 }])
    expect(() => readCohort({ ...cohort, tolerance: allowed })).toThrow('/cohort/tolerance');
  const bad = (change: object) => () => readCohort({ ...cohort, cases: [{ ...cohort.cases[0], ...change }, cohort.cases[1]] });
  expect(bad({ id: 'stack' })).toThrow('distinct ids');
  expect(bad({ actions: 'push.actions.json' })).toThrow('/cohort/cases/0');
  expect(bad({ expect: undefined })).toThrow('/cohort/cases/0');
  expect(bad({ timeLimit: 3 })).toThrow('/cohort/cases/0');
  expect(() => readCohort({ format: cohortFormat, tolerance, cases: [] })).toThrow('/cohort');
  expect(readBaseline(JSON.parse(JSON.stringify(baseline()))).cases.push.digests.motion).toBe(hash(41));
  expect(() => readBaseline({ ...baseline(), cases: { push: { ...observation(1, 'x'), digests: { motion: 'short' } } } })).toThrow('/baseline');
  // A reference states the engine build and the source it was calibrated on.
  expect(() => readBaseline({ ...baseline(), calibrated: {} })).toThrow('/baseline');
  expect(() => readBaseline({ ...baseline(), physics: { id: 'mujoco-wasm' } })).toThrow('/baseline');
});

// One real case through the processes a check starts: a block that falls for half a second.
const directory = mkdtempSync(join(tmpdir(), 'ymir-e2e-test-'));
afterAll(() => {
  rmSync(directory, { recursive: true, force: true });
  process.exitCode = 0;
});
test(
  'calibration gives a candidate a check then passes against, and a case that ends otherwise gives none',
  async () => {
    const file = join(directory, 'cohort.json'),
      drop = join(import.meta.dir, '../examples/drop.json');
    const options = { cohort: file, tier: 'quick' as const, physics: ['mujoco-wasm'], jobs: 2 };
    await Bun.write(file, JSON.stringify({ format: cohortFormat, tolerance, cases: [{ id: 'drop', task: drop, quick: true, expect: 'settled_after_fall' }] }));
    const calibration = await calibrateE2e({ ...options, out: join(directory, 'calibration') });
    expect(calibration).toMatchObject({ calibrated: true, engines: [{ cases: 1 }] });
    const references = join(directory, 'calibration/baseline');
    const check = await checkE2e({ ...options, baseline: references, out: join(directory, 'check') });
    expect(check).toMatchObject({ passed: true, engines: [{ identical: 1, physics: { id: 'mujoco-wasm' } }] });
    // Without a reference beside the cohort the same run fails, and the process with it.
    process.exitCode = 0;
    const bare = await checkE2e({ ...options, out: join(directory, 'bare') });
    expect(bare).toMatchObject({ passed: false, engines: [{ uncalibrated: 1 }] });
    expect(process.exitCode).toBe(1);
    const compared = await compareE2e(join(directory, 'calibration/first'), join(directory, 'check'));
    expect(compared.engines[0].cases[0]).toMatchObject({
      id: 'drop',
      identical: true,
      firstDifferenceTick: { issued: null, targets: null, motion: null, contacts: null },
      objectPositionErrorM: 0,
    });
    // A directory without the recordings of an engine or a case says so, or has nothing to compare.
    expect((await compareE2e(join(directory, 'calibration/first'), join(directory, 'bare'))).engines[0].onlyBefore).toEqual([]);
    await expect(compareE2e(join(directory, 'calibration/first'), directory)).rejects.toThrow('no recording of the same case');
    // A task without a success rule reaches no verdict, so it gives no reference whatever the cohort expects of it.
    const unjudged = join(directory, 'unjudged.json');
    const { success: _, ...bare2 } = await Bun.file(drop).json();
    await Bun.write(unjudged, JSON.stringify(bare2));
    await Bun.write(file, JSON.stringify({ format: cohortFormat, tolerance, cases: [{ id: 'drop', task: unjudged, expect: 'undefined' }] }));
    const none = await calibrateE2e({ ...options, out: join(directory, 'unjudged') });
    expect(none.calibrated).toBe(false);
    expect((none.engines[0] as { refused: string[] }).refused[0]).toContain('no verdict');
    await Bun.write(file, JSON.stringify({ format: cohortFormat, tolerance, cases: [{ id: 'drop', task: drop, expect: 'pushed_on_table' }] }));
    const refused = await calibrateE2e({ ...options, out: join(directory, 'refused') });
    expect(refused.calibrated).toBe(false);
    expect((refused.engines[0] as { refused: string[] }).refused[0]).toContain('expected pushed_on_table');
    // An output directory is never written twice, and a tier without a case runs nothing.
    await expect(calibrateE2e({ ...options, out: join(directory, 'refused') })).rejects.toThrow('/out');
    await expect(checkE2e({ ...options, out: join(directory, 'empty') })).rejects.toThrow('/tier');
    expect(existsSync(join(directory, 'empty'))).toBe(false);
  },
  120000
);
