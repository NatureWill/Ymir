import { mkdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { defaultBackend, hostBackends, type Backend } from '../physics/backend';
import { readTrace } from '../policy/natura-1/recording';
import { canonical, fingerprint, InputError, isObject } from '../sim/contract';
import { compareRecording, readRecording, recordingFormat, type Recording } from '../sim/recording';
import { localReplayManifest, root, saveNew } from './local';

export const cohortFormat = 'ymir-e2e-cohort@1';
export const baselineFormat = 'ymir-e2e-baseline@1';

// One case of the cohort: an episode, which is a task at one seed and what drives the robot through it.
export interface Case {
  id: string;
  // The task file, from the cohort's directory.
  task: string;
  // One of the task's seeds. A task of one seed needs none.
  seed?: number;
  // The task's teacher drives the robot from what it measures, so a change anywhere in the loop shows.
  teacher?: true;
  // A file of joint actions, from the cohort's directory, drives it instead. The commands then stay as they are
  // whatever the robot measures, so a change in the motion comes from the drivers or the engine. Without either the
  // robot holds still.
  actions?: string;
  // The object libraries the run adds to the installation's.
  libraries?: string[];
  // The case also runs in the quick tier.
  quick?: true;
  // The reason the episode must end with. A case that no longer ends so no longer exercises what it is for,
  // whatever its reference says.
  expect: string;
}
// How far a run may lie from its reference and still be the same for the purpose of the check. Runs repeat
// themselves to the last bit, and a change of no physical meaning still moves a grasped block by a quarter of a
// millimeter and a success by sixteen ticks. A cohort states what it allows.
export interface Tolerance {
  // Positions and distances, in meters.
  lengthM: number;
  // Orientations, joint angles and tracking errors, in degrees.
  angleDeg: number;
  // The ticks at which things happen.
  ticks: number;
}
export interface Cohort {
  format: typeof cohortFormat;
  tolerance: Tolerance;
  cases: Case[];
}
// What one run of a case came to, as a reference keeps it and a check compares it.
export interface Observation {
  // SHA-256 digests, in the order a change passes through a run: the workcell manifest the world was built from;
  // what the episode was asked to do, its spec, success rule and policy; the targets the drivers admitted; the
  // targets the executors held at each sample; the measured joints and object poses at each sample; and the contact
  // timeline. The first that differs points to where a change entered.
  digests: Record<string, string>;
  result: Record<string, unknown>;
}
// A run names the engine build that integrated it, which a reference states once for all its cases. A comparison
// that integrates nothing names none. `ended` is what the cohort's expectation is held to.
export type Run = Observation & { physics?: Backend; ended: string };
// One engine's reference: every case of the cohort as the commit named here ran it.
export interface Baseline {
  format: typeof baselineFormat;
  physics: Backend;
  calibrated: { commit: string | null; dirty: boolean; date: string };
  cases: Record<string, Observation>;
}
// `identical` is a run that is its reference to the last bit, `within` one that differs by no more than the cohort
// allows. Both pass.
export type Verdict = 'identical' | 'within' | 'changed' | 'unexpected' | 'uncalibrated' | 'error';
export interface Judged {
  id: string;
  verdict: Verdict;
  // Of a changed case: what lies beyond the tolerance or differs where nothing is allowed, and for every number that
  // moved, beyond it or not, the run's value less the reference's.
  changed?: string[];
  deltas?: Record<string, number>;
  // Of a case within the tolerance: the digests that differ, in the order a change passes through a run, and the
  // number that used the largest share of what is allowed.
  differs?: string[];
  largest?: { field: string; delta: number; share: number };
  reason?: string;
  error?: string;
}

const sha256 = (value: unknown): value is string => typeof value === 'string' && /^[0-9a-f]{64}$/.test(value);
export function readCohort(input: unknown): Cohort {
  if (!isObject(input) || input.format !== cohortFormat || !Array.isArray(input.cases) || !input.cases.length)
    throw new InputError('/cohort', `Expected a ${cohortFormat} file with cases`);
  const allowed = input.tolerance;
  const units = ['lengthM', 'angleDeg', 'ticks'];
  if (
    !isObject(allowed) ||
    Object.keys(allowed).length !== units.length ||
    !units.every((unit) => typeof allowed[unit] === 'number' && Number.isFinite(allowed[unit]) && allowed[unit] >= 0)
  )
    throw new InputError('/cohort/tolerance', 'Expected lengthM, angleDeg and ticks, each zero or more');
  input.cases.forEach((entry: unknown, n: number) => {
    const at = `/cohort/cases/${n}`;
    if (
      !isObject(entry) ||
      !text(entry.id) ||
      !/^[a-z0-9][a-z0-9-]*$/.test(entry.id as string) ||
      !text(entry.task) ||
      !text(entry.expect) ||
      (entry.seed !== undefined && !(Number.isSafeInteger(entry.seed) && (entry.seed as number) >= 0)) ||
      (entry.teacher !== undefined && entry.teacher !== true) ||
      (entry.actions !== undefined && !text(entry.actions)) ||
      (entry.teacher && entry.actions !== undefined) ||
      (entry.quick !== undefined && entry.quick !== true) ||
      (entry.libraries !== undefined && !(Array.isArray(entry.libraries) && entry.libraries.every(text))) ||
      Object.keys(entry).some(
        (key) => !['id', 'task', 'seed', 'teacher', 'actions', 'libraries', 'quick', 'expect'].includes(key)
      )
    )
      throw new InputError(at, 'Expected an id, a task, what it ends with, and a teacher or actions at most');
  });
  const cohort = input as unknown as Cohort;
  if (new Set(cohort.cases.map((c) => c.id)).size !== cohort.cases.length)
    throw new InputError('/cohort/cases', 'Expected cases of distinct ids');
  return cohort;
}
const text = (value: unknown): value is string => typeof value === 'string' && value.length > 0;
// The engine build a run or a reference names.
function readPhysics(value: unknown): Backend | undefined {
  return isObject(value) &&
    [value.id, value.engine, value.version, value.device].every(text) &&
    (value.platform === undefined || text(value.platform)) &&
    (value.repeatable === undefined || typeof value.repeatable === 'boolean')
    ? (value as unknown as Backend)
    : undefined;
}
export function readBaseline(input: unknown): Baseline {
  const hash = (value: unknown) => typeof value === 'string' && /^[0-9a-f]{64}$/.test(value);
  if (
    !isObject(input) ||
    input.format !== baselineFormat ||
    !readPhysics(input.physics) ||
    !isObject(input.calibrated) ||
    !(input.calibrated.commit === null || text(input.calibrated.commit)) ||
    typeof input.calibrated.dirty !== 'boolean' ||
    !text(input.calibrated.date) ||
    !isObject(input.cases) ||
    Object.values(input.cases).some(
      (c) =>
        !isObject(c) ||
        !isObject(c.digests) ||
        !Object.keys(c.digests).length ||
        !Object.values(c.digests).every(hash) ||
        !isObject(c.result)
    )
  )
    throw new InputError('/baseline', `Expected a ${baselineFormat} file with its engine, its source and its cases`);
  return input as unknown as Baseline;
}

// What a recording comes to for a comparison to the last bit.
export async function observe(recording: Recording): Promise<Observation> {
  const { workcell, spec, goal, policy, issued, samples, contacts, result } = recording;
  const parts = {
    workcell,
    // Fixed actions are what their case was asked to do, as its task is. A teacher's commands are what it did.
    episode: { spec, goal: goal ?? null, policy, ...(policy.id === 'actions' && { actions: issued }) },
    issued,
    targets: samples.map((s) => s.targets),
    motion: samples.map((s) => [s.tick, s.joints, s.objectPoses, s.objectJoints ?? null, ...(s.objectRupture ? [s.objectRupture] : [])]),
    contacts,
  };
  const digests = await Promise.all(Object.values(parts).map(fingerprint));
  // The result with where the robot and the objects' own joints ended: with the objects' final poses, where
  // everything stands at the last tick.
  const last = samples.at(-1)!;
  return {
    digests: Object.fromEntries(Object.keys(parts).map((key, i) => [key, digests[i]])),
    result: {
      ...result,
      finalJointsRad: last.joints,
      ...(last.objectJoints && { finalObjectJoints: last.objectJoints }),
      // How many cells of each object's seam gave way, a count.
      ...(last.objectRupture && { finalSeveredCells: last.objectRupture.map((r) => r.filter((v) => v === 1).length) }),
    },
  };
}
// Every value of a result under its path, so two results are compared number by number. A list of numbers is one
// value.
// Every value of a nested result by its path. A list of numbers or names is one value, and so is an empty object or
// list, so a part that went missing differs.
type Path = (string | number)[];
function leaves(value: unknown, path: Path = [], out = new Map<string, { path: Path; value: unknown }>()) {
  const entries: [string | number, unknown][] | undefined =
    Array.isArray(value) && value.some(isObject)
      ? value.map((v, i) => [i, v])
      : isObject(value) && Object.keys(value).length
        ? Object.entries(value)
        : undefined;
  if (entries) for (const [key, inner] of entries) leaves(inner, [...path, key], out);
  else out.set(JSON.stringify(path), { path, value });
  return out;
}
// The digests that say which case a reference is of. Where one differs the reference is of another episode or
// another recording, and no tolerance applies.
const identity = ['episode', 'recording'];
// What a number of a result measures, by the unit its name ends with, as the names of the repository do: `pushM`,
// `simulatedMeasuredP95Deg`, `successTick`. A statistic takes the unit of what it is of, as `absoluteErrorRad.p95`.
// A number without a unit, as a count, allows nothing.
function allowance(path: Path, tolerance: Tolerance) {
  const names = path.filter((key) => typeof key === 'string'),
    last = names.at(-1) ?? '',
    name = ['median', 'p95', 'max'].includes(last) ? (names.at(-2) ?? '') : last;
  if (/Deg$/.test(name)) return tolerance.angleDeg;
  if (/Rad$/.test(name)) return (tolerance.angleDeg * Math.PI) / 180;
  if (/Ticks?$/.test(name)) return tolerance.ticks;
  if (/[a-z0-9]M$/.test(name)) return tolerance.lengthM;
  return 0;
}
const numbers = (value: unknown): value is number[] => Array.isArray(value) && value.every((v) => typeof v === 'number');
const lists = (value: unknown, length?: number): value is number[][] =>
  Array.isArray(value) && value.every((v) => numbers(v) && (length === undefined || v.length === length));
// The angle in degrees between two orientations given as quaternions of any length and either sign.
function turn(p: number[], q: number[]) {
  const a = Math.hypot(...p),
    b = Math.hypot(...q),
    sign = p.reduce((sum, v, i) => sum + v * q[i], 0) < 0 ? -1 : 1;
  const apart = Math.hypot(...p.map((v, i) => v / a - (sign * q[i]) / b)),
    along = Math.hypot(...p.map((v, i) => v / a + (sign * q[i]) / b));
  return (4 * Math.atan2(apart, along) * 180) / Math.PI;
}
// A share of the allowance above this is beyond it: a difference that is the allowance in decimals, as 0.151 from
// 0.15 within a millimeter, is not.
const whole = 1 + 1e-9;
// How far a run's result lies from a reference's: every number that differs with the share of its allowance it uses,
// and what differs where nothing can be allowed. A pose is held by the distance of its position and the angle of its
// turn. An object's own joints are held by the smaller of the two allowances, a slide being in meters and a hinge in
// radians.
export function difference(reference: Record<string, unknown>, run: Record<string, unknown>, tolerance: Tolerance) {
  const deltas: { field: string; delta: number; share: number }[] = [],
    unequal: string[] = [];
  const then = leaves(reference),
    now = leaves(run);
  for (const key of new Set([...then.keys(), ...now.keys()])) {
    const a = then.get(key)?.value,
      b = now.get(key)?.value,
      path = (then.get(key) ?? now.get(key))!.path,
      field = path.join('.');
    const add = (name: string, delta: number, allowed: number) =>
      Number.isFinite(delta) ? deltas.push({ field: name, delta, share: delta === 0 ? 0 : Math.abs(delta) / allowed }) : unequal.push(name);
    const finite = [a, b].flat(2).every((v) => typeof v !== 'number' || Number.isFinite(v));
    if (!then.has(key) || !now.has(key) || !finite) unequal.push(field);
    else if (canonical(a) === canonical(b)) continue;
    else if (field === 'finalObjectPoses' && lists(a, 7) && lists(b, 7) && a.length === b.length) {
      add(`${field}.positionM`, Math.max(...a.map((p, i) => Math.hypot(p[0] - b[i][0], p[1] - b[i][1], p[2] - b[i][2]))), tolerance.lengthM);
      add(`${field}.rotationDeg`, Math.max(...a.map((p, i) => turn(p.slice(3), b[i].slice(3)))), tolerance.angleDeg);
    } else if (field === 'finalObjectJoints' && lists(a) && lists(b) && canonical(a.map((q) => q.length)) === canonical(b.map((q) => q.length)))
      add(
        field,
        Math.max(...a.flatMap((q, i) => q.map((v, j) => Math.abs(b[i][j] - v)))),
        Math.min(tolerance.lengthM, (tolerance.angleDeg * Math.PI) / 180)
      );
    else if (typeof a === 'number' && typeof b === 'number') add(field, b - a, allowance(path, tolerance));
    else if (numbers(a) && numbers(b) && a.length === b.length)
      add(field, Math.max(...a.map((v, i) => Math.abs(b[i] - v))), allowance(path, tolerance));
    else unequal.push(field);
  }
  return { deltas, unequal, beyond: deltas.filter((d) => !(d.share <= whole)) };
}
// A check passes when every case of the tier ran, ended as the cohort expects and came to what the reference holds,
// within the cohort's tolerance. Anything short of that fails: a case that did not run, an engine without a
// reference, a reference of other cases. A change beyond the tolerance that is meant is then shown with its
// evidence and calibrated into a new reference; the check itself takes no side on whether a change is for the
// better.
export function judge(
  cohort: Cohort,
  tier: 'quick' | 'full',
  baseline: Baseline | undefined,
  observed: ReadonlyMap<string, Run | { error: string }>
) {
  const problems: string[] = [];
  if (!baseline) problems.push('This engine has no reference. Calibrate one on the base commit');
  else {
    const ids = cohort.cases.map((c) => c.id),
      missing = ids.filter((id) => !Object.hasOwn(baseline.cases, id)),
      extra = Object.keys(baseline.cases).filter((id) => !ids.includes(id));
    if (missing.length || extra.length)
      problems.push(
        `The reference holds other cases than the cohort: missing ${missing.join(', ') || 'none'}, left over ${extra.join(', ') || 'none'}`
      );
  }
  const cases = cohort.cases
    .filter((c) => tier === 'full' || c.quick)
    .map((c): Judged => {
      const run = observed.get(c.id);
      if (!run) return { id: c.id, verdict: 'error', error: 'The case did not run' };
      if ('error' in run) return { id: c.id, verdict: 'error', error: run.error };
      const reason = run.ended;
      if (reason !== c.expect) return { id: c.id, verdict: 'unexpected', reason };
      const reference = baseline && Object.hasOwn(baseline.cases, c.id) ? baseline.cases[c.id] : undefined;
      if (!baseline || !reference) return { id: c.id, verdict: 'uncalibrated', reason };
      const differs: string[] = !run.physics || canonical(run.physics) === canonical(baseline.physics) ? [] : ['physics'];
      for (const key of new Set([...Object.keys(reference.digests), ...Object.keys(run.digests)]))
        if (run.digests[key] !== reference.digests[key]) differs.push(key);
      const { deltas, unequal, beyond } = difference(reference.result, run.result, cohort.tolerance);
      if (!differs.length && !deltas.length && !unequal.length) return { id: c.id, verdict: 'identical', reason };
      const changed = [...differs.filter((key) => identity.includes(key)), ...[...beyond.map((d) => d.field), ...unequal].map((key) => `result.${key}`)];
      if (changed.length)
        return {
          id: c.id,
          verdict: 'changed',
          changed,
          ...(deltas.length && { deltas: Object.fromEntries(deltas.map((d) => [d.field, d.delta])) }),
          reason,
        };
      const largest = deltas.reduce<(typeof deltas)[number] | undefined>((a, b) => (a && a.share >= b.share ? a : b), undefined);
      return { id: c.id, verdict: 'within', ...(differs.length && { differs }), ...(largest && { largest }), reason };
    });
  const count = (verdict: Verdict) => cases.filter((c) => c.verdict === verdict).length;
  return {
    passed: !problems.length && cases.length > 0 && cases.every((c) => c.verdict === 'identical' || c.verdict === 'within'),
    ...(problems.length && { problems }),
    identical: count('identical'),
    within: count('within'),
    changed: count('changed'),
    unexpected: count('unexpected'),
    uncalibrated: count('uncalibrated'),
    errors: count('error'),
    cases,
  };
}

export interface E2eOptions {
  cohort: string;
  // The directory of the references, one file per engine. Beside the cohort unless given.
  baseline?: string;
  tier: 'quick' | 'full';
  physics: string[];
  jobs: number;
  // A new directory for the recordings and the summary.
  out: string;
  // The script each episode's process runs: the command line of the program that embeds the simulator, with its
  // rules and teachers, or the simulator's own.
  entry?: string;
}
// The commit the working directory stands at, and whether its files differ from it. A reference names both, and a
// check reports both, so a result is tied to the source that gave it.
export function source() {
  const git = (...args: string[]) => {
    const run = Bun.spawnSync(['git', ...args], { stdout: 'pipe', stderr: 'ignore' });
    return run.exitCode === 0 ? run.stdout.toString().trim() : undefined;
  };
  const commit = git('rev-parse', 'HEAD');
  return { commit: commit ?? null, dirty: commit === undefined ? false : git('status', '--porcelain') !== '' };
}
async function plan(options: E2eOptions) {
  const { physics, jobs, tier } = options;
  if (tier !== 'quick' && tier !== 'full') throw new InputError('/tier', 'Choose quick or full');
  if (!Number.isSafeInteger(jobs) || jobs < 1) throw new InputError('/jobs', 'Expected a positive number of jobs');
  if (
    !physics.length ||
    new Set(physics).size !== physics.length ||
    physics.some((engine) => engine !== defaultBackend && !(hostBackends as readonly string[]).includes(engine))
  )
    throw new InputError('/physics', `Choose distinct engines of ${[defaultBackend, ...hostBackends].join(', ')}`);
  const file = Bun.file(options.cohort);
  if (!(await file.exists())) throw new InputError('/cohort', `No cohort at ${options.cohort}`);
  return { cohort: readCohort(await file.json()), directory: dirname(resolve(options.cohort)) };
}
// The last line of JSON a process of the host printed.
function lastLine(text: string) {
  try {
    return JSON.parse(text.trim().split('\n').at(-1) ?? '') as Record<string, unknown>;
  } catch {
    return undefined;
  }
}
// One process of the host, with what it printed.
export async function host(options: Pick<E2eOptions, 'entry'>, args: string[], env: Record<string, string> = {}) {
  const child = Bun.spawn([process.execPath, options.entry ?? resolve(root, 'src/host/cli.ts'), ...args], {
    stdout: 'pipe',
    stderr: 'pipe',
    env: { ...process.env, ...env },
  });
  const [output, diagnostic, code] = await Promise.all([
    new Response(child.stdout).text(),
    new Response(child.stderr).text(),
    child.exited,
  ]);
  const printed = code === 0 ? lastLine(output) : undefined;
  return printed ?? { error: String(lastLine(diagnostic)?.error ?? (diagnostic.trim().split('\n').at(-1) || `Exit ${code}`)) };
}
// An episode as `run` runs it, read from its recording. A run that does not name the engine it was asked for, or
// reaches no verdict, is an error of its case: what a child prints is checked here, where it enters.
async function runEpisode(entry: Case, engine: string, directory: string, recording: string, options: E2eOptions): Promise<Run | { error: string }> {
  const run = await host(
    options,
    [
      ...['run', resolve(directory, entry.task!)],
      // The references are the baseline teacher's, whatever style the environment names.
      ...(entry.teacher ? ['--policy', 'teacher', '--teacher-style', 'baseline'] : []),
      ...(entry.actions ? ['--actions', resolve(directory, entry.actions)] : []),
      ...(entry.seed === undefined ? [] : ['--seed', String(entry.seed)]),
      // The engines are compared on the package's friction: only the default one applies a glove grip, and has the
      // high one where a run names none.
      ...['--physics', engine, '--glove-grip', 'off', '--record', recording],
    ],
    entry.libraries && { YMIR_LIBRARIES: entry.libraries.join(':') }
  );
  if (typeof run.error === 'string') return { error: run.error };
  const physics = readPhysics(run.physics);
  if (physics?.id !== engine) return { error: `The run names the engine ${canonical(run.physics)}, not ${engine}` };
  const input: unknown = await Bun.file(recording).json();
  const read = readRecording(input, await localReplayManifest(input), readTrace);
  // A recording names its engine unless that is the default.
  if ((read.physics?.id ?? defaultBackend) !== engine) return { error: `The recording names another engine than ${engine}` };
  if (typeof read.result.success !== 'boolean' || typeof read.result.reason !== 'string')
    return { error: 'The run reached no verdict. A case needs a task with a success rule' };
  return { physics, ended: read.result.reason, ...(await observe(read)) };
}
// Runs each case on each engine, one process per case, so that none depends on another.
async function runCases(cases: Case[], directory: string, out: string, options: E2eOptions) {
  const queue = options.physics.flatMap((engine) => cases.map((entry) => ({ engine, entry })));
  const observed = new Map(options.physics.map((engine) => [engine, new Map<string, Run | { error: string }>()])),
    wallSeconds: Record<string, number> = {};
  const worker = async () => {
    for (let job = queue.shift(); job; job = queue.shift()) {
      const { engine, entry } = job,
        file = join(out, engine, `${entry.id}.json`),
        started = performance.now();
      const run = await runEpisode(entry, engine, directory, file, options);
      wallSeconds[`${engine}/${entry.id}`] = Math.round((performance.now() - started) / 100) / 10;
      observed.get(engine)!.set(entry.id, run);
    }
  };
  await Promise.all(Array.from({ length: Math.min(options.jobs, queue.length) }, worker));
  return { observed, wallSeconds };
}
export function newDirectory(out: string) {
  try {
    mkdirSync(out, { recursive: false });
  } catch {
    throw new InputError('/out', 'Expected a new directory');
  }
}
const baselineFile = (directory: string, engine: string) => join(directory, `${engine}.json`);

// The engine build the runs of one engine name, when they name one.
function buildOf(runs: ReadonlyMap<string, Run | { error: string }>) {
  const builds = new Map(
    [...runs.values()].flatMap((run) => ('error' in run || !run.physics ? [] : [[canonical(run.physics), run.physics] as const]))
  );
  return builds.size === 1 ? [...builds.values()][0] : undefined;
}
// Runs the tier's cases and judges each engine against its reference. The process fails unless every engine passes.
export async function checkE2e(options: E2eOptions) {
  const { cohort, directory } = await plan(options),
    baselines = resolve(options.baseline ?? join(directory, 'baseline'));
  const cases = cohort.cases.filter((c) => options.tier === 'full' || c.quick);
  if (!cases.length) throw new InputError('/tier', 'The cohort has no case of this tier');
  newDirectory(options.out);
  const { observed, wallSeconds } = await runCases(cases, directory, options.out, options);
  const judged = await Promise.all(
    options.physics.map(async (engine) => {
      const file = Bun.file(baselineFile(baselines, engine));
      const baseline = (await file.exists()) ? readBaseline(await file.json()) : undefined;
      return {
        physics: buildOf(observed.get(engine)!) ?? { id: engine },
        ...(baseline && { calibrated: baseline.calibrated }),
        ...judge(cohort, options.tier, baseline, observed.get(engine)!),
      };
    })
  );
  const summary = {
    check: 'e2e',
    tier: options.tier,
    tolerance: cohort.tolerance,
    cohort: resolve(options.cohort),
    baseline: baselines,
    source: source(),
    passed: judged.every((engine) => engine.passed),
    engines: judged,
    wallSeconds,
    out: resolve(options.out),
  };
  await saveNew(join(options.out, 'summary.json'), JSON.stringify(summary, null, 2) + '\n');
  if (!summary.passed) process.exitCode = 1;
  return summary;
}

// Runs every case of the cohort twice in fresh processes and writes each engine's candidate reference, the first of
// the two, under the output directory. An engine whose two runs differ by more than the tolerance, whose cases name
// more than one engine build, or with a case that does not end as the cohort expects, gives no candidate. The tracked reference changes only when someone
// copies the candidate over it.
export async function calibrateE2e(options: E2eOptions) {
  const { cohort, directory } = await plan(options);
  newDirectory(options.out);
  const runs = [];
  for (const name of ['first', 'second']) runs.push(await runCases(cohort.cases, directory, join(options.out, name), options));
  const [first, second] = runs,
    made = source(),
    engines = [];
  for (const engine of options.physics) {
    const refused: string[] = [];
    const cases: Record<string, Observation> = {};
    for (const c of cohort.cases) {
      const a = first.observed.get(engine)!.get(c.id),
        b = second.observed.get(engine)!.get(c.id);
      if (!a || !b || 'error' in a || 'error' in b)
        refused.push(`${c.id}: ${[a, b].map((run) => (run && 'error' in run ? run.error : '')).filter(Boolean).join('; ') || 'did not run'}`);
      else if (
        canonical(a.physics) !== canonical(b.physics) ||
        identity.some((key) => a.digests[key] !== b.digests[key]) ||
        ((d) => d.unequal.length || d.beyond.length)(difference(a.result, b.result, cohort.tolerance))
      )
        refused.push(`${c.id}: two runs of the same source differ by more than the tolerance`);
      else if (a.ended !== c.expect) refused.push(`${c.id}: ended ${a.ended}, expected ${c.expect}`);
      else cases[c.id] = { digests: a.digests, result: a.result };
    }
    const physics = buildOf(first.observed.get(engine)!);
    if (!physics && !refused.length) refused.push('The cases name no engine build, or more than one');
    const candidate = join(options.out, 'baseline', `${engine}.json`);
    if (physics && !refused.length) {
      const baseline: Baseline = {
        format: baselineFormat,
        physics,
        calibrated: { ...made, date: new Date().toISOString().slice(0, 10) },
        cases,
      };
      await saveNew(candidate, JSON.stringify(baseline, null, 2) + '\n');
    }
    engines.push({
      physics: physics ?? { id: engine },
      cases: cohort.cases.length,
      ...(refused.length ? { refused } : { candidate: resolve(candidate) }),
    });
  }
  const summary = {
    calibration: 'e2e',
    cohort: resolve(options.cohort),
    source: made,
    calibrated: engines.every((engine) => 'candidate' in engine),
    engines,
    out: resolve(options.out),
  };
  await saveNew(join(options.out, 'summary.json'), JSON.stringify(summary, null, 2) + '\n');
  if (!summary.calibrated) process.exitCode = 1;
  return summary;
}

// The first tick at which two lists of ticked entries differ, or null where they agree.
function firstDifference<T extends { tick: number }>(a: T[], b: T[]) {
  for (let i = 0; i < Math.max(a.length, b.length); i++)
    if (canonical(a[i]) !== canonical(b[i])) return Math.min(a[i]?.tick ?? Infinity, b[i]?.tick ?? Infinity);
  return null;
}
// How far the recordings of two checks part, case by case: the evidence beside a change that is meant. It reads the
// two output directories and runs nothing. An engine or a case that only one of them holds is listed, not compared.
export async function compareE2e(before: string, after: string) {
  const names = (directory: string, engine: string) => {
    try {
      return Array.from(new Bun.Glob('*.json').scanSync({ cwd: join(directory, engine) })).sort();
    } catch {
      return [];
    }
  };
  const engines = [];
  for (const engine of [defaultBackend, ...hostBackends]) {
    const [ours, theirs] = [names(before, engine), names(after, engine)];
    if (!ours.length && !theirs.length) continue;
    const id = (name: string) => name.replace(/\.json$/, '');
    const cases = [];
    for (const name of ours.filter((n) => theirs.includes(n))) {
      const load = (directory: string): Promise<unknown> => Bun.file(join(directory, engine, name)).json();
      const inputs = [await load(before), await load(after)];
      // A hardware case leaves its report where an episode leaves its recording. The check's own differences are
      // its comparison.
      if (inputs.some((input) => !isObject(input) || input.format !== recordingFormat)) {
        cases.push({ id: id(name), comparable: false, reason: 'Not the recording of an episode' });
        continue;
      }
      const read = async (input: unknown) => readRecording(input, await localReplayManifest(input), readTrace);
      const [a, b] = [await read(inputs[0]), await read(inputs[1])];
      if (canonical([a.spec, a.goal, a.policy]) !== canonical([b.spec, b.goal, b.policy]) || a.samples.length !== b.samples.length) {
        cases.push({ id: id(name), comparable: false, reason: 'The two ran other episodes' });
        continue;
      }
      const { matches: _, tolerance: __, ...difference } = compareRecording(a, b, true);
      const sampled = (r: Recording, of: (s: Recording['samples'][number]) => unknown) => r.samples.map((s) => ({ tick: s.tick, v: of(s) })),
        motion = (r: Recording) => sampled(r, (s) => [s.joints, s.objectPoses, s.objectJoints, s.objectRupture]),
        targets = (r: Recording) => sampled(r, (s) => s.targets);
      cases.push({
        id: id(name),
        comparable: true,
        identical: canonical([a.issued, a.samples, a.contacts, a.result]) === canonical([b.issued, b.samples, b.contacts, b.result]),
        sameWorkcell: canonical(a.workcell) === canonical(b.workcell),
        // The first tick at which each differs. Samples are taken every twelfth tick.
        firstDifferenceTick: {
          issued: firstDifference(a.issued, b.issued),
          targets: firstDifference(targets(a), targets(b)),
          motion: firstDifference(motion(a), motion(b)),
          contacts: firstDifference(a.contacts, b.contacts),
        },
        ...difference,
        before: { success: a.result.success, reason: a.result.reason },
        after: { success: b.result.success, reason: b.result.reason },
      });
    }
    engines.push({
      physics: engine,
      onlyBefore: ours.filter((n) => !theirs.includes(n)).map(id),
      onlyAfter: theirs.filter((n) => !ours.includes(n)).map(id),
      cases,
    });
  }
  if (!engines.some((engine) => engine.cases.some((c) => c.comparable)))
    throw new InputError('/arguments', 'The two directories hold no recording of the same case and engine');
  return { comparison: 'e2e', before: resolve(before), after: resolve(after), engines };
}
