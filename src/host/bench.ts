import { arch, cpus, loadavg, platform } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { defaultBackend, hostBackends, type Backend, type Dynamics } from '../physics/backend';
import { canonical, InputError, isObject, policies } from '../sim/contract';
import { openEpisode } from '../task/open';
import { readActions, resolveTask, seedsOf } from '../task/task';
import { host, newDirectory, observe, readCohort, source, type Case } from './e2e';
import { localManifest, localPhysics, saveNew, sceneLoader } from './local';
import { openDynamics } from './sidecar';

export const benchFormat = 'ymir-bench@1';
// The rounds of one timing, with their median and range. A bench is read by its median and trusted by its range.
export interface Timing {
  median: number;
  min: number;
  max: number;
  rounds: number[];
}
export interface BenchResult {
  format: typeof benchFormat;
  source: { commit: string | null; dirty: boolean };
  // What a timing depends on beside the source. Two results that differ here are not compared as faster or slower.
  host: { platform: string; cpu: string; cores: number; bun: string; load1: number };
  physics: Backend;
  rounds: number;
  // A process from launch to exit that advances one tick of the first case: what every run pays before its first
  // step.
  start: { case: string; seconds: Timing };
  // Each quick case of the cohort advanced in this process, without start-up: microseconds per tick, split by the
  // stage of the tick. `episode` is the digest of what the case was asked to do, by which two results are of the
  // same work, and `motion` that of how it moved, which tells whether they did it alike to the last bit.
  step: Record<
    string,
    {
      ticks: number;
      usPerTick: Timing;
      stagesUsPerTick: { control: number; step: number; measure: number; observe: number };
      episode: string;
      motion: string;
    }
  >;
  // One complete recorded run of the longest of those cases, from launch to exit with its recording written: what
  // someone who runs an episode waits for.
  episode: { case: string; seconds: Timing };
}
const timing = (rounds: number[]): Timing => {
  const sorted = [...rounds].sort((a, b) => a - b),
    middle = sorted.length >> 1;
  return {
    median: sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2,
    min: sorted[0],
    max: sorted.at(-1)!,
    rounds,
  };
};
export interface BenchOptions {
  cohort: string;
  physics: string;
  rounds: number;
  out: string;
  entry?: string;
}
// The arguments of `run` for a case, as the end-to-end check runs it.
const runOf = (entry: Case, directory: string, engine: string) => [
  ...['run', resolve(directory, entry.task!)],
  ...(entry.teacher ? ['--policy', 'teacher', '--teacher-style', 'baseline'] : []),
  ...(entry.actions ? ['--actions', resolve(directory, entry.actions)] : []),
  ...(entry.seed === undefined ? [] : ['--seed', String(entry.seed)]),
  ...['--physics', engine, '--glove-grip', 'off'],
];

// Times the quick episodes of a cohort on one engine. The work timed is the work the end-to-end check compares, so
// a result carries the digest of each motion, and every round of a case must reach the same one.
export async function runBench(options: BenchOptions): Promise<BenchResult> {
  const { physics: engine, rounds } = options;
  if (!Number.isSafeInteger(rounds) || rounds < 1 || rounds > 100) throw new InputError('/rounds', 'Expected 1 to 100 rounds');
  if (engine !== defaultBackend && !(hostBackends as readonly string[]).includes(engine))
    throw new InputError('/physics', `Choose one engine of ${[defaultBackend, ...hostBackends].join(', ')}`);
  const file = Bun.file(options.cohort);
  if (!(await file.exists())) throw new InputError('/cohort', `No cohort at ${options.cohort}`);
  const directory = dirname(resolve(options.cohort)),
    cases = readCohort(await file.json()).cases.filter((c) => c.quick && c.task);
  if (!cases.length) throw new InputError('/cohort', 'The cohort has no quick episode to time');
  newDirectory(options.out);
  const load1 = loadavg()[0];
  const launched = async (args: string[], env?: Record<string, string>) => {
    const started = performance.now(),
      run = await host(options, args, env);
    if (typeof run.error === 'string') throw new Error(`A timed run failed: ${run.error}`);
    return (performance.now() - started) / 1000;
  };
  const libraries = (entry: Case) => entry.libraries && { YMIR_LIBRARIES: entry.libraries.join(':') };

  const starts: number[] = [];
  for (let n = 0; n < rounds; n++) starts.push(await launched([...runOf(cases[0], directory, engine), '--ticks', '1'], libraries(cases[0])));

  const step: BenchResult['step'] = {};
  let backend: Backend | undefined;
  for (const entry of cases) {
    const spec = await localManifest('nominal', entry.libraries),
      world = await localPhysics(spec);
    let dynamics: Dynamics | undefined;
    try {
      dynamics = await openDynamics(engine, spec);
      backend = (dynamics ?? world).backend;
      const task = resolveTask(await Bun.file(resolve(directory, entry.task!)).json(), spec, sceneLoader(dirname(resolve(directory, entry.task!)))),
        seed = entry.seed ?? seedsOf(task)[0],
        actions = entry.actions ? readActions(await Bun.file(resolve(directory, entry.actions)).json(), spec, task.horizonTicks) : undefined;
      const perTick: number[] = [],
        stages: number[][] = [];
      let seen: { episode: string; motion: string } | undefined;
      // The first round warms the process up and is not kept.
      for (let n = 0; n <= rounds; n++) {
        const episode = openEpisode(world, task, seed, { policy: entry.teacher && policies.teacher, actions, capture: true, dynamics });
        episode.stageMs = [0, 0, 0, 0];
        const started = performance.now();
        episode.advance(task.horizonTicks);
        const elapsed = performance.now() - started;
        const { episode: asked, motion } = (await observe(episode.recording())).digests;
        if (seen && seen.motion !== motion) throw new Error(`Two rounds of ${entry.id} moved differently, so its timing has no meaning`);
        seen = { episode: asked, motion };
        if (!n) continue;
        perTick.push((elapsed * 1000) / task.horizonTicks);
        stages.push(episode.stageMs.map((ms) => (ms * 1000) / task.horizonTicks));
      }
      const stage = (k: number) => timing(stages.map((s) => s[k])).median;
      step[entry.id] = {
        ticks: task.horizonTicks,
        usPerTick: timing(perTick),
        stagesUsPerTick: { control: stage(0), step: stage(1), measure: stage(2), observe: stage(3) },
        ...seen!,
      };
    } finally {
      dynamics?.close();
      world.close();
    }
  }

  const longest = cases.reduce((a, b) => (step[b.id].ticks > step[a.id].ticks ? b : a));
  const episodes: number[] = [];
  for (let n = 0; n < rounds; n++)
    episodes.push(
      await launched([...runOf(longest, directory, engine), '--record', join(options.out, `episode-${n + 1}.json`)], libraries(longest))
    );

  const result: BenchResult = {
    format: benchFormat,
    source: source(),
    host: { platform: `${platform()}-${arch()}`, cpu: cpus()[0]?.model ?? 'unknown', cores: cpus().length, bun: Bun.version, load1 },
    physics: backend!,
    rounds,
    start: { case: cases[0].id, seconds: timing(starts) },
    step,
    episode: { case: longest.id, seconds: timing(episodes) },
  };
  await saveNew(join(options.out, 'result.json'), JSON.stringify(result, null, 2) + '\n');
  return result;
}

export function readBench(input: unknown): BenchResult {
  const text = (value: unknown) => typeof value === 'string' && value.length > 0;
  const timed = (value: unknown) =>
    isObject(value) &&
    ['median', 'min', 'max'].every((key) => Number.isFinite(value[key])) &&
    Array.isArray(value.rounds) &&
    value.rounds.length > 0 &&
    value.rounds.every(Number.isFinite);
  const run = (value: unknown) => isObject(value) && text(value.case) && timed(value.seconds);
  if (
    !isObject(input) ||
    input.format !== benchFormat ||
    !isObject(input.source) ||
    !(input.source.commit === null || text(input.source.commit)) ||
    typeof input.source.dirty !== 'boolean' ||
    !isObject(input.host) ||
    !['platform', 'cpu', 'bun'].every((key) => text((input.host as Record<string, unknown>)[key])) ||
    !Number.isFinite(input.host.cores) ||
    !isObject(input.physics) ||
    !text(input.physics.id) ||
    !Number.isSafeInteger(input.rounds) ||
    !run(input.start) ||
    !isObject(input.step) ||
    Object.values(input.step).some(
      (s) =>
        !isObject(s) ||
        !Number.isSafeInteger(s.ticks) ||
        !timed(s.usPerTick) ||
        !isObject(s.stagesUsPerTick) ||
        !text(s.episode) ||
        !text(s.motion)
    ) ||
    !run(input.episode)
  )
    throw new InputError('/result', `Expected a ${benchFormat} result`);
  return input as unknown as BenchResult;
}
const percent = (now: number, then: number) => (now / then - 1) * 100;
// One timing as a row, and beside a base it is comparable with, its change. A row is marked when its median moved
// by more than 5% and no round of one result lies within the rounds of the other, which takes three rounds of each
// to mean anything. Five results of one source on one host had medians up to 2.4% apart, and at 2% two of their
// ten pairs would have been marked. The mark calls for a look and sets no verdict.
function row(scenario: string, unit: string, now: Timing, then: Timing | undefined, extra: object = {}) {
  const change = then && percent(now.median, then.median);
  return {
    scenario,
    ...extra,
    unit,
    median: now.median,
    min: now.min,
    max: now.max,
    spreadPercent: percent(now.max, now.min),
    ...(then &&
      change !== undefined && {
        base: then.median,
        changePercent: change,
        marked:
          Math.min(now.rounds.length, then.rounds.length) >= 3 &&
          Math.abs(change) > 5 &&
          (now.min > then.max || now.max < then.min),
      }),
  };
}
// A result as rows, and with a base what moved. Results of another host or engine build are named and get no change
// on any row, and a case that was asked to do other work gets none on its rows: they are not to be read as faster
// or slower. A case that moved otherwise at the same task is compared, with a warning: whether that motion is
// still the same within what is allowed is the end-to-end check's to say.
export function reportBench(result: BenchResult, base?: BenchResult) {
  const notComparable: string[] = [],
    warnings: string[] = [];
  if (base) {
    for (const key of ['platform', 'cpu', 'cores', 'bun'] as const)
      if (result.host[key] !== base.host[key]) notComparable.push(`host.${key}: ${base.host[key]} and ${result.host[key]}`);
    if (canonical(result.physics) !== canonical(base.physics)) notComparable.push(`physics: ${canonical(base.physics)} and ${canonical(result.physics)}`);
    if (result.source.dirty || base.source.dirty || !result.source.commit || !base.source.commit)
      warnings.push('A result was timed on files that are not those of a commit');
    if (result.rounds !== base.rounds || Math.min(result.rounds, base.rounds) < 3)
      warnings.push(`rounds: ${base.rounds} and ${result.rounds}. A row is marked only with three rounds of each`);
  }
  // Without the same host and engine no row is compared.
  const against = base && !notComparable.length ? base : undefined;
  const otherWork = new Set<string>();
  const stepRows: object[] = [];
  for (const [id, now] of Object.entries(result.step)) {
    const then = base && Object.hasOwn(base.step, id) ? base.step[id] : undefined;
    if (base && !then) notComparable.push(`step ${id}: the base did not time it`);
    const sameWork = !then || (then.episode === now.episode && then.ticks === now.ticks);
    if (!sameWork) {
      notComparable.push(`step ${id}: the two results timed different work`);
      otherWork.add(id);
    } else if (then && then.motion !== now.motion)
      warnings.push(`step ${id}: the motion differs. Compare speed after the end-to-end check passes`);
    const compared = against && then && sameWork ? then : undefined;
    stepRows.push(
      row('step', 'us/tick', now.usPerTick, compared?.usPerTick, {
        case: id,
        ticks: now.ticks,
        stagesUsPerTick: now.stagesUsPerTick,
        ...(compared && { baseStagesUsPerTick: compared.stagesUsPerTick }),
      })
    );
  }
  for (const id of Object.keys(base?.step ?? {}))
    if (!Object.hasOwn(result.step, id)) notComparable.push(`step ${id}: only the base timed it`);
  // A run of a case is the work of that case: where its motion is another, so is its run.
  const run = (scenario: string, now: BenchResult['start'], then: BenchResult['start'] | undefined) => {
    const same = then && then.case === now.case && !otherWork.has(now.case);
    if (base && then && !same) notComparable.push(`${scenario}: the two results ran other work, ${then.case} and ${now.case}`);
    return row(scenario, 's', now.seconds, against && same ? then.seconds : undefined, { case: now.case });
  };
  const rows = [run('start', result.start, base?.start), ...stepRows, run('episode', result.episode, base?.episode)];
  return {
    report: 'bench',
    source: result.source,
    ...(base && { baseSource: base.source }),
    host: result.host,
    physics: result.physics,
    rounds: result.rounds,
    ...(notComparable.length && { notComparable }),
    ...(warnings.length && { warnings }),
    rows,
  };
}
