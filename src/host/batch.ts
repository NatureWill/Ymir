import { mkdirSync } from 'node:fs';
import { availableParallelism } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { defaultBackend, physicsBackend, physicsBackends } from '../physics/backend';
import type { Physics } from '../physics/mujoco';
import { readTrace } from '../policy/remote-policy/recording';
import { isRemotePolicyId } from '../policy/remote-policy/registry';
import { fingerprint, InputError, type Workcell } from '../sim/contract';
import { readRecording } from '../sim/recording';
import { resolveTask, seedsOf } from '../task/task';
import { localPhysics, root, saveNew, sceneLoader } from './local';
import { largestMotion, motionOf, motionSummaryOf, type MotionSummary } from './motion';

export interface BatchOptions {
  // A new directory for the recordings and the summary.
  out: string;
  // The options of `run` every episode takes, as its command line states them, but the engine.
  run: string[];
  // The engines that integrate every episode in turn. The others are compared with the first. Without them the
  // episodes run on the default engine.
  physics?: string[];
  // How many times every episode runs on an engine whose runs do not repeat themselves, or with a model for a
  // policy. An episode that repeats itself to the last bit runs once.
  repeat?: number;
  // Seeds to run in place of the ones each task lists, to see a policy over more starts of the range the task's
  // scene draws from. Only a task that lists bare seeds takes them: one that poses each episode keeps its own.
  seeds?: number[];
  // How many episodes run at a time, 1 unless given, or `auto` for as many as the host has processors.
  jobs?: number | 'auto';
  // The devices the episodes of an engine that integrates on a GPU share, by the names the engine knows them by.
  // Such an engine's episodes then run one per device at a time, each told its device in YMIR_PHYSICS_DEVICE, beside
  // the `jobs` episodes of the other engines.
  devices?: string[];
  // The script each episode's process runs: the command line of the program that embeds the simulator, with its
  // rules and teachers, or the simulator's own.
  entry?: string;
  // Measures the motion of every episode that reached a verdict, as `sim motion` does, and sums it up per task.
  motionSummary?: boolean;
}
interface Outcome {
  seed: number;
  // The engine, in a batch over several.
  physics?: string;
  // Which run of its episode this is, after the first.
  repeat?: number;
  wallSeconds: number;
  // The steps of a scripted teacher, and with `motionSummary` what the recording shows of the motion or why it could
  // not be measured.
  steps?: { onTable?: string[] }[];
  motion?: MotionSummary;
  motionError?: string;
  [field: string]: unknown;
}
interface Entry {
  file: string;
  // What each episode's process reads: the task's file, or its copy with the batch's seeds.
  reads: string;
  copy?: string;
  task: ReturnType<typeof resolveTask>;
  taskHash: string;
  horizonTicks: unknown;
  episodes: Outcome[];
}
interface Job {
  entry: Entry;
  seed: number;
  engine: string | undefined;
  run: number;
}
// Episodes that wait, and how many workers take them. The workers of a pool of devices each hold one of them.
interface Pool {
  queue: Job[];
  workers: number;
  devices?: string[];
}
const judged = (episode: Outcome) => typeof episode.success === 'boolean';
// How an engine's episodes came out beside the reference engine's first run of the same seed, task by task: how
// many reached the same verdict, and the largest difference in each number both results state, as the tick of
// success or the distance a rule measures. Trajectories of two engines part through contact, so the outcomes are
// what is compared.
function agreement(tasks: { own: Outcome[]; reference: Outcome[] }[]) {
  const gaps: Record<string, number> = {};
  let compared = 0,
    sameVerdict = 0;
  for (const { own, reference } of tasks)
    for (const episode of own.filter(judged)) {
      const first = reference.find((other) => other.seed === episode.seed && judged(other));
      if (!first) continue;
      compared++;
      if (first.success === episode.success) sameVerdict++;
      for (const [field, value] of Object.entries(episode)) {
        const other = first[field];
        if (typeof value !== 'number' || typeof other !== 'number' || ['seed', 'repeat', 'wallSeconds'].includes(field))
          continue;
        gaps[field] = Math.max(gaps[field] ?? 0, Math.abs(value - other));
      }
    }
  return { compared, sameVerdict, largestGaps: gaps };
}

// The Wilson score interval of a proportion at 95 %.
export function interval95(successes: number, n: number): [number, number] | undefined {
  if (!n) return undefined;
  const z = 1.959963984540054,
    p = successes / n,
    centre = p + (z * z) / (2 * n),
    half = z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n)),
    scale = 1 + (z * z) / n;
  return [Math.max(0, (centre - half) / scale), Math.min(1, (centre + half) / scale)];
}

// How many episodes of `total` run at a time. `auto` is one per processor this process may use.
export function jobsOf(jobs: number | 'auto', total: number) {
  if (jobs === 'auto') return Math.max(1, Math.min(availableParallelism(), total));
  if (!Number.isSafeInteger(jobs) || jobs < 1)
    throw new InputError('/jobs', 'Expected a positive number of jobs, or auto');
  return jobs;
}

// Runs every seed of each task as `run` does and records it, one process per episode and several at a time, so that
// an episode's result does not depend on the others. An episode that does not finish is an error of the batch, not a
// failure of the task: a task's rate counts the episodes that reached a verdict. A model gateway takes a limited
// number of sessions at a time, and the batch gives way to it.
export async function runBatch(files: string[], spec: Workcell, options: BatchOptions) {
  const { out, repeat = 1 } = options;
  // One engine keeps the layout and the summary of a batch that names none.
  const engines: (string | undefined)[] = options.physics ?? [undefined],
    across = engines.length > 1;
  // Refuses a wrong number before anything is written.
  jobsOf(options.jobs ?? 1, 1);
  if (!Number.isSafeInteger(repeat) || repeat < 1) throw new InputError('/repeat', 'Expected a positive number of runs');
  if (
    !engines.length ||
    new Set(engines).size !== engines.length ||
    options.physics?.some((engine) => engine !== defaultBackend && !physicsBackend(engine))
  )
    throw new InputError('/physics', `Choose distinct engines of ${physicsBackends().join(', ')}`);
  // The engines that integrate on a device of their own, whose episodes the devices are shared among.
  const { devices } = options,
    onDevice = (engine: string | undefined) =>
      devices !== undefined && engine !== undefined && physicsBackend(engine)?.deviceKind === 'gpu';
  if (devices && (!devices.length || new Set(devices).size !== devices.length || devices.some((d) => !/^[\w:.-]+$/.test(d))))
    throw new InputError('/devices', 'Expected distinct device names');
  if (devices && !engines.some(onDevice))
    throw new InputError('/devices', 'No engine of this batch integrates on a device. Name one with --physics');
  const { seeds } = options;
  if (seeds && (!seeds.length || seeds.some((seed) => !Number.isSafeInteger(seed) || seed < 0)))
    throw new InputError('/seeds', 'Expected seeds');
  const tasks = await Promise.all(
    files.map(async (file): Promise<Entry> => {
      const directory = dirname(resolve(file));
      let input = await Bun.file(file).json();
      if (seeds) {
        if (Array.isArray(input.episodes)) throw new InputError('/seeds', `${file} poses each of its episodes`);
        // The task with these seeds, to be written where its scene file is no longer beside it.
        const beside = (reference: unknown) =>
          typeof reference === 'string' && /\.json$/.test(reference) ? resolve(directory, reference) : reference;
        const scene =
          input.scene && typeof input.scene === 'object' && 'extends' in input.scene
            ? { ...input.scene, extends: beside(input.scene.extends) }
            : beside(input.scene);
        input = { ...input, scene, episodes: { seeds } };
      }
      const task = resolveTask(input, spec, sceneLoader(directory));
      return {
        file: resolve(file),
        reads: resolve(file),
        copy: seeds ? JSON.stringify(input, null, 2) + '\n' : undefined,
        task,
        taskHash: await fingerprint(task),
        horizonTicks: undefined,
        episodes: [],
      };
    })
  );
  if (new Set(tasks.map(({ task }) => task.id)).size !== tasks.length)
    throw new InputError('/tasks', 'Expected tasks of distinct ids');
  try {
    mkdirSync(out, { recursive: false });
  } catch {
    throw new InputError('/out', 'Expected a new directory');
  }
  for (const { task } of tasks)
    for (const engine of engines) mkdirSync(join(out, task.id, across ? engine! : ''), { recursive: true });
  for (const entry of tasks)
    if (entry.copy !== undefined) {
      entry.reads = resolve(out, entry.task.id, 'task.json');
      await saveNew(entry.reads, entry.copy);
    }
  const queue = tasks.flatMap((entry) =>
    seedsOf(entry.task).flatMap((seed) => engines.map((engine): Job => ({ entry, seed, engine, run: 1 })))
  );
  const shared = queue.filter((job) => !onDevice(job.engine)),
    bound = queue.filter((job) => onDevice(job.engine));
  const jobs = jobsOf(options.jobs ?? 1, shared.length);
  const poolOf = (queue: Job[], workers: number, devices?: string[]): Pool => ({
    queue,
    workers: Math.min(workers, queue.length),
    ...(devices && { devices }),
  });
  // The episodes of the engines on devices wait apart from the others, one worker per device.
  const pools = [poolOf(shared, jobs), ...(devices && bound.length ? [poolOf(bound, devices.length, devices)] : [])];
  // One model for the kinematics of every recording, as `sim motion` builds one for its own.
  const world = options.motionSummary ? await localPhysics(spec) : undefined;
  const running = new Set<Bun.Subprocess>();
  let stopped = false,
    // The workers still taking episodes, and the times the model's gateway refused a session.
    active = pools.reduce((sum, { workers }) => sum + workers, 0),
    refused = 0;
  const stop = () => {
    stopped = true;
    for (const child of running) child.kill('SIGTERM');
  };
  process.on('SIGINT', stop);
  process.on('SIGTERM', stop);
  // What the runs have in common, as the first to finish states it, and each engine as its first run states it.
  const common: Record<string, unknown> = {},
    backends = new Map<string, unknown>();
  // The engines whose episodes are queued again, since a run on them said it does not repeat itself.
  const repeated = new Set<string | undefined>();
  // A recording that cannot be measured says so beside its verdict and leaves the batch running.
  const measured = async (world: Physics, recording: string) => {
    try {
      const source = readRecording(await Bun.file(join(out, recording)).json(), spec, readTrace);
      return { motion: motionSummaryOf(motionOf(world, source)) };
    } catch (error) {
      return { motionError: error instanceof Error ? error.message : String(error) };
    }
  };
  const worker = async (pool: Pool, device?: string) => {
    while (!stopped) {
      const job = pool.queue.shift();
      if (!job) {
        // A run in flight may still call for its repeats.
        if (!running.size && !pools.some(({ queue }) => queue.length)) break;
        await Bun.sleep(100);
        continue;
      }
      const { entry, seed, engine } = job,
        recording = join(entry.task.id, across ? engine! : '', job.run > 1 ? `${seed}-${job.run}.json` : `${seed}.json`),
        started = performance.now();
      const child = Bun.spawn(
        [
          ...[process.execPath, options.entry ?? resolve(root, 'src/host/cli.ts'), 'run', entry.reads, ...options.run],
          ...(engine ? ['--physics', engine] : []),
          ...['--seed', String(seed), '--record', join(out, recording)],
        ],
        {
          stdout: 'pipe',
          stderr: 'pipe',
          env: device === undefined ? process.env : { ...process.env, YMIR_PHYSICS_DEVICE: device },
        }
      );
      running.add(child);
      const [output, diagnostic, code] = await Promise.all([
        new Response(child.stdout).text(),
        new Response(child.stderr).text(),
        child.exited,
      ]);
      running.delete(child);
      const wallSeconds = Math.round((performance.now() - started) / 100) / 10;
      // The host prints one line of JSON: the run on stdout, or the error last on stderr.
      const last = (text: string) => {
        try {
          return JSON.parse(text.trim().split('\n').at(-1) ?? '') as Record<string, unknown>;
        } catch {
          return undefined;
        }
      };
      const run = code === 0 ? last(output) : undefined;
      const episode = (run?.episodes as Record<string, unknown>[] | undefined)?.[0];
      // What tells the runs of one episode apart in a batch over several engines or runs.
      const which = { seed, ...(across && { physics: engine }), ...(job.run > 1 && { repeat: job.run }) };
      if (run && typeof episode?.success === 'boolean') {
        const { episodes: _, taskHash: __, horizonTicks, ...settings } = run,
          { physics, ...rest } = settings;
        if (!Object.keys(common).length) Object.assign(common, across ? rest : settings);
        if (across && !backends.has(engine!)) backends.set(engine!, physics);
        entry.horizonTicks = horizonTicks;
        const outcome: Outcome = { ...episode, ...which, recording, wallSeconds };
        entry.episodes.push(outcome);
        // An engine says that its runs do not repeat themselves, as it starts or where it is registered.
        const varies =
          (physics as { repeatable?: boolean } | undefined)?.repeatable === false ||
          (engine !== undefined && physicsBackend(engine)?.repeatable === false) ||
          isRemotePolicyId((run.policy as { id?: string } | undefined)?.id);
        // The engine's first run to finish says so for all its episodes, which then need not wait for their own.
        if (varies && repeat > 1 && !repeated.has(engine)) {
          repeated.add(engine);
          for (let n = 2; n <= repeat; n++)
            for (const entry of tasks)
              for (const seed of seedsOf(entry.task)) pool.queue.push({ entry, seed, engine, run: n });
        }
        // After the repeats are queued, since the other workers end once nothing runs and nothing waits.
        if (world) Object.assign(outcome, await measured(world, recording));
      } else if (/\bHTTP 429\b/.test(diagnostic) && active > 1) {
        // The gateway admits no further session. The episode waits its turn and this worker ends, so the batch
        // settles at as many episodes at a time as the gateway takes. The last worker of a queue leaves what waits
        // there to the other queue's.
        refused++;
        active--;
        pool.queue.push(job);
        if (!--pool.workers) pools.find((other) => other.workers)!.queue.push(...pool.queue.splice(0));
        break;
      } else
        entry.episodes.push({
          ...which,
          wallSeconds,
          error: String(last(diagnostic)?.error ?? (diagnostic.trim().split('\n').at(-1) || `Exit ${code}`)),
        });
    }
  };
  try {
    await Promise.all(
      pools.flatMap((pool) => Array.from({ length: pool.workers }, (_, n) => worker(pool, pool.devices?.[n])))
    );
  } finally {
    world?.close();
    process.off('SIGINT', stop);
    process.off('SIGTERM', stop);
  }
  const count = (episodes: Outcome[]) => {
    const reached = episodes.filter(judged),
      successes = reached.filter((episode) => episode.success).length;
    return {
      episodes: episodes.length,
      judged: reached.length,
      errors: episodes.length - reached.length,
      successes,
      successRate: reached.length ? successes / reached.length : undefined,
      interval95: interval95(successes, reached.length),
    };
  };
  const reasonsOf = (episodes: Outcome[]) => {
    const reasons: Record<string, number> = {};
    for (const { reason } of episodes) if (typeof reason === 'string') reasons[reason] = (reasons[reason] ?? 0) + 1;
    return reasons;
  };
  // Each engine's counts over the episodes of `among`, and from the second engine on its agreement with the first.
  const byEngine = <T extends object>(among: Outcome[][], per: (id: string, own: Outcome[]) => T) =>
    engines.map((engine, n) => {
      const of = (id: string | undefined) => among.map((episodes) => episodes.filter((e) => e.physics === id)),
        own = of(engine),
        reference = of(engines[0]);
      return {
        ...per(engine!, own.flat()),
        ...count(own.flat()),
        ...(world && { motion: largestMotion(own.flat()) }),
        ...(n > 0 && { agreement: agreement(own.map((episodes, t) => ({ own: episodes, reference: reference[t] }))) }),
      };
    });
  const all = tasks.flatMap(({ episodes }) => episodes);
  const summary = {
    ...common,
    run: options.run,
    jobs,
    ...(devices ? { devices } : {}),
    ...(repeat > 1 ? { repeat } : {}),
    ...(seeds ? { seeds } : {}),
    ...(refused ? { refused } : {}),
    ...(stopped ? { stopped: true } : {}),
    ...count(all),
    ...(across && {
      engines: byEngine(
        tasks.map(({ episodes }) => episodes),
        (id) => ({ physics: backends.get(id) ?? { id } })
      ),
    }),
    tasks: tasks.map(({ file, task, taskHash, horizonTicks, episodes }) => {
      const order = (episode: Outcome) => engines.indexOf(episode.physics);
      episodes.sort((a, b) => a.seed - b.seed || order(a) - order(b) || (a.repeat ?? 1) - (b.repeat ?? 1));
      return {
        task: task.id,
        file,
        taskHash,
        horizonTicks,
        ...count(episodes),
        reasons: reasonsOf(episodes),
        ...(world && { motion: largestMotion(episodes) }),
        ...(across && { engines: byEngine([episodes], (id, own) => ({ physics: id, reasons: reasonsOf(own) })) }),
        results: episodes,
      };
    }),
  };
  await saveNew(join(out, 'summary.json'), JSON.stringify(summary, null, 2) + '\n');
  return summary;
}
