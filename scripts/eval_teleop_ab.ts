import { mkdir } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { runPiTeleopAgent } from '../src/agent/ymir-pi-extension';
import { installation, localManifest, localPhysics, sceneLoader } from '../src/host/local';
import { serveTeleopDaemon, TeleopSession } from '../src/host/teleop-daemon';
import { readStation } from '../src/sim/contract';
import { resolveTask, seedsOf } from '../src/task/task';

// Standalone A/B drift-policy benchmark harness (kept out of core sim CLI).
async function main() {
  const { values, positionals } = parseArgs({
    args: Bun.argv.slice(2),
    allowPositionals: true,
    options: {
      model: { type: 'string' },
      'base-url': { type: 'string' },
      seed: { type: 'string' },
      station: { type: 'string' },
      'time-scale': { type: 'string' },
      'max-turns': { type: 'string' },
      port: { type: 'string' },
      out: { type: 'string' },
    },
  });
  const taskFile = positionals[0];
  if (!taskFile) {
    console.error('Usage: bun run scripts/eval_teleop_ab.ts TASK.json [--model ID] [--base-url URL] [--out DIR]');
    process.exit(2);
  }
  const rawTask = await Bun.file(resolve(taskFile)).json();
  const spec = await localManifest(values.station ? readStation(values.station, installation()) : undefined);
  const task = resolveTask(rawTask, spec, sceneLoader(dirname(resolve(taskFile))));
  const seed = values.seed !== undefined ? Number(values.seed) : seedsOf(task)[0];
  const taskName = typeof rawTask?.name === 'string' ? rawTask.name : taskFile;
  const timeScale = values['time-scale'] !== undefined ? Number(values['time-scale']) : 1;
  const maxTurns = values['max-turns'] !== undefined ? Number(values['max-turns']) : 25;
  const port = values.port !== undefined ? Number(values.port) : 0;

  const runOne = async (policy: 'continue' | 'abort', recordPath?: string) => {
    const world = await localPhysics(spec);
    const session = new TeleopSession(world, { task, taskName, seed, driftPolicy: policy, timeScale, realtime: true });
    await session.ensureRenderer();
    const http = port > 0 ? serveTeleopDaemon(session, port, { headless: true, mcp: false }) : undefined;
    try {
      return await runPiTeleopAgent({
        session,
        modelId: values.model,
        baseUrl: values['base-url'],
        maxTurns,
        recordPath,
        onEvent: (ev) => {
          if (ev.type === 'tool') console.error(`[ab:${policy}] turn ${ev.turn} -> ${ev.tool} (goalMet=${ev.goalMet})`);
        },
      });
    } finally {
      if (http) await http.close();
      else await session.close();
      world.close();
    }
  };

  const outDir = values.out ? resolve(values.out) : undefined;
  if (outDir) await mkdir(outDir, { recursive: true });
  const strategyA = await runOne('continue', outDir ? resolve(outDir, 'strategy-a-continue.ymir.json') : undefined);
  const strategyB = await runOne('abort', outDir ? resolve(outDir, 'strategy-b-abort.ymir.json') : undefined);
  const summary = {
    task: taskName,
    seed,
    timeScale,
    maxTurns,
    comparison: {
      strategyA_continue: {
        success: strategyA.success,
        turns: strategyA.turns,
        toolCalls: strategyA.toolCalls,
        wallSeconds: strategyA.wallSeconds,
        simSeconds: strategyA.simSeconds,
        driftAborts: strategyA.driftAborts,
        cacheHitRate: strategyA.usage.cacheHitRate,
      },
      strategyB_abort: {
        success: strategyB.success,
        turns: strategyB.turns,
        toolCalls: strategyB.toolCalls,
        wallSeconds: strategyB.wallSeconds,
        simSeconds: strategyB.simSeconds,
        driftAborts: strategyB.driftAborts,
        cacheHitRate: strategyB.usage.cacheHitRate,
      },
    },
    strategyA,
    strategyB,
  };
  if (outDir) await Bun.write(resolve(outDir, 'ab-report.json'), JSON.stringify(summary, null, 2) + '\n');
  console.log(JSON.stringify(summary, null, 2));
}

await main();
