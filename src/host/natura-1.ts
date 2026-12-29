import { resolve } from 'node:path';
import { runPiNatura1Orchestrator } from '../agent/natura-1-orchestrator';
import { executeNatura1Subtask, type OrchestratorInstructionStyle } from '../policy/natura-1/orchestrator';
import { trainingGeometry } from '../policy/natura-1/profile';
import { Natura1Run, type EpisodeHost, type Natura1InferenceMode } from '../policy/natura-1/run';
import { modelRoute, requirePrompt } from '../policy/natura-1/wire';
import { defaultBackend, type Backend } from '../physics/backend';
import type { GloveGrip } from '../physics/glove-grip';
import { InputError, type Natura1Policy, type Workcell } from '../sim/contract';
import type { EndAfterSuccessOptions } from '../sim/episode';
import type { Natura1Trace, Recording, Result, Sample } from '../sim/recording';
import type { AgentReasoningLevel, AgentServiceTier, VlmModelEntry } from '../vlm/config';
import { poses } from '../web/geometry';
import { inWorkbench } from './browser';
import { direct, readKey } from './gateway';
import { saveNew, workcellDir } from './local';
import { goalOf, instantiate, seedsOf, type Task } from '../task/task';

export interface RenderedImage {
  camera?: string;
  width: number;
  height: number;
  pixels: Uint8Array;
}

export interface Natura1OrchestrateOptions {
  baseUrl: string;
  modelId: string;
  apiKey?: string;
  modelEntry?: VlmModelEntry;
  reasoning?: AgentReasoningLevel;
  serviceTier?: AgentServiceTier;
  instructionStyle?: OrchestratorInstructionStyle;
  verifyIntervalSimS?: number;
  maxSubtaskSimS?: number;
  maxSubtasks?: number;
}

// One episode where it runs: its start, the clock and camera the session drives, and what it leaves.
interface Staged {
  // What draws the camera, where it is not the workbench's view.
  renderer?: Natura1Trace['renderer'];
  initial: Sample;
  host: EpisodeHost;
  state(): Promise<{ tick: number; joints: number[]; done: boolean; result?: Result }>;
  result(): Promise<Result>;
  recording(trace?: Natura1Trace, options?: { partial?: boolean; asActions?: boolean }): Promise<Recording>;
}

// Rows of 8-bit RGB as a JPEG of quality 90, the quality of the workbench's exposures. Bun's encoder reads an image
// file, so the rows pass through an uncompressed bitmap.
export async function jpegOf({ width, height, pixels }: RenderedImage) {
  const row = (width * 3 + 3) & ~3,
    bitmap = new Uint8Array(54 + row * height),
    header = new DataView(bitmap.buffer);
  bitmap.set([66, 77]);
  header.setUint32(2, bitmap.length, true);
  header.setUint32(10, 54, true);
  header.setUint32(14, 40, true);
  header.setInt32(18, width, true);
  header.setInt32(22, height, true);
  header.setUint16(26, 1, true);
  header.setUint16(28, 24, true);
  // A bitmap's rows run from the bottom up, each pixel blue first.
  for (let y = 0; y < height; y++)
    for (let x = 0, from = y * width * 3, to = 54 + (height - 1 - y) * row; x < width; x++, from += 3, to += 3) {
      bitmap[to] = pixels[from + 2];
      bitmap[to + 1] = pixels[from + 1];
      bitmap[to + 2] = pixels[from];
    }
  return await new Bun.Image(bitmap).jpeg({ quality: 90 }).toBase64();
}

// The head camera's frame in the world as the workbench's view states it: a column-major 4 × 4 matrix.
export function headMatrix(world: Parameters<typeof poses>[0]) {
  const [x, y, z, ...r] = poses(world, []).head;
  return [r[0], r[3], r[6], 0, r[1], r[4], r[7], 0, r[2], r[5], r[8], 0, x, y, z, 1];
}

// Runs Natura-1 sessions over the task's seeds in the workbench, in a headless browser whose Three.js view is the
// model's camera. The workbench integrates on the default engine.
export async function runNatura1(
  task: Task,
  spec: Workcell,
  _policy: Natura1Policy,
  seeds: number[],
  horizonTicks: number,
  ticks: number,
  url: string,
  keyFile: string,
  record?: string,
  engine?: string,
  gloveGrip?: GloveGrip,
  natura1Mode: Natura1InferenceMode = 'sync',
  orchestrate?: Natura1OrchestrateOptions,
  endAfterSuccess?: EndAfterSuccessOptions
): Promise<{ episodes: object[]; physics?: Backend }> {
  if (engine !== undefined && engine !== defaultBackend)
    throw new InputError('/physics', `The workbench integrates on ${defaultBackend}`);
  const { model } = modelRoute(url);
  // Each episode has the instruction of its own seed.
  const prompts = new Map(seedsOf(task).map((seed) => [seed, requirePrompt(instantiate(task, seed).prompt)]));
  const key = await readKey(keyFile);
  const geometry = await trainingGeometry(await Bun.file(resolve(workcellDir, 'natura-1-training.json')).bytes());
  const sceneObjects = task.scene.objects.map((o) => ({
    name: o.name,
    isContainer: Boolean(spec.objects.find((e) => e.name === o.name)?.interiorM),
  }));
  const sessions = async (stage: (seed: number) => Promise<Staged>) => {
    const episodes = [];
    for (const seed of seeds) {
      const { renderer, initial, host, state, result, recording } = await stage(seed);
      if (orchestrate) {
        const abort = new AbortController();
        let cancelled = false;
        let confirmedUntilTick = 0;
        let lastCleanup = 'ok';
        let lastLoggedStep = 0;
        const cancel = () => {
          cancelled = true;
          abort.abort();
        };
        process.on('SIGINT', cancel);
        process.on('SIGTERM', cancel);
        try {
          const capTicks = Math.min(ticks, horizonTicks);
          const report = await runPiNatura1Orchestrator({
            ...orchestrate,
            signal: abort.signal,
            env: {
              originalTask: prompts.get(seed)!,
              taskName: task.id,
              seed,
              physicsHz: spec.physicsHz,
              horizonTicks: capTicks,
              sceneObjects,
              getState: async () => {
                const s = await state();
                return {
                  tick: s.tick,
                  done: s.done || s.tick >= capTicks,
                  goalSuccess: s.done && s.result?.success,
                };
              },
              captureHeadJpeg: async (scale = 1) => (await host.expose({ scale })).jpeg,
              executeSubtask: async (sub) => {
                console.error(`[orchestrate:${task.id}#${seed}] step ${sub.step} -> ${sub.instruction}`);
                const out = await executeNatura1Subtask({
                  host,
                  spec,
                  geometry,
                  seed,
                  natura1Model: model,
                  horizonTicks: capTicks,
                  confirmedUntilTick,
                  connect: direct(url, key),
                  renderer,
                  natura1Mode,
                  instruction: sub.instruction,
                  maxSimS: sub.maxSimS,
                  verifyIntervalSimS: sub.verifyIntervalSimS,
                  getState: async () => {
                    const s = await state();
                    return {
                      tick: s.tick,
                      joints: s.joints,
                      done: s.done || s.tick >= capTicks,
                      goalSuccess: s.done && s.result?.success,
                    };
                  },
                  captureHeadJpeg: async (scale = 1) => (await host.expose({ scale })).jpeg,
                  verify: sub.verify,
                  shouldStop: () => cancelled,
                  signal: sub.signal,
                });
                confirmedUntilTick = out.confirmedUntilTick;
                lastCleanup = out.cleanup;
                console.error(
                  `[orchestrate:${task.id}#${seed}] step ${sub.step} ended: ${out.stopReason} (${out.simDurationS}s, goal=${out.goalSuccess})`
                );
                return out;
              },
            },
            onSnapshot: (snap) => {
              if (snap.phase === 'completed' && lastLoggedStep >= 0) {
                lastLoggedStep = -1;
                console.error(`[orchestrate:${task.id}#${seed}] completed: ${snap.finalReason ?? ''}`);
              }
            },
          });
          if (cancelled) throw new Error(`Cancelled at tick ${(await state()).tick} (cleanup ${lastCleanup})`);
          const finalState = await state();
          if (record && finalState.tick >= 1) {
            const snapRec = await recording(undefined, { partial: true, asActions: true });
            await saveNew(record, JSON.stringify(snapRec) + '\n');
          }
          const res = finalState.result ?? (await result());
          episodes.push({
            ...res,
            complete: finalState.done || report.snapshot.phase === 'completed',
            model,
            ...(report.asyncActive && { mode: 'async' as const }),
            actionBlocks: report.totalActionBlocks,
            requestMs: report.requestMs,
            sentFrames: report.totalSentFrames,
            cleanup: lastCleanup,
            orchestrator: {
              vlmModel: report.model,
              reasoning: report.reasoning,
              serviceTier: report.serviceTier,
              instructionStyle: report.instructionStyle,
              phase: report.snapshot.phase,
              finalReason: report.snapshot.finalReason,
              turns: report.turns,
              subtasks: report.subtasks,
              verifierCalls: report.verifierCalls,
              wallSeconds: report.wallSeconds,
              usage: report.usage,
              timeline: report.snapshot.timeline,
            },
          });
          continue;
        } finally {
          process.off('SIGINT', cancel);
          process.off('SIGTERM', cancel);
        }
      }

      const run = new Natura1Run(
        { prompt: prompts.get(seed), horizonTicks },
        seed,
        model,
        spec,
        geometry,
        initial,
        host,
        direct(url, key),
        undefined,
        renderer,
        natura1Mode
      );
      let cancelled = false;
      const cancel = () => {
        cancelled = true;
        void run.cancel().catch(() => {});
      };
      process.on('SIGINT', cancel);
      process.on('SIGTERM', cancel);
      try {
        await run.advance(ticks);
        await run.cancel();
        if (cancelled) throw new Error('Cancelled at tick ' + run.tick + ' (cleanup ' + run.cleanup + ')');
        const trace = run.trace;
        if (record && trace) await saveNew(record, JSON.stringify(await recording(trace)) + '\n');
        const finalState = await state();
        episodes.push({
          ...(finalState.result ?? (await result())),
          complete: finalState.done,
          model,
          ...(run.asyncActive && { mode: 'async' as const }),
          actionBlocks: trace?.blocks.length ?? 0,
          requestMs: trace?.blocks.map((block) => block.requestMs) ?? [],
          sentFrames: trace?.blocks.reduce((n, b) => n + b.frames.length, 0) ?? 0,
          anchor: trace?.anchor,
          cleanup: run.cleanup,
        });
      } finally {
        process.off('SIGINT', cancel);
        process.off('SIGTERM', cancel);
        await run.cancel().catch(() => {});
      }
    }
    return episodes;
  };
  const episodes = await inWorkbench(
    (page) =>
      sessions(async (seed) => ({
        initial: await page.evaluate(
          async ({ task, seed, horizonTicks, endAfterSuccess }) => {
            await window.ymir!.load(task, seed, 'natura-1', horizonTicks, undefined, undefined, endAfterSuccess);
            return window.ymir!.state().sample;
          },
          { task, seed, horizonTicks, endAfterSuccess: goalOf(task, seed) ? endAfterSuccess : undefined }
        ),
        host: {
          advance: (n) => page.evaluate((n) => window.ymir!.host.advance(n), n),
          append: (commands, until) =>
            page.evaluate(({ commands, until }) => window.ymir!.host.append(commands, until), {
              commands,
              until,
            }),
          expose: (options) => page.evaluate((opts) => window.ymir!.host.expose(opts), options),
        },
        state: () =>
          page.evaluate(() => {
            const s = window.ymir!.state();
            return { tick: s.sample.tick, joints: s.sample.joints, done: s.done, result: s.result };
          }),
        result: () => page.evaluate(() => window.ymir!.state().result),
        recording: (trace, options) =>
          page.evaluate(({ trace, options }) => window.ymir!.recording(trace, options), { trace, options }),
      })),
    undefined,
    spec.station.id,
    gloveGrip ?? 'off'
  );
  return { episodes };
}
