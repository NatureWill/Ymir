import { resolve } from 'node:path';
import { runPiRemotePolicyOrchestrator } from '../agent/remote-policy-orchestrator';
import { executeRemotePolicySubtask, type OrchestratorInstructionStyle } from '../policy/remote-policy/orchestrator';
import { trainingGeometry } from '../policy/remote-policy/profile';
import { remotePolicyBrand } from '../policy/remote-policy/registry';
import { RemotePolicyRun, type EpisodeHost, type ExposeOptions, type RemotePolicyInferenceMode } from '../policy/remote-policy/run';
import { modelRoute, requirePrompt } from '../policy/remote-policy/wire';
import { defaultBackend, type Backend, type Dynamics } from '../physics/backend';
import type { GloveGrip } from '../physics/glove-grip';
import type { Physics } from '../physics/mujoco';
import { catalogEntry, InputError, type RemotePolicy, type Workcell } from '../sim/contract';
import type { EndAfterSuccessOptions } from '../sim/episode';
import type { RemotePolicyTrace, Recording, Result, Sample } from '../sim/recording';
import type { AgentReasoningLevel, AgentServiceTier, VlmModelEntry } from '../vlm/config';
import { poses } from '../web/geometry';
import { inWorkbench } from './browser';
import { direct, readKey } from './gateway';
import { installation, localPhysics, saveNew, workcellDir, workcellProfile } from './local';
import { getPolicyRenderer, policyRenderers, rendererName, type PolicyRendererClient, type RenderedImage } from './render-registry';
import { openDynamics } from './sidecar';
import { openEpisode } from '../task/open';
import { goalOf, instantiate, seedsOf, type Task } from '../task/task';

export type { RenderedImage };

export interface RemotePolicyOrchestrateOptions {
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
export interface Staged {
  // What draws the camera, where it is not the workbench's view.
  renderer?: RemotePolicyTrace['renderer'];
  initial: Sample;
  host: EpisodeHost;
  state(): Promise<{ tick: number; joints: number[]; done: boolean; result?: Result }>;
  result(): Promise<Result>;
  recording(trace?: RemotePolicyTrace, options?: { partial?: boolean; asActions?: boolean }): Promise<Recording>;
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

// One episode on the host's own world, whose camera a registered policy renderer draws: the session drives the
// episode's clock directly, on the engine the run names.
export function hostStage(
  world: Physics,
  task: Task,
  seed: number,
  client: PolicyRendererClient,
  options: {
    policy: RemotePolicy;
    horizonTicks: number;
    endAfterSuccess?: EndAfterSuccessOptions;
    dynamics?: Dynamics;
    gloveGrip?: GloveGrip;
  }
): Staged {
  const episode = openEpisode(world, task, seed, { ...options, capture: true });
  const state = () => ({ tick: episode.tick, joints: episode.sample().joints, done: episode.done, result: episode.result() });
  return {
    renderer: rendererName(client),
    initial: episode.sample(),
    host: {
      advance: async (ticks) => {
        episode.advance(ticks);
        return { ...episode.sample(), done: episode.done };
      },
      append: async (commands, until) => episode.append(commands, until),
      expose: async (exposure?: ExposeOptions) => ({
        tick: episode.tick,
        jpeg: await jpegOf(await client.expose(world, exposure)),
        camera: headMatrix(world),
      }),
    },
    state: async () => state(),
    result: async () => episode.result(),
    recording: async (trace, kind) =>
      kind?.partial || kind?.asActions ? episode.snapshot(trace, Boolean(kind.asActions)) : episode.recording(trace),
  };
}

// Runs remote policy sessions over the task's seeds. Without a renderer they run in the workbench, in a headless
// browser whose Three.js view is the model's camera, and the workbench integrates on the default engine. With a
// registered policy renderer they run on the host's own world, on the engine the run names.
export async function runRemotePolicy(
  task: Task,
  spec: Workcell,
  _policy: RemotePolicy,
  seeds: number[],
  horizonTicks: number,
  ticks: number,
  url: string,
  keyFile: string,
  record?: string,
  engine?: string,
  gloveGrip?: GloveGrip,
  policyMode: RemotePolicyInferenceMode = 'sync',
  orchestrate?: RemotePolicyOrchestrateOptions,
  endAfterSuccess?: EndAfterSuccessOptions,
  // The registered policy renderer that draws the camera in place of the workbench, and the look it draws.
  renderer?: { id: string; look?: string }
): Promise<{ episodes: object[]; physics?: Backend }> {
  const drawn = renderer && getPolicyRenderer(renderer.id);
  if (renderer && !drawn)
    throw new InputError(
      '/renderer',
      policyRenderers().length ? `Choose a policy renderer of ${policyRenderers().join(', ')}` : 'No policy renderer is registered'
    );
  if (!drawn && engine !== undefined && engine !== defaultBackend)
    throw new InputError('/physics', `The workbench integrates on ${defaultBackend}`);
  const { model } = modelRoute(url);
  // Each episode has the instruction of its own seed.
  const prompts = new Map(seedsOf(task).map((seed) => [seed, requirePrompt(instantiate(task, seed).prompt)]));
  const key = await readKey(keyFile);
  const geometry = await trainingGeometry(
    await Bun.file(resolve(workcellDir, 'training-geometry.json')).bytes(),
    installation().trainingGeometrySha256
  );
  const sceneObjects = task.scene.objects.map((o) => ({
    name: o.name,
    isContainer: Boolean(catalogEntry(spec, o)?.interiorM),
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
          const report = await runPiRemotePolicyOrchestrator({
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
                const out = await executeRemotePolicySubtask({
                  host,
                  spec,
                  geometry,
                  seed,
                  policyModel: model,
                  horizonTicks: capTicks,
                  confirmedUntilTick,
                  connect: direct(url, key),
                  renderer,
                  policyMode,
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

      const run = new RemotePolicyRun(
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
        policyMode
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
  if (drawn) {
    const world = await localPhysics(spec);
    let dynamics: Dynamics | undefined, client: PolicyRendererClient | undefined;
    try {
      dynamics = await openDynamics(engine, spec);
      client = await drawn.create({ spec, profile: workcellProfile(), look: renderer!.look });
      const episodes = await sessions(async (seed) =>
        hostStage(world, task, seed, client!, {
          policy: _policy,
          horizonTicks,
          endAfterSuccess: goalOf(task, seed) ? endAfterSuccess : undefined,
          dynamics,
          gloveGrip,
        })
      );
      return { episodes, physics: (dynamics ?? world).backend };
    } finally {
      await client?.close();
      dynamics?.close();
      world.close();
    }
  }
  const policyId = remotePolicyBrand().id;
  const episodes = await inWorkbench(
    (page) =>
      sessions(async (seed) => ({
        initial: await page.evaluate(
          async ({ task, seed, horizonTicks, endAfterSuccess, policyId }) => {
            await window.ymir!.load(task, seed, policyId, horizonTicks, undefined, undefined, endAfterSuccess);
            return window.ymir!.state().sample;
          },
          { task, seed, horizonTicks, endAfterSuccess: goalOf(task, seed) ? endAfterSuccess : undefined, policyId }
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
