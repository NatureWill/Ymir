import { dirname, resolve } from 'node:path';
import { InputError, readStation } from '../../sim/contract';
import { resolveTask, seedsOf } from '../../task/task';
import { installation, localManifest, localPhysics, sceneLoader } from '../local';
import type { CliArgs, CliHandler } from './common';

// `teleop`: the Manipulation IR schema and the agent skill, the real-time teleoperation server, the checks and the
// calls of a live session, and the Pi agent that drives one.
async function teleop(args: CliArgs) {
  const { values, file, extra } = args;
  const mode = file;
  if (!mode || !['schema', 'skill', 'serve', 'compile', 'observe', 'exec', 'stop', 'agent'].includes(mode))
    throw new InputError('/arguments', 'Use teleop schema|skill|serve|compile|observe|exec|stop|agent ...');

  if (mode === 'schema') {
    const { ManipulationIRSchema } = await import('../../ir/schema');
    return ManipulationIRSchema;
  }

  if (mode === 'skill') {
    const { agentSkill } = await import('../../agent/skill');
    // The skill is a Markdown file, so it is written as it is and not as a JSON result.
    await Bun.write(Bun.stdout, agentSkill(values.url ?? 'http://127.0.0.1:4316/mcp'));
    process.exit(0);
  }

  const baseUrl = (values.url ?? process.env.YMIR_TELEOP_URL ?? 'http://127.0.0.1:4318').replace(/\/$/, '');
  const postJson = async (path: string, body: unknown) => {
    const res = await fetch(`${baseUrl}${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const data = (await res.json()) as Record<string, unknown>;
    if (!res.ok) throw new InputError('/teleop', String(data.error ?? `Teleop server error ${res.status}`));
    return data;
  };

  const parseCrop = (raw?: string): [number, number, number, number] | undefined => {
    if (!raw) return undefined;
    const nums = raw.split(',').map(Number);
    if (nums.length !== 4 || nums.some((n) => !Number.isFinite(n) || n < 0 || n > 1000))
      throw new InputError('/crop', 'Expected four numbers X1,Y1,X2,Y2 in 0..1000');
    return nums as [number, number, number, number];
  };

  if (mode === 'observe') {
    const frames = values.frames !== undefined ? Number(values.frames) : 1;
    const waitS = values['wait-s'] !== undefined ? Number(values['wait-s']) : undefined;
    const receipt = (await postJson('/observe', {
      frames,
      ...(waitS !== undefined && { waitS }),
      ...(values.crop && { crop: parseCrop(values.crop) }),
    })) as { frames?: { index: number; base64: string; mimeType: string }[]; [k: string]: unknown };
    if (values.out && receipt.frames?.length) {
      const outDir = resolve(values.out);
      await (await import('node:fs/promises')).mkdir(outDir, { recursive: true });
      for (const f of receipt.frames) {
        if (!f.base64) continue;
        const ext = f.mimeType === 'image/jpeg' ? 'jpg' : 'png';
        await Bun.write(resolve(outDir, `frame-${f.index}.${ext}`), Buffer.from(f.base64, 'base64'));
      }
    }
    const { frames: _omit, ...summary } = receipt;
    return summary;
  }

  if (mode === 'stop') {
    const side = (values.side ?? 'both') as 'left' | 'right' | 'both';
    if (!['left', 'right', 'both'].includes(side)) throw new InputError('/side', 'Expected left, right or both');
    const receipt = (await postJson('/control', { action: 'stop', side, frames: 1 })) as Record<string, unknown>;
    const { frames: _omit, ...summary } = receipt;
    return summary;
  }

  const readIRInput = async (filePath?: string): Promise<{ program?: unknown; code?: string }> => {
    if (values.code) return { code: values.code };
    if (!filePath) throw new InputError('/arguments', 'Supply PROGRAM.json, SCRIPT.js, or --code JS');
    const resolved = resolve(filePath);
    if (resolved.endsWith('.js') || resolved.endsWith('.mjs')) {
      return { code: await Bun.file(resolved).text() };
    }
    return { program: await Bun.file(resolved).json() };
  };

  if (mode === 'compile') {
    const payload = await readIRInput(extra[0]);
    if (values.task) {
      const rawTask = await Bun.file(resolve(values.task)).json();
      const spec = await localManifest(values.station ? readStation(values.station, installation()) : undefined);
      const task = resolveTask(rawTask, spec, sceneLoader(dirname(resolve(values.task))));
      const seed = values.seed !== undefined ? Number(values.seed) : seedsOf(task)[0];
      const world = await localPhysics(spec);
      const { TeleopSession } = await import('../teleop-daemon');
      const session = new TeleopSession(world, {
        task,
        taskName: typeof rawTask?.name === 'string' ? rawTask.name : values.task,
        seed,
        realtime: false,
        render: false,
      });
      try {
        return await session.compile(payload as { program?: import('../../ir/schema').ManipulationIR; code?: string });
      } finally {
        await session.close();
        world.close();
      }
    }
    return await postJson('/compile', payload);
  }

  if (mode === 'exec') {
    const payload = await readIRInput(extra[0]);
    const wait =
      values.wait === undefined || values.wait === 'done' ? 'done' : Number(values.wait);
    const frames = values.frames !== undefined ? Number(values.frames) : 1;
    const receipt = (await postJson('/exec', { ...payload, wait, frames })) as Record<string, unknown>;
    const { frames: _omit, ...summary } = receipt;
    return summary;
  }

  // `serve` and `agent` require a task file.
  const taskFile = extra[0];
  if (!taskFile) throw new InputError('/arguments', `Use teleop ${mode} TASK.json [options]`);
  const driftPolicy = (values['drift-policy'] ?? 'continue') as 'continue' | 'abort';
  if (driftPolicy !== 'continue' && driftPolicy !== 'abort')
    throw new InputError('/drift-policy', 'Expected continue or abort');
  const timeScale = values['time-scale'] !== undefined ? Number(values['time-scale']) : 1.0;
  if (!Number.isFinite(timeScale) || timeScale <= 0 || timeScale > 4)
    throw new InputError('/time-scale', 'Expected a positive number up to 4');
  const maxTurns = values['max-turns'] !== undefined ? Number(values['max-turns']) : 25;
  if (!Number.isSafeInteger(maxTurns) || maxTurns < 1 || maxTurns > 200)
    throw new InputError('/max-turns', 'Expected an integer between 1 and 200');
  const port = values.port !== undefined ? Number(values.port) : mode === 'serve' ? 4318 : 0;
  if (!Number.isSafeInteger(port) || port < 0 || port > 65535)
    throw new InputError('/port', 'Expected a valid TCP port');

  const rawTask = await Bun.file(resolve(taskFile)).json();
  const spec = await localManifest(values.station ? readStation(values.station, installation()) : undefined);
  const task = resolveTask(rawTask, spec, sceneLoader(dirname(resolve(taskFile))));
  const seed = values.seed !== undefined ? Number(values.seed) : seedsOf(task)[0];
  if (!Number.isSafeInteger(seed)) throw new InputError('/seed', 'Expected an integer seed');
  const taskName = typeof rawTask?.name === 'string' ? rawTask.name : taskFile;
  const { TeleopSession, serveTeleopDaemon } = await import('../teleop-daemon');

  if (mode === 'serve') {
    if (!values.headless) {
      const { build } = await import('../build');
      await build();
    }
    const world = await localPhysics(spec);
    const session = new TeleopSession(world, { task, taskName, seed, driftPolicy, timeScale, realtime: true });
    await session.ensureRenderer();
    const server = serveTeleopDaemon(session, port, { headless: values.headless });
    console.log(
      JSON.stringify({ url: server.url, mcpUrl: server.mcpUrl, skillUrl: server.skillUrl, task: taskName, seed, driftPolicy, timeScale, headless: !!values.headless })
    );
    await new Promise<void>((done) => {
      const stop = () => {
        void server.close().finally(() => {
          world.close();
          done();
        });
      };
      process.once('SIGINT', stop);
      process.once('SIGTERM', stop);
    });
    process.exit(0);
  }

  const { runPiTeleopAgent } = await import('../../agent/ymir-pi-extension');
  const {
    agentReasoningLevels,
    agentServiceTiers,
    isAgentReasoningLevel,
    isAgentServiceTier,
  } = await import('../../vlm/config');
  if (values.reasoning !== undefined && !isAgentReasoningLevel(values.reasoning)) {
    throw new InputError('/reasoning', `Expected one of ${agentReasoningLevels.join(', ')}`);
  }
  if (values['service-tier'] !== undefined && !isAgentServiceTier(values['service-tier'])) {
    throw new InputError('/service-tier', `Expected one of ${agentServiceTiers.join(', ')}`);
  }
  const { resolveHostVlmEndpoint } = await import('../vlm');
  const resolvedVlm = await resolveHostVlmEndpoint('agent', {
    baseUrl: values['base-url'],
    model: values.model,
  });
  const world = await localPhysics(spec);
  const session = new TeleopSession(world, { task, taskName, seed, driftPolicy, timeScale, realtime: true });
  await session.ensureRenderer();
  // Pi is this command's agent and drives the session in this process, so no other agent gets in.
  const http = port > 0 ? serveTeleopDaemon(session, port, { headless: values.headless, mcp: false }) : undefined;
  if (http) console.error(`[teleop:${driftPolicy}] live server at ${http.url}`);
  try {
    const report = await runPiTeleopAgent({
      session,
      apiKey: resolvedVlm?.apiKey,
      modelId: values.model ?? resolvedVlm?.model,
      baseUrl: values['base-url'] ?? resolvedVlm?.baseUrl,
      reasoning: (values.reasoning as import('../../vlm/config').AgentReasoningLevel | undefined) ?? resolvedVlm?.reasoning,
      serviceTier: (values['service-tier'] as import('../../vlm/config').AgentServiceTier | undefined) ?? resolvedVlm?.serviceTier,
      maxTurns,
      recordPath: values.record,
      onEvent: (ev) => {
        if (ev.type === 'tool') {
          console.error(`[teleop:${driftPolicy}] turn ${ev.turn} -> ${ev.tool} (goalMet=${ev.goalMet})`);
        }
      },
    });
    if (values.out) await Bun.write(resolve(values.out), JSON.stringify(report, null, 2) + '\n');
    return report;
  } finally {
    if (http) await http.close();
    else await session.close();
    world.close();
  }
}
export const handlers: Record<string, CliHandler> = { teleop };
