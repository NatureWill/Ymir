import { resolve } from 'node:path';
import { readTrace } from '../../policy/remote-policy/recording';
import { remotePolicyBrand } from '../../policy/remote-policy/registry';
import { humanTeacherPolicy, InputError, policies, stationPolicy } from '../../sim/contract';
import { defaultBackend, type Dynamics } from '../../physics/backend';
import { checkGripEngine } from '../../physics/glove-grip';
import { compareRecording, readRecording } from '../../sim/recording';
import { openEpisode, replayEpisode } from '../../task/open';
import { readActions, setTarget } from '../../task/task';
import { runBatch } from '../batch';
import { localManifest, localPhysics, localReplayManifest, saveNew } from '../local';
import { openDynamics } from '../sidecar';
import {
  assembleEpisodes,
  assembleTask,
  batchRunOptions,
  configuredGateway,
  parseJobs,
  readInferenceMode,
  readPolicy,
  readStyle,
  seedList,
  settleTicksOf,
  timeLimit,
  type CliArgs,
  type CliHandler,
} from './common';

// The file a command takes: a recording, or for `target` the joint actions.
function inputFile({ op, file }: CliArgs) {
  if (!file) throw new InputError('/arguments', `Supply ${op === 'target' ? 'a joint actions file' : 'a recording'}`);
  return file;
}
// `batch`: every seed of each task run as `run` does, one process per episode.
async function batch(args: CliArgs) {
  const { values, file, extra, statedMode, gloveGrip } = args;
  const batchRun = batchRunOptions(),
    stop = values['end-after-success'];
  if (!file) throw new InputError('/arguments', 'Supply the task files');
  if (!values.out) throw new InputError('/arguments', 'Supply --out');
  readStyle(readPolicy(values.policy), values['teacher-style']);
  readInferenceMode(readPolicy(values.policy), statedMode);
  const devices = values.devices?.split(',');
  const spec = await localManifest(values.station);
  settleTicksOf(stop, spec.physicsHz);
  return runBatch([file, ...extra], spec, {
    out: values.out,
    run: [
      ...batchRun.flatMap((name) => {
        const value = (values as Record<string, unknown>)[name];
        return name === 'physics' || value === undefined || value === false
          ? []
          : value === true
            ? [`--${name}`]
            : [`--${name}`, String(value)];
      }),
      // Each episode is a run on one engine, which would choose its own grip. A batch that leaves the hands the
      // package's friction, since one of its engines applies no grip, says so to all of them.
      ...(values['glove-grip'] === undefined && !gloveGrip ? ['--glove-grip', 'off'] : []),
    ],
    physics: values.physics?.split(','),
    repeat: values.repeat === undefined ? undefined : Number(values.repeat),
    seeds: seedList(values.seeds),
    jobs: parseJobs(values.jobs),
    ...(devices && { devices }),
    motionSummary: values['motion-summary'],
    // An embedding program's batch runs its episodes through that program, where its rules are registered.
    entry: Bun.main,
  });
}
// `motion`: how the robot moved in a recording.
async function motion(args: CliArgs) {
  const file = inputFile(args);
  const input: unknown = await Bun.file(file).json();
  const spec = await localReplayManifest(input);
  const world = await localPhysics(spec);
  try {
    const { motionOf } = await import('../motion');
    return motionOf(world, readRecording(input, spec, readTrace));
  } finally {
    world.close();
  }
}
// `target`: the joint actions of a file with one more target.
async function target(args: CliArgs) {
  const { values } = args;
  const file = inputFile(args);
  const spec = await localManifest(values.station);
  if (!values.joint || values.rad === undefined || values.at === undefined)
    throw new InputError('/arguments', 'Supply --at, --joint and --rad');
  const horizonTicks = timeLimit(values, spec, 144000),
    actions = readActions(await Bun.file(file).json(), spec, horizonTicks);
  const command = { tick: Number(values.at), targets: { [values.joint]: Number(values.rad) } };
  return { ...actions, commands: setTarget(actions.commands, command, spec, horizonTicks) };
}
// `task` and `validate`: the task a command line assembles, alone or with its digest.
async function assembled(args: CliArgs) {
  const { task, taskHash } = await assembleTask(args);
  return args.op === 'task' ? task : { valid: true, taskHash, task };
}
// `run`: the episodes of a task under a teacher, the remote policy, joint actions or a teleop program, or with
// the robot held still.
async function run(args: CliArgs) {
  const { values, statedMode, gloveGrip } = args;
  const brand = remotePolicyBrand(),
    stop = values['end-after-success'];
  const { spec, task, horizonTicks, taskHash, seeds, ticks, chosen, style, actions, teleop } = await assembleEpisodes(args);
  const settleTicks = settleTicksOf(stop, spec.physicsHz, ticks === horizonTicks);
  if (values.record && (seeds.length !== 1 || ticks !== horizonTicks))
    throw new InputError('/record', 'Select one seed and run the complete episode to record it');
  const engine = values.physics;
  if (
    values.orchestrate ||
    values['verify-interval'] !== undefined ||
    values['max-subtask-time'] !== undefined ||
    values['max-subtasks'] !== undefined ||
    values['instruction-style'] !== undefined
  ) {
    if (chosen !== 'remote-policy') {
      throw new InputError('/orchestrate', `--orchestrate and its options apply only to --policy ${brand.id}`);
    }
    if (!values.orchestrate) {
      throw new InputError('/orchestrate', 'Pass --orchestrate to use orchestrator options');
    }
  }
  if (chosen === 'remote-policy') {
    const policyMode = readInferenceMode(chosen, statedMode);
    if (values.look !== undefined && values.renderer === undefined)
      throw new InputError('/look', 'A look applies to a run with --renderer');
    const policy = stationPolicy(spec);
    let url = values['model-url'],
      key = values['key-file'];
    if (values.model) {
      if (url || key) throw new InputError('/arguments', 'Choose either --model or --model-url with --key-file');
      const config = await configuredGateway();
      url = config.origin + '/models/' + values.model + '/policy';
      key = config.keyFile;
    }
    if (!url || !key)
      throw new InputError('/arguments', `${brand.label} requires --model, or --model-url and --key-file`);
    let orchestrateOpts: import('../remote-policy').RemotePolicyOrchestrateOptions | undefined;
    if (values.orchestrate) {
      const {
        agentReasoningLevels,
        agentServiceTiers,
        isAgentReasoningLevel,
        isAgentServiceTier,
      } = await import('../../vlm/config');
      const { isOrchestratorInstructionStyle, orchestratorInstructionStyles } = await import(
        '../../policy/remote-policy/orchestrator'
      );
      if (values.reasoning !== undefined && !isAgentReasoningLevel(values.reasoning)) {
        throw new InputError('/reasoning', `Expected one of ${agentReasoningLevels.join(', ')}`);
      }
      if (values['service-tier'] !== undefined && !isAgentServiceTier(values['service-tier'])) {
        throw new InputError('/service-tier', `Expected one of ${agentServiceTiers.join(', ')}`);
      }
      if (
        values['instruction-style'] !== undefined &&
        !isOrchestratorInstructionStyle(values['instruction-style'])
      ) {
        throw new InputError(
          '/instruction-style',
          `Expected one of ${orchestratorInstructionStyles.join(', ')}`
        );
      }
      const verifyIntervalSimS =
        values['verify-interval'] !== undefined ? Number(values['verify-interval']) : 4.0;
      if (!Number.isFinite(verifyIntervalSimS) || verifyIntervalSimS < 1.5 || verifyIntervalSimS > 60) {
        throw new InputError('/verify-interval', 'Expected seconds between 1.5 and 60');
      }
      const maxSubtaskSimS =
        values['max-subtask-time'] !== undefined ? Number(values['max-subtask-time']) : 16.0;
      if (!Number.isFinite(maxSubtaskSimS) || maxSubtaskSimS < 4 || maxSubtaskSimS > 120) {
        throw new InputError('/max-subtask-time', 'Expected seconds between 4 and 120');
      }
      const maxSubtasks = values['max-subtasks'] !== undefined ? Number(values['max-subtasks']) : 8;
      if (!Number.isSafeInteger(maxSubtasks) || maxSubtasks < 1 || maxSubtasks > 50) {
        throw new InputError('/max-subtasks', 'Expected an integer between 1 and 50');
      }
      const { listVlmModels, resolveHostVlmEndpoint } = await import('../vlm');
      const { readKey } = await import('../gateway');
      let explicitApiKey: string | undefined;
      if (values['vlm-key-file']) {
        explicitApiKey = await readKey(resolve(values['vlm-key-file']));
      } else if (values['vlm-key-env']) {
        explicitApiKey = Bun.env[values['vlm-key-env']]?.trim() || undefined;
        if (!explicitApiKey) {
          throw new InputError('/vlm-key-env', `Environment variable ${values['vlm-key-env']} is empty or unset`);
        }
      }
      const resolvedVlm = await resolveHostVlmEndpoint('agent', {
        baseUrl: values['vlm-base-url'],
        model: values['vlm-model'],
        apiKey: explicitApiKey,
        reasoning: values.reasoning,
        serviceTier: values['service-tier'],
      });
      if (!resolvedVlm) {
        throw new InputError(
          '/vlm',
          'No VLM configured for --orchestrate. Run "configure vlm --base-url URL --model MODEL" or pass --vlm-base-url and --vlm-model'
        );
      }
      const listed = await listVlmModels(resolvedVlm.baseUrl, resolvedVlm.apiKey).catch(() => undefined);
      const modelEntry = listed?.find((m) => m.id === resolvedVlm.model);
      orchestrateOpts = {
        baseUrl: resolvedVlm.baseUrl,
        modelId: resolvedVlm.model,
        apiKey: resolvedVlm.apiKey,
        modelEntry,
        reasoning: resolvedVlm.reasoning ?? 'high',
        serviceTier: resolvedVlm.serviceTier ?? 'fast',
        instructionStyle: values['instruction-style'],
        verifyIntervalSimS,
        maxSubtaskSimS,
        maxSubtasks,
      };
    }
    const { runRemotePolicy } = await import('../remote-policy');
    const { episodes, physics } = await runRemotePolicy(
      task,
      spec,
      policy,
      seeds,
      horizonTicks,
      ticks,
      url,
      key,
      values.record,
      engine,
      gloveGrip,
      policyMode,
      orchestrateOpts,
      stop === 'off' || ticks !== horizonTicks ? undefined : { settleTicks: settleTicks ?? 0 },
      values.renderer === undefined ? undefined : { id: values.renderer, look: values.look }
    );
    return {
      taskHash,
      horizonTicks,
      policy,
      ...(physics && { physics }),
      ...(gloveGrip && { gloveGrip }),
      modelSha256: spec.modelSha256,
      station: spec.station,
      physicsHz: spec.physicsHz,
      episodes,
    };
  }
  const world = await localPhysics(spec);
  let dynamics: Dynamics | undefined;
  try {
    dynamics = await openDynamics(engine, spec);
    const episodes = [];
    let policy;
    for (const seed of seeds) {
      const episode = openEpisode(world, task, seed, {
        policy: style === 'human' ? humanTeacherPolicy : chosen && policies.teacher,
        actions,
        teleop,
        horizonTicks,
        capture: Boolean(values.record),
        endAfterSuccess: settleTicks === undefined ? undefined : { settleTicks, waitForIdle: chosen === 'teacher' },
        dynamics,
        gloveGrip,
      });
      policy = episode.policy;
      episode.advance(ticks);
      if (!episode.done) {
        episodes.push({
          seed,
          tick: episode.tick,
          phase: episode.controller.phase,
          ...(episode.controller.steps && { steps: episode.controller.steps }),
          state: episode.sample(),
          contact: episode.measured,
        });
        continue;
      }
      if (values.record) await saveNew(values.record, JSON.stringify(episode.recording()) + '\n');
      episodes.push({
        ...episode.result(),
        phase: episode.controller.phase,
        ...(episode.controller.steps && { steps: episode.controller.steps }),
      });
    }
    return {
      taskHash,
      horizonTicks,
      policy,
      physics: (dynamics ?? world).backend,
      ...(gloveGrip && { gloveGrip }),
      modelSha256: spec.modelSha256,
      station: spec.station,
      physicsHz: spec.physicsHz,
      episodes,
    };
  } finally {
    dynamics?.close();
    world.close();
  }
}
// `replay`: drives a recording's targets again on the package it names, on its own engine or, to measure how far two
// engines part, on another.
async function replay(args: CliArgs) {
  const { record, physics } = args.values;
  const input: unknown = await Bun.file(inputFile(args)).json();
  const spec = await localReplayManifest(input);
  const source = readRecording(input, spec, readTrace);
  const recorded = source.physics?.id ?? defaultBackend,
    engine = physics ?? recorded;
  // The same commands through another engine are a measurement of the two, not a replay. So is a replay on an
  // engine that does not repeat itself to the last bit: it must reach the recorded outcome.
  const across = engine !== recorded,
    measured = across || source.physics?.repeatable === false;
  checkGripEngine(source.gloveGrip, engine);
  const world = await localPhysics(spec);
  let dynamics: Dynamics | undefined;
  try {
    dynamics = await openDynamics(engine, spec);
    const episode = replayEpisode(world, source, { dynamics });
    episode.advance(source.spec.horizonTicks);
    const recording = episode.recording();
    const comparison = compareRecording(source, recording, across);
    if (!comparison.matches && (!measured || (!across && !comparison.sameOutcome)))
      throw new InputError('/replay', `Trajectory differs: ${JSON.stringify(comparison)}`);
    if (record) await saveNew(record, JSON.stringify(recording) + '\n');
    return {
      horizonTicks: source.spec.horizonTicks,
      policy: source.policy,
      physics: (dynamics ?? world).backend,
      ...(across && { recordedPhysics: source.physics ?? world.backend }),
      ...(source.gloveGrip && { gloveGrip: source.gloveGrip }),
      modelSha256: spec.modelSha256,
      station: spec.station,
      physicsHz: spec.physicsHz,
      episodes: [
        {
          ...episode.result(),
          comparison,
          // Where the trajectories part, the recorded verdict stands beside the new one.
          ...(measured && { recorded: { success: source.result.success, reason: source.result.reason } }),
        },
      ],
    };
  } finally {
    dynamics?.close();
    world.close();
  }
}
export const handlers: Record<string, CliHandler> = {
  batch,
  motion,
  replay,
  target,
  task: assembled,
  validate: assembled,
  run,
};
