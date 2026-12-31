import { dirname, resolve } from 'node:path';
import { isRemotePolicyId, remotePolicyBrand } from '../../policy/remote-policy/registry';
import type { RemotePolicyInferenceMode } from '../../policy/remote-policy/run';
import { fingerprint, InputError, ticksFromSeconds, type Workcell } from '../../sim/contract';
import { checkGripEngine, chooseGloveGrip, type GloveGrip } from '../../physics/glove-grip';
import { resolveScene } from '../../sim/scene';
import { readTeacherStyle } from '../../task/teachers/source';
import { readTeleopProgram, type TeleopProgram } from '../../task/teleop';
import { readActions, resolveTask, robotOf, seedsOf, withTaskPrompt, type Actions } from '../../task/task';
import { jobsOf } from '../batch';
import { installation, localManifest, sceneLoader } from '../local';

// What the commands of the command line share: the options it takes, the readers of what several commands state,
// and the task a run, a capture and a validation assemble. The command line's router and every command module
// import this, and it imports neither.

// The options a command line may state, beside those the brand names its mode and its gateway origin by.
export const cliOptions = {
  'viewport-renderer': { type: 'string' },
  task: { type: 'string' },
  width: { type: 'string' },
  height: { type: 'string' },
  port: { type: 'string' },
  station: { type: 'string' },
  scene: { type: 'string' },
  success: { type: 'string' },
  model: { type: 'string' },
  'model-url': { type: 'string' },
  orchestrate: { type: 'boolean' },
  'verify-interval': { type: 'string' },
  'max-subtask-time': { type: 'string' },
  'max-subtasks': { type: 'string' },
  'instruction-style': { type: 'string' },
  'key-file': { type: 'string' },
  'key-env': { type: 'string' },
  'vlm-base-url': { type: 'string' },
  'vlm-model': { type: 'string' },
  'vlm-key-file': { type: 'string' },
  'vlm-key-env': { type: 'string' },
  role: { type: 'string' },
  'no-check': { type: 'boolean' },
  seed: { type: 'string' },
  policy: { type: 'string' },
  'teacher-style': { type: 'string' },
  actions: { type: 'string' },
  teleop: { type: 'string' },
  physics: { type: 'string' },
  'glove-grip': { type: 'string' },
  prompt: { type: 'string' },
  record: { type: 'string' },
  ticks: { type: 'string' },
  'time-limit': { type: 'string' },
  'end-after-success': { type: 'string' },
  at: { type: 'string' },
  strip: { type: 'string' },
  joint: { type: 'string' },
  rad: { type: 'string' },
  out: { type: 'string' },
  view: { type: 'string' },
  eye: { type: 'string' },
  'look-at': { type: 'string' },
  renderer: { type: 'string' },
  look: { type: 'string' },
  devices: { type: 'string' },
  jobs: { type: 'string' },
  repeat: { type: 'string' },
  seeds: { type: 'string' },
  'motion-summary': { type: 'boolean' },
  tolerance: { type: 'string' },
  cohort: { type: 'string' },
  baseline: { type: 'string' },
  tier: { type: 'string' },
  rounds: { type: 'string' },
  compare: { type: 'string' },
  'time-scale': { type: 'string' },
  'drift-policy': { type: 'string' },
  reasoning: { type: 'string' },
  'service-tier': { type: 'string' },
  'max-turns': { type: 'string' },
  'base-url': { type: 'string' },
  url: { type: 'string' },
  headless: { type: 'boolean' },
  frames: { type: 'string' },
  wait: { type: 'string' },
  'wait-s': { type: 'string' },
  crop: { type: 'string' },
  side: { type: 'string' },
  code: { type: 'string' },
  category: { type: 'string' },
  search: { type: 'string' },
  place: { type: 'string', multiple: true },
  inside: { type: 'string', multiple: true },
  objects: { type: 'string' },
  from: { type: 'string' },
  id: { type: 'string' },
  'task-prompt': { type: 'string' },
  image: { type: 'string' },
  style: { type: 'string' },
  help: { type: 'boolean', short: 'h' },
} as const;
type OptionValue<Option> = Option extends { type: 'boolean' }
  ? boolean
  : Option extends { multiple: true }
    ? string[]
    : string;
// The options a command line stated, by name.
export type CliValues = { -readonly [Name in keyof typeof cliOptions]?: OptionValue<(typeof cliOptions)[Name]> };
// What a command runs with: its name, the file and the further arguments after it, the options stated, the brand's
// gateway origin and mode under whichever of their names, and the grip of the hands the options choose.
export interface CliArgs {
  op: string;
  file: string | undefined;
  extra: string[];
  values: CliValues;
  statedOrigin: string | undefined;
  statedMode: string | undefined;
  gloveGrip: GloveGrip | undefined;
}
// One command of the command line. What it resolves with is printed as one line of JSON.
export type CliHandler = (args: CliArgs) => Promise<unknown>;

// The options a command line names the remote policy's mode and gateway origin by: one per id the brand accepts.
export const brandOptions = (suffix: 'mode' | 'origin') =>
  remotePolicyBrand().aliases.map((alias) => `${alias}-${suffix}`);
// The value of the brand option a command line states, under whichever of its names.
export const brandValue = (values: Record<string, unknown>, suffix: 'mode' | 'origin') => {
  const stated = brandOptions(suffix).filter((name) => values[name] !== undefined);
  if (stated.length > 1) throw new InputError('/arguments', `Choose one of --${stated.join(', --')}`);
  return stated.length ? (values[stated[0]] as string) : undefined;
};
// What assembles a task beside its file or in place of one.
export const assemblyOptions = ['station', 'scene', 'success', 'prompt'] as const;
// The options of `run` a batch passes to each of its episodes.
export const batchRunOptions = () =>
  [
    ...assemblyOptions,
    'policy',
    'teacher-style',
    'actions',
    'teleop',
    'physics',
    'glove-grip',
    'time-limit',
    'end-after-success',
    'model',
    'model-url',
    'key-file',
    ...brandOptions('mode'),
    'renderer',
    'look',
    'orchestrate',
    'verify-interval',
    'max-subtask-time',
    'max-subtasks',
    'instruction-style',
    'vlm-base-url',
    'vlm-model',
    'vlm-key-file',
    'vlm-key-env',
    'reasoning',
    'service-tier',
  ] as const;
// The grip of the hands a command line chooses. A grip an engine it names cannot apply is refused before a batch
// writes anything or an engine starts.
export function chosenGrip(values: CliValues): GloveGrip | undefined {
  const engines = values.physics?.split(',') ?? [];
  const gloveGrip = chooseGloveGrip(values['glove-grip'], engines, installation().defaultGloveGrip);
  for (const engine of engines) checkGripEngine(gloveGrip, engine);
  return gloveGrip;
}
// A range FROM-TO, or seeds separated by commas.
export const seedList = (text?: string) =>
  text?.split(',').flatMap((part) => {
    const [from, to = from] = part.split('-').map(Number);
    return Number.isSafeInteger(from) && Number.isSafeInteger(to) && to >= from && to - from < 100000
      ? Array.from({ length: to - from + 1 }, (_, i) => from + i)
      : [NaN];
  });
export function parseJobs(value?: string) {
  return value === 'auto' ? 'auto' : jobsOf(Number(value ?? 1), 1);
}

export function settleTicksOf(value: string | undefined, physicsHz: number, complete = true) {
  if (value !== undefined && !complete)
    throw new InputError('/end-after-success', 'Only a complete episode can stop on success');
  if (value === undefined || value === 'off') return undefined;
  const seconds = Number(value);
  const ticks = Math.round(seconds * physicsHz);
  if (!value.trim() || seconds < 0 || !Number.isSafeInteger(ticks))
    throw new InputError('/end-after-success', 'Expected nonnegative seconds or off');
  return ticks;
}
// The policy a run chose, or none. The remote policy goes by any id the brand accepts.
export function readPolicy(value: string | undefined): 'teacher' | 'remote-policy' | undefined {
  if (value === undefined || value === 'teacher') return value;
  if (isRemotePolicyId(value)) return 'remote-policy';
  throw new InputError(
    '/policy',
    `Choose teacher or ${remotePolicyBrand().id}. Without a policy the robot plays --actions, or holds still`
  );
}
// The style of a run's teacher, or none for a run without one.
export function readStyle(policy: ReturnType<typeof readPolicy>, option: string | undefined) {
  if (policy === 'teacher') return readTeacherStyle(option, Bun.env.YMIR_TEACHER_STYLE);
  if (option !== undefined) throw new InputError('/teacher-style', 'A style applies only to --policy teacher');
}
export function readInferenceMode(
  policy: ReturnType<typeof readPolicy>,
  option: string | undefined
): RemotePolicyInferenceMode {
  if (option === undefined) return 'sync';
  const { id } = remotePolicyBrand();
  if (policy !== 'remote-policy') throw new InputError(`/${id}-mode`, `--${id}-mode applies only to --policy ${id}`);
  if (option === 'sync' || option === 'async') return option;
  throw new InputError(`/${id}-mode`, 'Choose sync or async');
}
// The gateway a `configure` saved, which `models` and a run with --model call.
export async function configuredGateway() {
  const { savedGateway } = await import('../gateway');
  const config = await savedGateway();
  if (!config)
    throw new InputError(
      '/configure',
      `Configure the gateway first with configure --${remotePolicyBrand().id}-origin WSS_ORIGIN --key-file FILE`
    );
  return config;
}
// The horizon --time-limit states in ticks of the station, or the one given without it.
export const timeLimit = (values: CliValues, spec: Workcell, fallback: number) =>
  values['time-limit'] === undefined ? fallback : ticksFromSeconds(Number(values['time-limit']), spec.physicsHz);
// The task a command line assembles: a task file, a scene with the rest given here, or both, where what is given
// here replaces what the file states.
export async function assembleTask({ file, values }: CliArgs) {
  const spec = await localManifest(values.station);
  const directory = file ? dirname(resolve(file)) : process.cwd();
  const base: Record<string, unknown> = file
    ? await Bun.file(file).json()
    : { schemaVersion: 1, id: 'scene', robot: robotOf(spec), episodes: { seeds: [Number(values.seed ?? 0)] } };
  if (values.scene !== undefined) {
    const found = sceneLoader(process.cwd())(values.scene);
    if (!found) throw new InputError('/scene', `Unknown scene ${values.scene}. scene list gives the names`);
    base.scene = resolveScene(found.scene, found.load);
    if (!file) base.id = (base.scene as { id?: string }).id ?? 'scene';
  } else if (!file) throw new InputError('/arguments', 'Supply a task file or --scene');
  if (values.success !== undefined)
    base.success = values.success.startsWith('@') ? await Bun.file(values.success.slice(1)).json() : JSON.parse(values.success);
  const task = withTaskPrompt(resolveTask(base, spec, sceneLoader(directory)), values.prompt);
  const horizonTicks = timeLimit(values, spec, task.horizonTicks);
  const taskHash = await fingerprint(task);
  return { spec, task, horizonTicks, taskHash };
}
// What a run or a capture advances of the task it assembles: the seeds, how far, the policy and its style, and the
// actions or the teleop program the robot plays without one.
export async function assembleEpisodes(args: CliArgs) {
  const { op, values, statedMode } = args;
  const assembled = await assembleTask(args);
  const { spec, task, horizonTicks } = assembled;
  const brand = remotePolicyBrand();
  const seeds = values.seed !== undefined ? [Number(values.seed)] : seedsOf(task);
  const ticks = values.ticks === undefined ? (op === 'capture' ? 0 : horizonTicks) : Number(values.ticks);
  if (
    !Number.isSafeInteger(ticks) ||
    ticks < 0 ||
    ticks > horizonTicks ||
    seeds.some((s) => !seedsOf(task).includes(s))
  )
    throw new InputError('/arguments', 'Expected a seed of the task and a tick within the episode');
  const chosen = readPolicy(values.policy),
    style = readStyle(chosen, values['teacher-style']);
  if (
    chosen !== 'remote-policy' &&
    (values.model || values['model-url'] || values['key-file'] || statedMode || values.renderer || values.look)
  )
    throw new InputError('/arguments', `Model, key, --${brand.id}-mode and --renderer apply only to ${brand.label}`);
  if (chosen && (values.actions !== undefined || values.teleop !== undefined))
    throw new InputError('/arguments', 'Choose a policy, --actions, or --teleop, not more than one');
  if (values.actions !== undefined && values.teleop !== undefined)
    throw new InputError('/arguments', 'Choose --actions or --teleop, not both');
  const actions: Actions | undefined =
    values.actions === undefined ? undefined : readActions(await Bun.file(values.actions).json(), spec, horizonTicks);
  const teleop: TeleopProgram | undefined =
    values.teleop === undefined ? undefined : readTeleopProgram(await Bun.file(values.teleop).json());
  return { ...assembled, seeds, ticks, chosen, style, actions, teleop };
}
