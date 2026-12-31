import { isViewportRenderer, viewportRenderers } from '../web/viewport';
import { parseArgs } from 'node:util';
import { dirname, resolve } from 'node:path';
import { examples } from '../../examples';
import { readTrace } from '../policy/remote-policy/recording';
import { isRemotePolicyId, remotePolicyBrand, remotePolicyProfile } from '../policy/remote-policy/registry';
import { RemotePolicyFailure, type RemotePolicyInferenceMode } from '../policy/remote-policy/run';
import {
  assetOf,
  catalogEntry,
  defaultStation,
  fingerprint,
  humanTeacherPolicy,
  InputError,
  policies,
  stationPolicy,
  readStation,
  ticksFromSeconds,
  type Vec3,
} from '../sim/contract';
import { goalSchemas } from '../sim/goal';
import { defaultBackend, physicsBackends, type Dynamics } from '../physics/backend';
import { checkGripEngine, chooseGloveGrip } from '../physics/glove-grip';
import { compareRecording, readRecording } from '../sim/recording';
import { rules } from '../sim/rules';
import { resolveScene } from '../sim/scene';
import { checkStart } from '../task/check';
import { openEpisode, replayEpisode } from '../task/open';
import { readTeacherStyle } from '../task/teachers/source';
import { readTeleopProgram, type TeleopProgram } from '../task/teleop';
import {
  builtinScenes,
  readActions,
  readSceneFile,
  resolveTask,
  robotOf,
  seedsOf,
  setTarget,
  taskSchema,
  withTaskPrompt,
  type Actions,
} from '../task/task';
import { jobsOf, runBatch } from './batch';
import { cliCommand, cliCommands, loadHostExtensions, replayHandler, type CliContext } from './cli-registry';
import {
  installation,
  localManifest,
  localPhysics,
  localReplayManifest,
  root,
  saveNew,
  sceneLoader,
  workcellDir,
  workcellProfile,
} from './local';
import { getOfflineRenderer, offlineRenderers, policyRenderers } from './render-registry';
import { openDynamics } from './sidecar';

// The options a command line names the remote policy's mode and gateway origin by: one per id the brand accepts.
const brandOptions = (suffix: 'mode' | 'origin') => remotePolicyBrand().aliases.map((alias) => `${alias}-${suffix}`);
// The value of the brand option a command line states, under whichever of its names.
const brandValue = (values: Record<string, unknown>, suffix: 'mode' | 'origin') => {
  const stated = brandOptions(suffix).filter((name) => values[name] !== undefined);
  if (stated.length > 1) throw new InputError('/arguments', `Choose one of --${stated.join(', --')}`);
  return stated.length ? (values[stated[0]] as string) : undefined;
};
// A range FROM-TO, or seeds separated by commas.
const seedList = (text?: string) =>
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
// What `sim help` prints: the commands, with those a program registered and those its renderers add, and what a run
// may name, as the brand and the registries in effect state it.
function help() {
  const { id, label, traceKey } = remotePolicyBrand(),
    { stations } = installation(),
    renderers = policyRenderers(),
    offline = offlineRenderers();
  return {
  commands: {
    schema: 'JSON Schema for a task, with the scenes, the success rules and the actions a run takes',
    scene:
      'scene list | scene inspect NAME|FILE.json | scene validate FILE.json [--station NAME] | scene build [--place NAME@X,Y[,YAW_DEG] ...] [--inside ITEM:CONTAINER ...] [--objects A,B,...] [--prompt TEXT] [--from FILE.json] [--id ID] [--task-prompt TEXT] [--model NAME] [--base-url URL] [--key-file FILE] [--station NAME] [--out NEW.json] | scene check FILE.json [FILE.json ...] [--station NAME] [--seeds FROM-TO] [--ticks N]: list, inspect, validate, build (deterministically or with the configured VLM scene composer), or check scenes. A catalog NAME given again in --place or --objects places one more instance of it, named NAME_2, NAME_3, ...',
    object:
      'object list [--station NAME] [--category all|container|articulated|fixed|props] [--search QUERY] | object check [NAME ...] [--station NAME] [--tolerance METERS]: lists catalog objects with dimensions and traits, or compares what each object draws with what it collides with',
    rule: 'rule list | rule schema TYPE: the success rules, each with whether it is built in, or the JSON Schema of one rule\'s goal',
    prompt:
      'prompt rewrite [TASK.json] [--prompt TEXT] [--image FILE.jpg|png] [--style concise|dense] [--seed N] [--station NAME] [--model NAME] [--base-url URL] [--key-file FILE] [--out NEW.json]: rewrites a task prompt from a first-frame head-camera image using the configured VLM rewrite role (capturing tick 0 of TASK.json automatically when --image is omitted)',
    task: 'task [TASK.json] with the options of run that assemble a task: prints the assembled task, which run takes as a file',
    inspect: 'inspect [--station NAME] for the installation, camera, joints, environments and catalog',
    validate: 'validate [TASK.json] [--station NAME] [--scene NAME|FILE.json] [--success JSON|@FILE] [--prompt TEXT]',
    target:
      'target ACTIONS.json [--station NAME] [--time-limit SECONDS] --at TICK --joint NAME --rad VALUE (prints the joint actions with that target)',
    run: `run [TASK.json] [--station NAME] [--scene NAME|FILE.json] [--success JSON|@FILE] [--prompt TEXT] [--policy teacher|${id}] [--teacher-style baseline|human] [--actions ACTIONS.json] [--teleop TELEOP.json] [--physics ENGINE] [--glove-grip high|strong|SLIDE,TORSION,ROLL|off] [--end-after-success SECONDS|off] [--model NAME | --model-url WSS --key-file FILE] [--${id}-mode sync|async]${renderers.length ? ` [--renderer ${renderers.join('|')} [--look NAME]]` : ''} [--orchestrate [--vlm-model NAME] [--vlm-base-url URL] [--vlm-key-file FILE | --vlm-key-env VAR] [--reasoning LEVEL] [--service-tier TIER] [--instruction-style concise|primary_action|dense_description] [--verify-interval SECONDS] [--max-subtask-time SECONDS] [--max-subtasks N]] [--seed N] [--time-limit SECONDS] [--ticks N] [--record NEW.json]: a task file, or a scene with the rest given here, and what a file states is replaced by what is given here. Without a policy the robot plays the actions or atomic teleop program, or holds still. Without a success rule the run reports no verdict. --end-after-success stops a full run the given number of simulation seconds after first success, waiting for a teacher to finish moving. The default is 0 for ${label} and off otherwise. --glove-grip sets the friction of the hands against objects, on mujoco-wasm alone, and the recording keeps it. The default is high on mujoco-wasm and off where --physics names another engine. off keeps the package friction. --${id}-mode async enables Dual-Phase Async (2.5 Hz, P=2) on T-Canvas 448×384 block_state models and falls back to sync otherwise. --orchestrate drives ${label} through the Pi high-level VLM planner and multi-frame temporal verifier.${renderers.length ? ` --renderer draws what ${label} sees with a registered policy renderer in place of the workbench, on the host's own world and the engine --physics names, and --look names the look it draws.` : ''} --teacher-style human moves a teacher at a person's pace, along arches and with a free arm that sways, differently for each seed, and the policy of the result and the recording names the style. Without the option YMIR_TEACHER_STYLE gives the style. The style is baseline unless given`,
    batch:
      `batch TASK.json [TASK.json ...] --out NEW_DIRECTORY [--jobs N|auto] [--devices NAME,NAME] [--physics ENGINE,ENGINE] [--repeat N] [--seeds FROM-TO] [--motion-summary] [--end-after-success SECONDS|off] and the options of run but --seed, --ticks and --record: runs every seed of each task as run does, one process per episode and N at a time, records each and writes summary.json with the counts, the success rate and its 95 % interval. N is 1 unless given, and auto is one per processor, up to the number of episodes. --devices shares the named devices among the episodes of an engine that integrates on a GPU: they run one per device at a time, each told its device in YMIR_PHYSICS_DEVICE, beside the N episodes of the other engines. --physics with several engines runs every episode on each and compares the others with the first: the verdicts that agree and the largest difference in each number of the result. --seeds runs those seeds in place of the ones each task lists, for a task that lists bare seeds, to see a policy over more starts. --repeat runs an episode N times where a run does not repeat itself, on an engine that says so or with ${label}. --motion-summary measures each recording that reached a verdict as motion does and adds the peaks, the drops and the farthest an untouched object moved to its result, and the largest of each to its task and engine`,
    configure:
      `configure --${id}-origin WSS_ORIGIN --key-file FILE checks the key against the gateway, then saves the origin and key path for models, run --model and serve. configure vlm --base-url URL --model MODEL [--key-file FILE | --key-env VAR] [--reasoning LEVEL] [--service-tier TIER] [--no-check] saves an OpenAI-compatible VLM endpoint to ~/.config/ymir/vlm.json; configure vlm show | test | role --role agent|scene|rewrite [--model MODEL] | clear inspects, tests, overrides a feature model, or clears it`,
    models: 'models lists the configured gateway models this key may call, loaded or not, without starting any',
    renderer: 'renderer inspect probes browser graphics and lists viewport renderers, with the offline and policy renderers a program registered',
    ...(offline.length && {
      render: `render RECORDING.json --renderer ${offline.join('|')} [--out NEW] [--width W --height H] [--view NAME] [--look NAME] draws a recording with a registered offline renderer and prints what the renderer reports`,
    }),
    'bench-view': 'bench-view --renderer NAME --task TASK.json --out NEW_DIRECTORY [--rounds N] [--width W --height H] [--seed N] measures workbench presentation in Chrome',
    serve:
      `serve [--station NAME] [--viewport-renderer webgl|webgpu] [--glove-grip GRIP] [--port N] [--${id}-origin WSS_ORIGIN --key-file FILE] [--vlm-base-url URL [--vlm-model MODEL] [--vlm-key-file FILE | --vlm-key-env VAR]] relays ${label} and VLM through the configured endpoints unless overridden on the command line (or via YMIR_VLM_* env vars). The runs of that page take the glove grip as run does, high by default, and the printed URL carries a stated one. An external agent drives the robot of the open page over MCP at /mcp, printed as mcpUrl, and reads how from /agent/skill.md, printed as skillUrl`,
    replay:
      'replay RECORDING.json [--record NEW.json] [--physics ENGINE] uses the recorded station and replays on the physics engine the recording names. --physics drives its commands through another engine and reports how far the two part',
    capture:
      'capture [TASK.json] --out NEW.png [--station NAME] [--scene NAME|FILE.json] [--policy teacher] [--teacher-style baseline|human] [--actions ACTIONS.json] [--glove-grip GRIP] [--time-limit SECONDS] [--ticks N] [--seed N] [--view head|orbit] [--viewport-renderer webgl|webgpu --width W --height H] [--eye X,Y,Z --look-at X,Y,Z] [--strip TICK,TICK,...]: one frame of the workbench after --ticks, or with --strip the frames at those ticks as one image, each labelled with its time and the teacher phase, to look over a whole run at once. --eye and --look-at place the orbit view, so they take --view orbit, and a negative first coordinate is written --eye=-0.3,0,1. The orbit view always shows a decorative torso and head housing, which is no part of the robot: physics and the head view never include it',
    motion:
      'motion RECORDING.json measures how the robot moved in a recording, to judge a demonstration beside its verdict: for each hand the path, peak speed and acceleration of the wrist and the peak joint speeds, each with the time it occurs at, and for each object how far and how fast it moved, whether the robot touched it, when it was let go and how far it then dropped',
    bench:
      'bench run --out NEW_DIRECTORY [--physics ENGINE] [--rounds N] [--cohort FILE.json] times the quick episodes of a cohort on one engine, mujoco-wasm unless given, N rounds each, 5 unless given: a process from launch to exit that advances one tick, each case advanced in this process in microseconds per tick with the share of each stage of a tick, and one complete recorded run of the longest case from launch to exit. It writes result.json with every round, the host, the engine build, the commit and the digest of each motion. bench report RESULT.json [--compare BASE.json] gives a result as rows of median, range and spread, and beside a base the change of each median, marked where it exceeds 5% and the rounds of the two do not overlap. notComparable lists a host, an engine or the task of a case that differs between the two, and such rows get no change. A bench reports and sets no verdict',
    teleop:
      'teleop schema prints the ymir-ir@1 Manipulation IR JSON Schema. teleop skill [--url URL] prints, as Markdown, the SKILL.md that tells an external agent how to drive the robot over MCP at URL, http://127.0.0.1:4316/mcp unless given. teleop serve TASK.json [--port N] [--seed N] [--time-scale R] [--drift-policy continue|abort] [--headless] starts the real-time teleoperation server alongside the Ymir Workbench (or headless API-only), and serves MCP for that session at /mcp, printed as mcpUrl, and the skill for it at /agent/skill.md, printed as skillUrl. teleop compile [PROGRAM.json|SCRIPT.js] [--code JS] [--task TASK.json | --url URL] [--seed N] runs static verification and kinematic dry-run passes. teleop observe [--url URL] [--frames N] [--wait-s S] [--crop X1,Y1,X2,Y2] [--out DIR] inspects a live session. teleop exec [PROGRAM.json|SCRIPT.js] [--code JS] [--url URL] [--wait done|S] [--frames N] compiles and executes a ymir-ir@1 program or JS frontend script. teleop stop [--side left|right|both] [--url URL] halts active motion. teleop agent TASK.json [--model NAME] [--base-url URL] [--reasoning auto|off|minimal|low|medium|high|xhigh] [--service-tier auto|default|flex|priority|fast|ultrafast] [--drift-policy continue|abort] [--time-scale R] [--max-turns N] [--seed N] [--port N] [--record OUT.json] [--out REPORT.json] runs the Pi coding-agent extension against a live session',
    e2e:
      'e2e check --out NEW_DIRECTORY [--tier quick|full] [--physics ENGINE,ENGINE] [--cohort FILE.json] [--baseline DIRECTORY] [--jobs N] runs the cases of a cohort, tests/e2e/cohort.json unless given, one process per case, and compares what each came to with the reference of its engine, within the tolerance the cohort states for lengths, angles and ticks: the verdict, the numbers of the success rule and where every object and joint ended. It passes, and exits 0, only when every case of the tier ran, ended as the cohort expects and is identical or within the tolerance; a case that changed lists what lies beyond it, and one within it the digests that differ of the targets admitted, the targets held, the motion and the contacts. quick runs the cases the cohort marks, full all of them, and the engine is mujoco-wasm unless given. e2e calibrate --out NEW_DIRECTORY [--physics ENGINE,ENGINE] [--cohort FILE.json] [--jobs N] runs every case twice and writes a candidate reference per engine under the output directory, which replaces a tracked reference only when copied over it. e2e compare BEFORE_DIRECTORY AFTER_DIRECTORY reads the recordings of two checks and gives, case by case, the first tick at which they differ and how far they part',
    // The commands a program registered, each as it describes itself.
    ...Object.fromEntries(Object.entries(cliCommands()).map(([name, command]) => [name, command.help])),
  },
  // What every command takes, and the workcell profile in effect.
  options: {
    workcell:
      '--workcell NAME|PROFILE.json names the workcell profile of the command and of the processes it starts, in place of YMIR_WORKCELL_PROFILE: a name among the profile directories, or the path of a profile.json. The prepared packages must be of that profile',
  },
  workcell: workcellProfile().name,
  policies: { ...policies, [traceKey]: remotePolicyProfile(stations[defaultStation(installation())]?.controller ?? '')?.policy },
  // The engine that integrates a run.
  physics: physicsBackends(),
  viewportRenderers,
  ...(offline.length && { offlineRenderers: offline }),
  ...(renderers.length && { policyRenderers: renderers }),
  [`${traceKey}ProfilesByStation`]: Object.fromEntries(
    Object.entries(stations).flatMap(([id, station]) =>
      station.controller ? [[id, stationPolicy({ station: { id, ...station } })]] : []
    )
  ),
  stations,
  examples: examples.map((e) => e.path),
  };
}
async function configuredGateway() {
  const { savedGateway } = await import('./gateway');
  const config = await savedGateway();
  if (!config)
    throw new InputError(
      '/configure',
      `Configure the gateway first with configure --${remotePolicyBrand().id}-origin WSS_ORIGIN --key-file FILE`
    );
  return config;
}
async function main(argv: string[]) {
  const { values, positionals } = parseArgs({
    args: argv,
    allowPositionals: true,
    strict: true,
    options: {
      ...Object.fromEntries([...brandOptions('mode'), ...brandOptions('origin')].map((name) => [name, { type: 'string' as const }])),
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
    },
  });
  const [op, file, ...extra] = positionals;
  if (!op || values.help || op === 'help') return help();
  const stations = installation().stations,
    brand = remotePolicyBrand();
  const modeOptions = brandOptions('mode'),
    originOptions = brandOptions('origin');
  const statedOrigin = brandValue(values, 'origin'),
    statedMode = brandValue(values, 'mode');
  // What assembles a task beside its file or in place of one.
  const assembly = ['station', 'scene', 'success', 'prompt'] as const;
  // The options of `run` a batch passes to each of its episodes.
  const batchRun = [
    ...assembly,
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
    ...modeOptions,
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
  const allowed: Record<string, string[]> = {
    schema: [],
    inspect: ['station'],
    scene: ['station', 'seeds', 'ticks', 'place', 'inside', 'objects', 'from', 'id', 'prompt', 'task-prompt', 'model', 'base-url', 'key-file', 'out'],
    rule: [],
    prompt: ['prompt', 'image', 'style', 'seed', 'station', 'model', 'base-url', 'key-file', 'out'],
    object: ['station', 'tolerance', 'category', 'search'],
    validate: [...assembly],
    task: [...assembly, 'seed'],
    target: ['at', 'joint', 'rad', 'time-limit', 'station'],
    configure: [...originOptions, 'key-file', 'key-env', 'base-url', 'model', 'role', 'reasoning', 'service-tier', 'no-check'],
    models: [],
    renderer: [],
    'bench-view': ['task', 'renderer', 'out', 'width', 'height', 'seed', 'rounds'],
    serve: [
      'viewport-renderer', ...originOptions, 'key-file', 'vlm-base-url', 'vlm-model', 'vlm-key-file', 'vlm-key-env',
      'reasoning', 'service-tier', 'port', 'station', 'glove-grip',
    ],
    run: [...batchRun, 'seed', 'record', 'ticks'],
    replay: ['record', 'physics'],
    batch: [...batchRun, 'out', 'jobs', 'devices', 'repeat', 'seeds', 'motion-summary'],
    // Present where a program registered an offline renderer.
    ...(offlineRenderers().length && { render: ['renderer', 'out', 'width', 'height', 'view', 'look'] }),
    capture: ['viewport-renderer', 'width', 'height', ...assembly, 'seed', 'ticks', 'time-limit', 'out', 'view', 'eye', 'look-at', 'policy', 'teacher-style', 'actions', 'strip', 'glove-grip'],
    motion: [],
    e2e: ['cohort', 'baseline', 'tier', 'physics', 'jobs', 'out'],
    bench: ['cohort', 'physics', 'rounds', 'out', 'compare'],
    teleop: [
      'port', 'seed', 'station', 'time-scale', 'drift-policy', 'model', 'base-url', 'reasoning', 'service-tier', 'max-turns',
      'record', 'out', 'url', 'headless', 'task', 'frames', 'wait', 'wait-s', 'crop', 'side', 'code',
    ],
  };
  if (
    (extra.length && !['batch', 'scene', 'rule', 'object', 'prompt', 'e2e', 'bench', 'teleop', 'configure'].includes(op)) ||
    !Object.hasOwn(allowed, op) ||
    Object.keys(values).some((key) => !allowed[op].includes(key))
  )
    throw new InputError('/arguments', 'Unknown operation, option or extra argument');
  const stop = values['end-after-success'];
  const engines = values.physics?.split(',') ?? [];
  const gloveGrip = chooseGloveGrip(values['glove-grip'], engines, installation().defaultGloveGrip);
  // Refused before a batch writes anything or an engine starts.
  for (const engine of engines) checkGripEngine(gloveGrip, engine);
  if (op === 'teleop') {
    const mode = file;
    if (!mode || !['schema', 'skill', 'serve', 'compile', 'observe', 'exec', 'stop', 'agent'].includes(mode))
      throw new InputError('/arguments', 'Use teleop schema|skill|serve|compile|observe|exec|stop|agent ...');

    if (mode === 'schema') {
      const { ManipulationIRSchema } = await import('../ir/schema');
      return ManipulationIRSchema;
    }

    if (mode === 'skill') {
      const { agentSkill } = await import('../agent/skill');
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
        const { TeleopSession } = await import('./teleop-daemon');
        const session = new TeleopSession(world, {
          task,
          taskName: typeof rawTask?.name === 'string' ? rawTask.name : values.task,
          seed,
          realtime: false,
          render: false,
        });
        try {
          return await session.compile(payload as { program?: import('../ir/schema').ManipulationIR; code?: string });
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
    const { TeleopSession, serveTeleopDaemon } = await import('./teleop-daemon');

    if (mode === 'serve') {
      if (!values.headless) {
        const { build } = await import('./build');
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

    const { runPiTeleopAgent } = await import('../agent/ymir-pi-extension');
    const {
      agentReasoningLevels,
      agentServiceTiers,
      isAgentReasoningLevel,
      isAgentServiceTier,
    } = await import('../vlm/config');
    if (values.reasoning !== undefined && !isAgentReasoningLevel(values.reasoning)) {
      throw new InputError('/reasoning', `Expected one of ${agentReasoningLevels.join(', ')}`);
    }
    if (values['service-tier'] !== undefined && !isAgentServiceTier(values['service-tier'])) {
      throw new InputError('/service-tier', `Expected one of ${agentServiceTiers.join(', ')}`);
    }
    const { resolveHostVlmEndpoint } = await import('./vlm');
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
        reasoning: (values.reasoning as import('../vlm/config').AgentReasoningLevel | undefined) ?? resolvedVlm?.reasoning,
        serviceTier: (values['service-tier'] as import('../vlm/config').AgentServiceTier | undefined) ?? resolvedVlm?.serviceTier,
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
  if (op === 'renderer') {
    if (file !== 'inspect') throw new InputError('/arguments', 'Use renderer inspect');
    const { inWorkbench } = await import('./browser');
    const browser = await inWorkbench((page) =>
      page.evaluate(async () => {
        const adapter = await navigator.gpu?.requestAdapter();
        return {
          agent: navigator.userAgent,
          webgl: !!document.createElement('canvas').getContext('webgl2'),
          webgpu: !!adapter,
          vendor: adapter?.info.vendor,
        };
      })
    );
    // What a program registered beside the workbench's view, each offline renderer with what it reports of itself.
    const offline = Object.fromEntries(
      await Promise.all(offlineRenderers().map(async (id) => [id, (await getOfflineRenderer(id)!.inspect?.()) ?? {}]))
    );
    return {
      browser,
      viewportRenderers,
      ...(offlineRenderers().length && { offlineRenderers: offline }),
      ...(policyRenderers().length && { policyRenderers: policyRenderers() }),
    };
  }
  if (op === 'render') {
    const renderer = values.renderer === undefined ? undefined : getOfflineRenderer(values.renderer);
    const size = (value: string | undefined) => (value === undefined ? undefined : Number(value));
    const [width, height] = [size(values.width), size(values.height)];
    if (
      !file ||
      !renderer ||
      [width, height].some((n) => n !== undefined && !(Number.isSafeInteger(n) && n >= 1 && n <= 8192))
    )
      throw new InputError(
        '/arguments',
        `Use render RECORDING.json --renderer ${offlineRenderers().join('|')} with a width and a height up to 8192`
      );
    if (!(await Bun.file(file).exists())) throw new InputError('/recording', `No recording at ${file}`);
    return renderer.render(resolve(file), {
      ...(values.out !== undefined && { out: resolve(values.out) }),
      ...(width !== undefined && { width }),
      ...(height !== undefined && { height }),
      ...(values.view !== undefined && { view: values.view }),
      ...(values.look !== undefined && { look: values.look }),
    });
  }
  if (op === 'bench-view') {
    if (file || !values.task || !values.out || !isViewportRenderer(values.renderer))
      throw new InputError(
        '/arguments',
        'Supply --task, --out and --renderer ' + viewportRenderers.join('|'),
      );
    const { benchView } = await import('./bench-view');
    return benchView(
      values.renderer,
      values.task,
      values.out,
      Number(values.width ?? 1920),
      Number(values.height ?? 1080),
      Number(values.rounds ?? 5),
      Number(values.seed ?? 42),
    );
  }
  if (op === 'configure' || op === 'models') {
    if (op === 'configure' && file === 'vlm') {
      if (extra.length > 1) throw new InputError('/arguments', 'Unexpected extra argument');
      const sub = extra[0];
      const vlm = await import('./vlm');
      const { vlmRoles } = await import('../vlm/config');
      if (sub === 'show') {
        const saved = await vlm.savedVlmConfig();
        return { configFile: vlm.vlmConfigFile(), ...(await vlm.publicVlmConfig(saved)) };
      }
      if (sub === 'clear') {
        return vlm.clearVlmConfig();
      }
      if (sub === 'role') {
        if (!values.role) throw new InputError('/role', `Supply --role ${vlmRoles.join('|')}`);
        return vlm.assignVlmRoleModel(values.role, values.model);
      }
      if (sub === 'test') {
        const saved = await vlm.savedVlmConfig();
        if (!saved) {
          throw new InputError('/configure', 'Configure VLM first with configure vlm --base-url URL --model MODEL');
        }
        const apiKey = await vlm.resolveConfigSecret(saved);
        const started = performance.now();
        const models = await vlm.listVlmModels(saved.baseUrl, apiKey);
        return {
          baseUrl: saved.baseUrl,
          model: saved.model,
          hasServerKey: Boolean(apiKey),
          elapsedMs: Math.round(performance.now() - started),
          models,
        };
      }
      if (sub !== undefined) throw new InputError('/arguments', 'Use configure vlm [show|test|role|clear]');
      if (!values['base-url'] || !values.model) {
        throw new InputError('/configure', 'Supply --base-url URL and --model MODEL');
      }
      return vlm.configureVlm({
        baseUrl: values['base-url'],
        model: values.model,
        keyFile: values['key-file'],
        keyEnv: values['key-env'],
        reasoning: values.reasoning,
        serviceTier: values['service-tier'],
        check: !values['no-check'],
      });
    }
    if (file || extra.length) throw new InputError('/arguments', 'Unexpected file argument');
    if (
      values['key-env'] ||
      values['base-url'] ||
      values.model ||
      values.role ||
      values.reasoning ||
      values['service-tier'] ||
      values['no-check']
    )
      throw new InputError('/arguments', 'Use configure vlm ... for VLM options');
    const { configFile, gatewayOrigin, listModels, readKey, saveGateway } = await import('./gateway');
    if (op === 'models') {
      const config = await configuredGateway();
      return { origin: config.origin, models: await listModels(config.origin, await readKey(config.keyFile)) };
    }
    const origin = statedOrigin,
      keyFile = values['key-file'];
    if (!origin || !keyFile) throw new InputError('/configure', `Supply --${brand.id}-origin and --key-file`);
    const config = { origin: gatewayOrigin(origin), keyFile: resolve(keyFile) };
    const models = await listModels(config.origin, await readKey(config.keyFile));
    await saveGateway(config);
    return { configFile: configFile(), ...config, models };
  }
  if (op === 'schema' || op === 'inspect') {
    if (file) throw new InputError('/arguments', 'Unexpected file argument');
    return op === 'schema' ? taskSchema : await localManifest(values.station);
  }
  if (op === 'rule') {
    const goals = goalSchemas().oneOf as { properties: { type: { const: string } } }[];
    if (file === 'list' && !extra.length)
      return { rules: goals.map((goal) => ({ type: goal.properties.type.const, builtIn: Object.hasOwn(rules, goal.properties.type.const) })) };
    const goal = goals.find((g) => g.properties.type.const === extra[0]);
    if (file !== 'schema' || extra.length !== 1 || !goal)
      throw new InputError('/arguments', 'Use rule list, or rule schema TYPE with a type that rule list gives');
    return { ...goal, definitions: taskSchema.definitions };
  }
  if (op === 'prompt') {
    if (file !== 'rewrite' || extra.length > 1) {
      throw new InputError('/arguments', 'Use prompt rewrite [TASK.json] [--prompt TEXT] [--image FILE] [--style concise|dense]');
    }
    const { isRewriteStyle, rewriteStyles, runPromptRewriteAgent } = await import('../vlm/prompt-rewrite');
    const { readOpenAiChatStream } = await import('../vlm/stream');
    const { callVlmTurn, resolveHostVlmEndpoint } = await import('./vlm');
    const { readKey } = await import('./gateway');

    const style = values.style ?? 'concise';
    if (!isRewriteStyle(style)) {
      throw new InputError('/style', 'Choose ' + rewriteStyles.join(', '));
    }
    const apiKey = values['key-file'] ? await readKey(resolve(values['key-file'])) : undefined;
    const endpoint = await resolveHostVlmEndpoint('rewrite', {
      baseUrl: values['base-url'],
      model: values.model,
      apiKey,
    });
    if (!endpoint) {
      throw new InputError(
        '/vlm',
        'No VLM configured. Run "configure vlm --base-url URL --model MODEL" or pass --base-url and --model',
      );
    }

    const taskPath = extra[0] ? resolve(extra[0]) : undefined;
    let rawTask: unknown;
    let resolvedTask: ReturnType<typeof resolveTask> | undefined;
    let sceneObjects: import('../vlm/prompt-rewrite').RewriteSceneObject[] | undefined;
    let draftPrompt = values.prompt ?? '';
    let spec: Awaited<ReturnType<typeof localManifest>> | undefined;
    let chosenSeed = 0;

    if (taskPath) {
      spec = await localManifest(values.station);
      rawTask = await Bun.file(taskPath).json();
      resolvedTask = resolveTask(rawTask, spec, sceneLoader(dirname(taskPath)));
      const availableSeeds = seedsOf(resolvedTask);
      chosenSeed = values.seed !== undefined ? Number(values.seed) : availableSeeds[0];
      if (!Number.isSafeInteger(chosenSeed)) throw new InputError('/seed', 'Expected an integer seed');
      if (!draftPrompt && resolvedTask.prompt) draftPrompt = resolvedTask.prompt;
      const { extractSandboxObjects } = await import('../scene/builder');
      sceneObjects = extractSandboxObjects(resolvedTask, chosenSeed).map((o) => ({
        name: o.name,
        positionM: o.positionM,
        isContainer: Boolean(catalogEntry(spec!, o)?.interiorM),
      }));
    }

    let imageBase64 = '';
    let mimeType: 'image/jpeg' | 'image/png' = 'image/jpeg';
    if (values.image) {
      const imgPath = resolve(values.image);
      const bytes = await Bun.file(imgPath).bytes();
      mimeType = imgPath.toLowerCase().endsWith('.png') ? 'image/png' : 'image/jpeg';
      imageBase64 = Buffer.from(bytes).toString('base64');
    } else if (resolvedTask && spec) {
      const { inWorkbench } = await import('./browser');
      const captured = await inWorkbench(
        (page) =>
          page.evaluate(
            async ({ task, seed }) => {
              const app = window.ymir!;
              await app.load(task, seed);
              return app.capture('head');
            },
            { task: resolvedTask, seed: chosenSeed },
          ),
        undefined,
        spec.station.id,
      );
      mimeType = 'image/png';
      imageBase64 = captured.png.split(',')[1] ?? '';
    } else {
      throw new InputError('/image', 'Supply TASK.json or --image FILE.jpg|png');
    }

    const result = await runPromptRewriteAgent(
      {
        prompt: draftPrompt,
        imageBase64,
        mimeType,
        style,
        sceneObjects,
        model: endpoint.model,
      },
      async (messages, tools, callbacks) => {
        const response = await callVlmTurn(endpoint, messages, { tools, stream: true });
        return await readOpenAiChatStream(response, callbacks);
      },
      {
        onEvent: (ev) => {
          if (ev.type === 'tool_call') console.error(`[prompt-rewrite] ${ev.name}(${ev.summary})`);
          else if (ev.type === 'tool_result') console.error(`[prompt-rewrite] -> ${ev.summary}`);
        },
      },
    );

    if (values.out && resolvedTask && result.status === 'ready' && result.prompt) {
      const updated = withTaskPrompt(resolvedTask, result.prompt);
      await saveNew(resolve(values.out), JSON.stringify(updated, null, 2) + '\n');
    }

    return {
      ...result,
      ...(values.out && resolvedTask && result.status === 'ready' && { out: resolve(values.out) }),
    };
  }
  if (op === 'object') {
    const spec = await localManifest(values.station);
    if (file === 'list') {
      if (extra.length) throw new InputError('/arguments', 'Use object list [--station NAME] [--category ...] [--search QUERY]');
      const { listCatalogObjects, objectCategories } = await import('../scene/builder');
      const category = (values.category ?? 'all') as (typeof objectCategories)[number];
      if (!objectCategories.includes(category)) {
        throw new InputError('/category', 'Choose ' + objectCategories.join(', '));
      }
      const objects = listCatalogObjects(spec, { category, search: values.search });
      return { station: spec.station.id, count: objects.length, objects };
    }
    const tolerance = Number(values.tolerance ?? 0.002);
    if (file !== 'check' || !(tolerance > 0 && tolerance < 1))
      throw new InputError('/arguments', 'Use object list or object check [NAME ...] with a tolerance in meters');
    const unknown = extra.find((name) => !spec.objects.some((entry) => entry.name === name));
    if (unknown) throw new InputError('/arguments', `Unknown object ${unknown}. inspect lists the catalog`);
    const args = [
      ...['uv', 'run', '--locked', '--project', root, 'python', resolve(root, 'scripts/check_objects.py')],
      ...spec.libraries.flatMap((library) => [
        '--parts',
        resolve(workcellDir, library.partsFile ?? `${library.packageSha256}/objects`),
      ]),
      ...['--tolerance', String(tolerance), ...extra],
    ];
    const child = Bun.spawn(args, { stdout: 'pipe', stderr: 'pipe' });
    const [output, diagnostic, code] = await Promise.all([
      new Response(child.stdout).text(),
      new Response(child.stderr).text(),
      child.exited,
    ]);
    if (code !== 0) throw new Error(diagnostic.trim() || 'The comparison of object shapes failed');
    const report: { objects: { name: string; findings: string[] }[] } = JSON.parse(output);
    return { ...report, flagged: report.objects.filter((o) => o.findings.length).map((o) => o.name) };
  }
  if (op === 'scene') {
    const load = sceneLoader(process.cwd());
    if (file === 'list' && !extra.length)
      return {
        scenes: Object.values(builtinScenes()).map((scene) => ({
          id: scene.id,
          ...(scene.extends && { extends: scene.extends }),
          objects: resolveScene(scene, load).objects.map((o) => o.name),
        })),
      };
    if (file === 'build') {
      if (extra.length) throw new InputError('/arguments', 'Use scene build with options (--place, --inside, --objects, --prompt, --out)');
      const spec = await localManifest(values.station);
      const {
        buildSandboxTask,
        clampXYToTable,
        extractSandboxObjects,
        findFreeSpot,
        instanceCounts,
        moveSandboxObject,
        nextInstanceName,
        placeInsideContainer,
        restingZ,
        validateSandboxObjects,
      } = await import('../scene/builder');
      const { sceneGround, tableOf } = await import('../sim/scene');

      const baseFound = load(installation().scene);
      if (!baseFound) throw new InputError('/scene', `Unknown installation scene ${installation().scene}`);
      let ground = sceneGround(resolveScene(baseFound.scene, baseFound.load));
      let currentObjects: import('../scene/builder').SandboxObject[] = [];
      if (values.from) {
        const fromPath = resolve(values.from);
        const rawFrom = (await Bun.file(fromPath).exists()) ? await Bun.file(fromPath).json() : undefined;
        if (rawFrom?.episodes) {
          const fromTask = resolveTask(rawFrom, spec, sceneLoader(dirname(fromPath)));
          ground = sceneGround(fromTask.scene);
          currentObjects = extractSandboxObjects(fromTask, seedsOf(fromTask)[0]);
        } else {
          const fromScene = load(values.from);
          if (!fromScene) throw new InputError('/from', `Unknown task file or scene ${values.from}`);
          const resolved = resolveScene(fromScene.scene, fromScene.load);
          ground = sceneGround(resolved);
          const pseudo = buildSandboxTask(
            ground,
            resolved.objects
              .filter((o): o is typeof o & { positionM: Vec3 } => Array.isArray(o.positionM))
              .map((o) => ({
                name: o.name,
                ...(o.asset !== undefined && { asset: o.asset }),
                ...(o.color !== undefined && { color: o.color }),
                positionM: o.positionM,
                yawRad: o.yawRad ?? 0,
                ...(o.rollRad !== undefined && { rollRad: o.rollRad }),
                ...(o.pitchRad !== undefined && { pitchRad: o.pitchRad }),
                ...(o.jitterWith && { jitterWith: o.jitterWith }),
                ...(o.joints && { joints: o.joints }),
              })),
            spec,
          );
          currentObjects = extractSandboxObjects(pseudo, 0);
        }
      }

      const selectedAssets = values.objects
        ? values.objects
            .split(',')
            .map((s) => s.trim())
            .filter(Boolean)
        : [];
      for (const name of selectedAssets) {
        if (!spec.objects.some((o) => o.name === name)) {
          throw new InputError('/objects', `Unknown catalog object "${name}". Run "object list" to see available objects`);
        }
      }

      let objects = [...currentObjects];
      let promptText = values['task-prompt'];
      let notes: string | undefined;
      let repaired: string[] = [];
      let skipped: { name: string; reason: string }[] = [];
      let id = values.id;

      if (values.prompt) {
        const { callVlmTurn, resolveHostVlmEndpoint } = await import('./vlm');
        const { readKey } = await import('./gateway');
        const apiKey = values['key-file'] ? await readKey(resolve(values['key-file'])) : undefined;
        const endpoint = await resolveHostVlmEndpoint('scene', {
          baseUrl: values['base-url'],
          model: values.model,
          apiKey,
        });
        if (!endpoint) {
          throw new InputError(
            '/vlm',
            'No VLM configured. Run "configure vlm --base-url URL --model MODEL" or pass --base-url and --model',
          );
        }
        const { readOpenAiChatStream, runSceneAgent } = await import('../scene/compose');
        const composed = await runSceneAgent(
          {
            instruction: values.prompt,
            selectedAssets: selectedAssets.length ? selectedAssets : undefined,
            currentObjects: objects.length ? objects : undefined,
            spec,
            ground,
            id,
            model: endpoint.model,
          },
          async (messages, tools, callbacks) => {
            const response = await callVlmTurn(endpoint, messages, { tools, stream: true });
            return await readOpenAiChatStream(response, callbacks);
          },
          {
            onEvent: (ev) => {
              if (ev.type === 'tool_call') {
                console.error(`[scene-agent] ${ev.name}(${ev.summary})`);
              } else if (ev.type === 'tool_result') {
                console.error(`[scene-agent] -> ${ev.summary}`);
              }
            },
          },
        );
        objects = composed.objects;
        promptText = promptText ?? composed.prompt;
        notes = composed.notes;
        repaired = composed.repaired;
        skipped = composed.skipped;
        id = id ?? composed.task.id;
      } else {
        const { tableTopM } = tableOf(ground);
        // The first --place of a name the scene holds moves that object. Any other --place of a catalog object adds
        // an instance of it, so the same NAME given twice places two: NAME and NAME_2.
        const settled = new Set<string>();
        for (const rawPlace of values.place ?? []) {
          const at = rawPlace.indexOf('@');
          if (at <= 0) throw new InputError('/place', `Expected NAME@X,Y[,YAW_DEG], got "${rawPlace}"`);
          const name = rawPlace.slice(0, at).trim();
          const nums = rawPlace.slice(at + 1).split(',').map(Number);
          if (nums.length < 2 || nums.length > 3 || nums.some((n) => !Number.isFinite(n))) {
            throw new InputError('/place', `Expected numeric X,Y[,YAW_DEG] in "${rawPlace}"`);
          }
          const held = settled.has(name) ? undefined : objects.find((o) => o.name === name);
          const entry = held ? catalogEntry(spec, held) : spec.objects.find((o) => o.name === name);
          if (!entry) throw new InputError('/place', `Unknown catalog object "${name}"`);
          const yawRad = nums.length === 3 ? (nums[2] * Math.PI) / 180 : undefined;
          const moved = held && moveSandboxObject(objects, name, [nums[0], nums[1]], spec, ground, { yawRad, detachFromGroup: true });
          if (moved) {
            objects = moved.objects;
            settled.add(name);
            continue;
          }
          const instance = nextInstanceName(entry.name, objects);
          const [cx, cy] = clampXYToTable(entry, nums[0], nums[1], ground, yawRad);
          const z = restingZ(entry, tableTopM, yawRad);
          objects.push({
            name: instance,
            ...(instance !== entry.name && { asset: entry.name }),
            positionM: [cx, cy, z],
            yawRad: yawRad ?? 0,
          });
          settled.add(instance);
        }
        // --objects asks for as many instances of a catalog object as it names it, counting those the scene holds.
        const asked = new Map<string, number>();
        for (const name of selectedAssets) {
          asked.set(name, (asked.get(name) ?? 0) + 1);
          if ((instanceCounts(objects).get(name) ?? 0) >= asked.get(name)!) continue;
          const entry = spec.objects.find((o) => o.name === name)!;
          const spot = findFreeSpot(entry, objects, spec, ground, undefined, 0, { name: nextInstanceName(name, objects) });
          if (!spot) throw new InputError('/objects', `Could not find free space on table for "${name}"`);
          objects.push(spot);
        }
        for (const rawInside of values.inside ?? []) {
          const sep = rawInside.indexOf(':');
          if (sep <= 0 || sep === rawInside.length - 1) {
            throw new InputError('/inside', `Expected ITEM:CONTAINER, got "${rawInside}"`);
          }
          const item = rawInside.slice(0, sep).trim();
          const container = rawInside.slice(sep + 1).trim();
          const placed = placeInsideContainer(item, container, objects, spec, ground);
          if (!placed.ok) throw new InputError('/inside', placed.error);
          objects = placed.objects;
        }
      }

      const check = validateSandboxObjects(objects, spec, ground);
      if (!check.ok) throw new InputError('/scene', check.error);

      const task = buildSandboxTask(ground, objects, spec, { id, prompt: promptText });
      if (values.out) await saveNew(resolve(values.out), JSON.stringify(task, null, 2) + '\n');
      return {
        valid: true,
        station: spec.station.id,
        ...(values.out && { out: resolve(values.out) }),
        id: task.id,
        objects,
        ...(task.prompt && { prompt: task.prompt }),
        ...(notes && { notes }),
        ...(repaired.length > 0 && { repaired }),
        ...(skipped.length > 0 && { skipped }),
        task,
      };
    }
    if (file === 'check') {
      const seeds = seedList(values.seeds),
        ticks = Number(values.ticks ?? 1200);
      if (!extra.length || !Number.isSafeInteger(ticks) || ticks < 1 || seeds?.some((seed) => !Number.isSafeInteger(seed) || seed < 0))
        throw new InputError('/arguments', 'Use scene check FILE.json [FILE.json ...] with seeds FROM-TO and a number of ticks');
      const spec = await localManifest(values.station),
        world = await localPhysics(spec);
      try {
        const tasks = [];
        for (const path of extra) {
          // A task file, or a scene by name or file, which is checked as a task that only sets it.
          const input = (await Bun.file(path).exists()) ? await Bun.file(path).json() : undefined,
            found = input?.episodes ? undefined : load(path);
          if (!input && !found) throw new InputError('/arguments', `Unknown task file or scene ${path}`);
          const scene = found && resolveScene(found.scene, found.load),
            stated = scene ? { schemaVersion: 1, id: scene.id ?? 'scene', robot: robotOf(spec), scene, episodes: { seeds: [0] } } : input;
          // Only a task that lists bare seeds takes others: one that poses each episode keeps its own.
          if (seeds && Array.isArray(stated.episodes)) throw new InputError('/seeds', `${path} poses each of its episodes`);
          const task = resolveTask(seeds ? { ...stated, episodes: { seeds } } : stated, spec, sceneLoader(dirname(resolve(path))));
          tasks.push({ file: path, ...checkStart(world, task, seedsOf(task), ticks) });
        }
        return { tasks, flagged: tasks.filter((t) => t.findings.length || t.objects.some((o) => o.findings.length)).map((t) => t.file) };
      } finally {
        world.close();
      }
    }
    if (file !== 'validate' && file !== 'inspect' || extra.length !== 1)
      throw new InputError('/arguments', 'Use scene list, scene inspect NAME|FILE.json, scene validate FILE.json or scene check FILE.json ...');
    const found = load(extra[0]);
    if (!found) throw new InputError('/scene', `Unknown scene ${extra[0]}`);
    const scene = resolveScene(found.scene, found.load);
    if (file === 'inspect') return { scene, sceneSha256: await fingerprint(scene) };
    // A scene is checked as a task that only sets it: every object is the station's, and those the scene places start
    // apart on the surface. Objects it leaves to the episodes are checked with the task that poses them.
    const spec = await localManifest(values.station);
    const unknown = scene.objects.find((o) => !catalogEntry(spec, o));
    if (unknown) throw new InputError('/scene/objects', `Unknown object ${assetOf(unknown)}. The workcell lists its objects`);
    if (scene.objects.every((o) => o.positionM))
      resolveTask({ schemaVersion: 1, id: 'scene', robot: robotOf(spec), scene, episodes: { seeds: [0] } }, spec, load);
    return { valid: true, station: spec.station.id, sceneSha256: await fingerprint(scene), scene };
  }
  if (op === 'serve') {
    const viewport = values['viewport-renderer'];
    if (viewport !== undefined && !isViewportRenderer(viewport))
      throw new InputError('/viewport-renderer', 'Choose ' + viewportRenderers.join(', '));
    const origin = statedOrigin,
      key = values['key-file'],
      port = Number(values.port ?? 4316);
    if (file || Boolean(origin) !== Boolean(key) || !Number.isInteger(port) || port < 0 || port > 65535)
      throw new InputError(
        '/serve',
        `Supply a valid port and both --${brand.id}-origin and --key-file for the relay`
      );
    const { gatewayOrigin, readKey, savedGateway } = await import('./gateway');
    const saved = origin && key ? { origin, keyFile: key } : await savedGateway();
    const config = saved && { origin: gatewayOrigin(saved.origin), key: await readKey(saved.keyFile) };
    const { resolveServerVlmConfig } = await import('./vlm');
    const {
      agentReasoningLevels,
      agentServiceTiers,
      isAgentReasoningLevel,
      isAgentServiceTier,
    } = await import('../vlm/config');
    if (values.reasoning !== undefined && !isAgentReasoningLevel(values.reasoning)) {
      throw new InputError('/reasoning', `Expected one of ${agentReasoningLevels.join(', ')}`);
    }
    if (values['service-tier'] !== undefined && !isAgentServiceTier(values['service-tier'])) {
      throw new InputError('/service-tier', `Expected one of ${agentServiceTiers.join(', ')}`);
    }
    const vlmConfig = await resolveServerVlmConfig({
      baseUrl: values['vlm-base-url'],
      model: values['vlm-model'],
      keyFile: values['vlm-key-file'],
      keyEnv: values['vlm-key-env'],
      reasoning: values.reasoning,
      serviceTier: values['service-tier'],
    });
    const { build, dist } = await import('./build');
    const { serve } = await import('./serve');
    const { skillUrl } = await import('../agent/skill');
    const station = readStation(values.station ?? defaultStation(installation()), installation());
    await build();
    const server = serve(port, dist, config, undefined, vlmConfig);
    const url = new URL(server.url);
    if (viewport) url.searchParams.set('renderer', viewport);
    if (values.station) url.searchParams.set('station', station);
    // The page chooses the same grip without the option, so only a stated one is passed on.
    if (values['glove-grip'] !== undefined) url.searchParams.set('gloveGrip', values['glove-grip']);
    const mcpUrl = `http://127.0.0.1:${server.port}/mcp`;
    return {
      url: url.href,
      mcpUrl,
      skillUrl: skillUrl(mcpUrl),
      [`${brand.traceKey}Origin`]: config?.origin ?? null,
      vlmBaseUrl: vlmConfig?.baseUrl ?? null,
      vlmModel: vlmConfig?.model ?? null,
    };
  }
  if (op === 'batch') {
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
  if (op === 'e2e') {
    const { calibrateE2e, checkE2e, compareE2e } = await import('./e2e');
    if (file === 'compare' && extra.length === 2 && !Object.keys(values).length) return compareE2e(extra[0], extra[1]);
    if ((file !== 'check' && file !== 'calibrate') || extra.length || !values.out || (file === 'calibrate' && (values.tier || values.baseline)))
      throw new InputError('/arguments', 'Use e2e check --out NEW_DIRECTORY, e2e calibrate --out NEW_DIRECTORY or e2e compare BEFORE AFTER');
    const options = {
      cohort: values.cohort ?? 'tests/e2e/cohort.json',
      baseline: values.baseline,
      tier: (values.tier ?? 'quick') as 'quick' | 'full',
      physics: values.physics?.split(',') ?? [defaultBackend],
      jobs: Number(values.jobs ?? 4),
      out: values.out,
      // An embedding program's cases run through that program, where its rules and teachers are registered.
      entry: Bun.main,
    };
    return file === 'check' ? checkE2e(options) : calibrateE2e(options);
  }
  if (op === 'bench') {
    const { readBench, reportBench, runBench } = await import('./bench');
    if (file === 'report' && extra.length === 1 && Object.keys(values).every((key) => key === 'compare')) {
      const read = async (path: string) => {
        if (!(await Bun.file(path).exists())) throw new InputError('/result', `No result at ${path}`);
        return readBench(await Bun.file(path).json());
      };
      return reportBench(await read(extra[0]), values.compare === undefined ? undefined : await read(values.compare));
    }
    if (file !== 'run' || extra.length || !values.out || values.compare !== undefined)
      throw new InputError('/arguments', 'Use bench run --out NEW_DIRECTORY, or bench report RESULT.json [--compare BASE.json]');
    return runBench({
      cohort: values.cohort ?? 'tests/e2e/cohort.json',
      physics: values.physics ?? defaultBackend,
      rounds: Number(values.rounds ?? 5),
      out: values.out,
      entry: Bun.main,
    });
  }
  if (op === 'replay' || op === 'target' || op === 'motion') {
    if (!file) throw new InputError('/arguments', `Supply ${op === 'target' ? 'a joint actions file' : 'a recording'}`);
  }
  if (op === 'motion') {
    const input: unknown = await Bun.file(file!).json();
    const spec = await localReplayManifest(input);
    const world = await localPhysics(spec);
    try {
      const { motionOf } = await import('./motion');
      return motionOf(world, readRecording(input, spec, readTrace));
    } finally {
      world.close();
    }
  }
  if (op === 'replay') return replay(file!, values.record, values.physics);
  const spec = await localManifest(values.station);
  const limit = (fallback: number) =>
    values['time-limit'] === undefined ? fallback : ticksFromSeconds(Number(values['time-limit']), spec.physicsHz);
  if (op === 'target') {
    if (!values.joint || values.rad === undefined || values.at === undefined)
      throw new InputError('/arguments', 'Supply --at, --joint and --rad');
    const horizonTicks = limit(144000),
      actions = readActions(await Bun.file(file!).json(), spec, horizonTicks);
    const command = { tick: Number(values.at), targets: { [values.joint]: Number(values.rad) } };
    return { ...actions, commands: setTarget(actions.commands, command, spec, horizonTicks) };
  }
  // A task file, a scene with the rest given here, or both: what is given here replaces what the file states.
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
  const horizonTicks = limit(task.horizonTicks);
  const taskHash = await fingerprint(task);
  if (op === 'task') return task;
  if (op === 'validate') return { valid: true, taskHash, task };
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
  if (op === 'capture') {
    if (chosen === 'remote-policy') throw new InputError('/policy', `Use run to capture a ${brand.label} sensor trace`);
    if (!values.out || seeds.length !== 1)
      throw new InputError('/arguments', 'Supply --out and select one seed');
    const view = values.view ?? 'head';
    if (view !== 'orbit' && view !== 'head') throw new InputError('/view', 'Choose head or orbit');
    let pose: { eye: Vec3; lookAt: Vec3 } | undefined;
    if (values.eye !== undefined || values['look-at'] !== undefined) {
      const vector = (s: string | undefined): Vec3 => {
        const parts = s?.split(',') ?? [];
        if (parts.length !== 3 || parts.some((v) => v.trim() === '' || !Number.isFinite(Number(v))))
          throw new InputError(
            '/pose',
            'Supply three finite comma-separated coordinates for both eye and look-at'
          );
        return parts.map(Number) as Vec3;
      };
      pose = { eye: vector(values.eye), lookAt: vector(values['look-at']) };
      if (view !== 'orbit' || pose.eye.every((v, i) => v === pose!.lookAt[i]))
        throw new InputError(
          '/pose',
          'Custom poses require the orbit view and distinct eye and look-at points'
        );
    }
    const backend = values['viewport-renderer'];
    const width = Number(values.width ?? 1920),
      height = Number(values.height ?? 1080);
    if (
      backend !== undefined ||
      values.width !== undefined ||
      values.height !== undefined
    ) {
      if (
        view !== 'orbit' ||
        values.strip !== undefined ||
        !isViewportRenderer(backend) ||
        ![width, height].every((n) => Number.isSafeInteger(n) && n >= 1 && n <= 4096) ||
        width * height > 9000000
      )
        throw new InputError(
          '/viewport-renderer',
          'Choose an explicit renderer for one orbit image up to 4096 per side and 9 MP',
        );
    }
    const strip = values.strip?.split(',').map(Number);
    if (strip && (!strip.length || strip.some((t, i) => !Number.isSafeInteger(t) || t < (strip[i - 1] ?? 0) || t > horizonTicks)))
      throw new InputError('/strip', 'Expected ticks within the episode, in rising order');
    const { inWorkbench } = await import('./browser');
    const frame = await inWorkbench(
      (page) =>
        page.evaluate(
          async ({ task, seed, ticks, view, pose, policy, style, horizonTicks, actions, strip, hz, backend, width: outputWidth, height: outputHeight }) => {
            const app = window.ymir!;
            await app.load(task, seed, policy, horizonTicks, actions, style);
            if (!strip) {
              await app.step(ticks);
              if (backend) return app.orbitCapture(backend, outputWidth, outputHeight, pose);
              return app.capture(view, pose);
            }
            // The frames in rows of four, each at most 480 pixels wide, with its time and phase in a corner.
            const frames = [];
            for (const tick of strip) {
              await app.step(tick - app.state().sample.tick);
              const image = new Image();
              image.src = app.capture(view, pose).png;
              await image.decode();
              frames.push({ image, tick, phase: app.state().phase });
            }
            const { width, height } = frames[0].image,
              scale = Math.min(1, 480 / width),
              w = Math.round(width * scale),
              h = Math.round(height * scale),
              columns = Math.min(4, frames.length);
            const canvas = document.createElement('canvas');
            canvas.width = columns * w;
            canvas.height = Math.ceil(frames.length / columns) * h;
            const context = canvas.getContext('2d')!;
            context.font = '14px sans-serif';
            frames.forEach(({ image, tick, phase }, n) => {
              const x = (n % columns) * w,
                y = Math.floor(n / columns) * h,
                label = `${(tick / hz).toFixed(2)} s${phase ? ' · ' + phase : ''}`;
              context.drawImage(image, x, y, w, h);
              context.fillStyle = 'rgba(0, 0, 0, 0.65)';
              context.fillRect(x, y, context.measureText(label).width + 12, 22);
              context.fillStyle = 'white';
              context.fillText(label, x + 6, y + 16);
            });
            return { tick: strip.at(-1)!, png: canvas.toDataURL('image/png'), projection: undefined };
          },
          {
            ...{ task, seed: seeds[0], ticks, view: view as 'orbit' | 'head', pose, policy: chosen, style, horizonTicks, actions },
            ...{ strip, hz: spec.physicsHz, backend, width, height },
          }
        ),
      undefined,
      spec.station.id,
      gloveGrip ?? 'off'
    );
    await saveNew(values.out, Buffer.from(frame.png.split(',')[1], 'base64'));
    return {
      file: values.out,
      taskHash,
      seed: seeds[0],
      policy: style === 'human' ? humanTeacherPolicy : policies[chosen === 'teacher' ? chosen : actions ? 'actions' : 'hold'],
      ...(gloveGrip && { gloveGrip }),
      tick: frame.tick,
      ...(strip && { ticks: strip }),
      modelSha256: spec.modelSha256,
      station: spec.station,
      camera: frame.projection,
      ...(backend && { backend }),
      calibration: view === 'head' ? spec.camera.calibration : undefined,
    };
  }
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
    let orchestrateOpts: import('./remote-policy').RemotePolicyOrchestrateOptions | undefined;
    if (values.orchestrate) {
      const {
        agentReasoningLevels,
        agentServiceTiers,
        isAgentReasoningLevel,
        isAgentServiceTier,
      } = await import('../vlm/config');
      const { isOrchestratorInstructionStyle, orchestratorInstructionStyles } = await import(
        '../policy/remote-policy/orchestrator'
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
      const { listVlmModels, resolveHostVlmEndpoint } = await import('./vlm');
      const { readKey } = await import('./gateway');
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
    const { runRemotePolicy } = await import('./remote-policy');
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
// The policy a run chose, or none. The remote policy goes by any id the brand accepts.
function readPolicy(value: string | undefined): 'teacher' | 'remote-policy' | undefined {
  if (value === undefined || value === 'teacher') return value;
  if (isRemotePolicyId(value)) return 'remote-policy';
  throw new InputError(
    '/policy',
    `Choose teacher or ${remotePolicyBrand().id}. Without a policy the robot plays --actions, or holds still`
  );
}
// The style of a run's teacher, or none for a run without one.
function readStyle(policy: ReturnType<typeof readPolicy>, option: string | undefined) {
  if (policy === 'teacher') return readTeacherStyle(option, Bun.env.YMIR_TEACHER_STYLE);
  if (option !== undefined) throw new InputError('/teacher-style', 'A style applies only to --policy teacher');
}
function readInferenceMode(policy: ReturnType<typeof readPolicy>, option: string | undefined): RemotePolicyInferenceMode {
  if (option === undefined) return 'sync';
  const { id } = remotePolicyBrand();
  if (policy !== 'remote-policy') throw new InputError(`/${id}-mode`, `--${id}-mode applies only to --policy ${id}`);
  if (option === 'sync' || option === 'async') return option;
  throw new InputError(`/${id}-mode`, 'Choose sync or async');
}
// Drives a recording's targets again on the package it names, on its own engine or, to measure how far two engines
// part, on another.
async function replay(file: string, record: string | undefined, physics: string | undefined) {
  const input: unknown = await Bun.file(file).json();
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
// Runs one command line and prints its result as one line of JSON on stdout, or its error on stderr with exit code
// 1. A program that embeds the simulator imports what it registers and then calls this with its own arguments. The
// modules YMIR_HOST_EXTENSIONS lists load first, then --workcell names the workcell profile, and a registered
// command or replay handler runs in place of the simulator's own.
export async function runCli(argv: string[] = Bun.argv.slice(2)): Promise<void> {
  try {
    await loadHostExtensions();
    const args = [...argv];
    // The workcell profile of this command and of the processes it starts.
    const at = args.findIndex((arg) => arg === '--workcell' || arg.startsWith('--workcell='));
    if (at >= 0) {
      const [flag, inline] = args[at].split(/=(.*)/s);
      const name = inline ?? args[at + 1];
      if (flag !== '--workcell' || !name) throw new InputError('/workcell', 'Supply --workcell NAME or PROFILE.json');
      args.splice(at, inline === undefined ? 2 : 1);
      process.env.YMIR_WORKCELL_PROFILE = name;
    }
    const ctx: CliContext = { entry: Bun.main, coreRoot: root };
    const [op, ...rest] = args;
    const input = op === 'replay' ? rest.find((arg) => !arg.startsWith('-')) : undefined;
    const registered = (op && cliCommand(op)?.run) || (input !== undefined ? replayHandler(input) : undefined);
    const result = registered ? await registered(rest, ctx) : await main(args);
    if (result !== undefined) process.stdout.write(JSON.stringify(result) + '\n');
  } catch (error) {
    process.stderr.write(
      JSON.stringify({
        ...(error instanceof RemotePolicyFailure ? { tick: error.tick, cleanup: error.cleanup } : {}),
        field: error instanceof InputError ? error.field : undefined,
        error: error instanceof Error ? error.message : String(error),
      }) + '\n'
    );
    process.exitCode = 1;
  }
}
if (import.meta.main) await runCli();
