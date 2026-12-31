import { parseArgs } from 'node:util';
import { examples } from '../../examples';
import { remotePolicyBrand, remotePolicyProfile } from '../policy/remote-policy/registry';
import { RemotePolicyFailure } from '../policy/remote-policy/run';
import { defaultStation, InputError, policies, stationPolicy } from '../sim/contract';
import { physicsBackends } from '../physics/backend';
import { viewportRenderers } from '../web/viewport';
import { cliCommand, cliCommands, loadHostExtensions, replayHandler, type CliContext } from './cli-registry';
import {
  assemblyOptions,
  batchRunOptions,
  brandOptions,
  brandValue,
  chosenGrip,
  cliOptions,
  type CliHandler,
} from './commands/common';
import { installation, root, workcellProfile } from './local';
import { offlineRenderers, policyRenderers } from './render-registry';

// The command line of the simulator: it reads the arguments, prints `sim help`, and hands each command to the
// module that runs it, which loads when the command is named.

export { parseJobs, settleTicksOf } from './commands/common';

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
// The modules that run the commands. Each states its commands by name under `handlers`.
const modules = {
  capture: () => import('./commands/capture'),
  configure: () => import('./commands/configure'),
  'e2e-bench': () => import('./commands/e2e-bench'),
  prompt: () => import('./commands/prompt'),
  'run-batch': () => import('./commands/run-batch'),
  scene: () => import('./commands/scene'),
  teleop: () => import('./commands/teleop'),
} satisfies Record<string, () => Promise<{ handlers: Record<string, CliHandler> }>>;
// The commands that take arguments after their file.
const variadic = ['batch', 'scene', 'rule', 'object', 'prompt', 'e2e', 'bench', 'teleop', 'configure'];
// The simulator's commands: the module that runs each and the options it takes, under the brand and the registries
// in effect.
function commands(): Record<string, { module: keyof typeof modules; options: readonly string[] }> {
  const origin = brandOptions('origin'),
    batchRun = batchRunOptions();
  return {
    schema: { module: 'scene', options: [] },
    inspect: { module: 'scene', options: ['station'] },
    scene: {
      module: 'scene',
      options: ['station', 'seeds', 'ticks', 'place', 'inside', 'objects', 'from', 'id', 'prompt', 'task-prompt', 'model', 'base-url', 'key-file', 'out'],
    },
    rule: { module: 'scene', options: [] },
    prompt: { module: 'prompt', options: ['prompt', 'image', 'style', 'seed', 'station', 'model', 'base-url', 'key-file', 'out'] },
    object: { module: 'scene', options: ['station', 'tolerance', 'category', 'search'] },
    validate: { module: 'run-batch', options: [...assemblyOptions] },
    task: { module: 'run-batch', options: [...assemblyOptions, 'seed'] },
    target: { module: 'run-batch', options: ['at', 'joint', 'rad', 'time-limit', 'station'] },
    configure: {
      module: 'configure',
      options: [...origin, 'key-file', 'key-env', 'base-url', 'model', 'role', 'reasoning', 'service-tier', 'no-check'],
    },
    models: { module: 'configure', options: [] },
    renderer: { module: 'capture', options: [] },
    'bench-view': { module: 'capture', options: ['task', 'renderer', 'out', 'width', 'height', 'seed', 'rounds'] },
    serve: {
      module: 'configure',
      options: [
        'viewport-renderer', ...origin, 'key-file', 'vlm-base-url', 'vlm-model', 'vlm-key-file', 'vlm-key-env',
        'reasoning', 'service-tier', 'port', 'station', 'glove-grip',
      ],
    },
    run: { module: 'run-batch', options: [...batchRun, 'seed', 'record', 'ticks'] },
    replay: { module: 'run-batch', options: ['record', 'physics'] },
    batch: { module: 'run-batch', options: [...batchRun, 'out', 'jobs', 'devices', 'repeat', 'seeds', 'motion-summary'] },
    // Present where a program registered an offline renderer.
    ...(offlineRenderers().length && {
      render: { module: 'capture' as const, options: ['renderer', 'out', 'width', 'height', 'view', 'look'] },
    }),
    capture: {
      module: 'capture',
      options: [
        'viewport-renderer', 'width', 'height', ...assemblyOptions, 'seed', 'ticks', 'time-limit', 'out', 'view', 'eye',
        'look-at', 'policy', 'teacher-style', 'actions', 'strip', 'glove-grip',
      ],
    },
    motion: { module: 'run-batch', options: [] },
    e2e: { module: 'e2e-bench', options: ['cohort', 'baseline', 'tier', 'physics', 'jobs', 'out'] },
    bench: { module: 'e2e-bench', options: ['cohort', 'physics', 'rounds', 'out', 'compare'] },
    teleop: {
      module: 'teleop',
      options: [
        'port', 'seed', 'station', 'time-scale', 'drift-policy', 'model', 'base-url', 'reasoning', 'service-tier', 'max-turns',
        'record', 'out', 'url', 'headless', 'task', 'frames', 'wait', 'wait-s', 'crop', 'side', 'code',
      ],
    },
  };
}
// Runs one of the simulator's own commands: checks that it is one and takes the options stated, then loads its
// module and runs it.
async function main(argv: string[]) {
  const { values, positionals } = parseArgs({
    args: argv,
    allowPositionals: true,
    strict: true,
    options: {
      ...Object.fromEntries([...brandOptions('mode'), ...brandOptions('origin')].map((name) => [name, { type: 'string' as const }])),
      ...cliOptions,
    },
  });
  const [op, file, ...extra] = positionals;
  if (!op || values.help || op === 'help') return help();
  const statedOrigin = brandValue(values, 'origin'),
    statedMode = brandValue(values, 'mode');
  const known = commands(),
    command = Object.hasOwn(known, op) ? known[op] : undefined;
  if (
    (extra.length && !variadic.includes(op)) ||
    !command ||
    Object.keys(values).some((key) => !command.options.includes(key))
  )
    throw new InputError('/arguments', 'Unknown operation, option or extra argument');
  const gloveGrip = chosenGrip(values);
  const { handlers } = await modules[command.module]();
  return handlers[op]({ op, file, extra, values, statedOrigin, statedMode, gloveGrip });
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
