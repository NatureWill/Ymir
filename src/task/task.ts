import { Ajv, type ValidateFunction } from 'ajv';
import {
  assetOf,
  checkCommands,
  checkedHorizon,
  horizonRange,
  InputError,
  readTaskPrompt,
  seamJoints,
  type Command,
  type Placement,
  type Pose,
  type Workcell,
} from '../sim/contract';
import { goalSchemas, readGoal, resolveGoal, validGoal } from '../sim/goal';
import type { Goal } from '../sim/rules';
import { checkStart, sceneGround, resolveScene, type Scene, type SceneFile, type SceneLoader } from '../sim/scene';
import type { EpisodeSpec } from '../sim/spec';
import taskSchema from '../sim/task.schema.json';
import { sceneFiles } from '../../assets/scenes';

export { readGoal, readTaskPrompt, taskSchema };

// One episode of a task with what is its own: where objects and their moving parts start, by name, how the
// instruction is worded and what the success rule asks of this episode. `success` holds
// goal fields that stand in place of the task's, as the angle a knob is set to. A resolved task holds the whole goal.
export interface EpisodeEntry {
  seed: number;
  poses?: Record<string, Pose>;
  prompt?: string;
  success?: object;
}
export interface Rejection {
  candidate: number;
  seed: number;
  paperTrial?: number;
  check: 'geometry' | 'settle' | 'reset' | null;
  reason?: string;
}
export interface SeedPlan {
  set: 'scoring' | 'validation';
  source: string;
  trials: number;
  examined?: number;
  candidates: number[];
  paperTrials?: number[];
  rejected: Rejection[];
  paperRejected?: Rejection[];
}
// A task assembles what stands on its own: the robot, the scene, the instruction and the success rule. A resolved
// task holds its scene whole, so it resolves again to itself wherever it is read.
export interface Task {
  schemaVersion: 1 | 2;
  id: string;
  // The robot the task was assembled for: a workcell's id before its revision.
  robot: string;
  // Every per-object list in measurements, samples, contacts, results and recordings follows the scene's objects.
  scene: Scene;
  prompt?: string;
  success?: Goal;
  // One episode per seed, each object at the scene's start with its seeded jitter, or the episodes one by one.
  episodes: { seeds: number[] } | EpisodeEntry[];
  horizonTicks: number;
  // Where the episodes come from and which candidates a reset check rejected. A run does not read it.
  provenance?: SeedPlan;
}
// The actions a run plays back without feedback.
export type Actions = { format: 'ymir-actions@1'; kind: 'joint'; commands: Command[] };

// The task schema with the goals of the rules added beside the built-in ones, compiled anew when one is added.
let compiled: { goals: number; task: ValidateFunction; scene: ValidateFunction; actions: ValidateFunction } | undefined;
function validators() {
  const success = goalSchemas();
  if (compiled?.goals !== success.oneOf.length) {
    const { definitions } = taskSchema,
      one = (schema: object) => new Ajv({ allErrors: false }).compile(schema);
    compiled = {
      goals: success.oneOf.length,
      task: one({ ...taskSchema, properties: { ...taskSchema.properties, success } }),
      scene: one({ definitions, $ref: '#/definitions/scene' }),
      actions: one({ definitions, $ref: '#/definitions/actions' }),
    };
  }
  return compiled;
}
function check(validate: ValidateFunction, value: unknown, what: string, at = '') {
  if (validate(value)) return;
  const err = validate.errors![0];
  throw new InputError(at + err.instancePath || '/', err.message || `Invalid ${what}`);
}
// A scene file, checked where a host reads it. Its name is its file's.
export function readSceneFile(value: unknown): SceneFile {
  check(validators().scene, value, 'scene', '/scene');
  return value as SceneFile;
}
// The scenes the repository ships, by name.
let shipped: Record<string, SceneFile> | undefined;
export const builtinScenes = () =>
  (shipped ??= Object.fromEntries(sceneFiles.map(readSceneFile).map((scene) => [scene.id!, scene])));
// Looks a scene up by name among them, and the scenes it extends in turn.
export const loadBuiltin: SceneLoader = (name) =>
  Object.hasOwn(builtinScenes(), name) ? { scene: builtinScenes()[name], load: loadBuiltin } : undefined;
// The robot a workcell is a revision of.
export const robotOf = (workcell: Pick<Workcell, 'id'>) => workcell.id.split('@')[0];
export const seedsOf = (task: Pick<Task, 'episodes'>) =>
  Array.isArray(task.episodes) ? task.episodes.map((e) => e.seed) : task.episodes.seeds;
// The catalog entries of a scene's objects by their names in the scene, after checking each object and the start of
// its moving parts, and the workcell's objects by their catalog names. An object is the catalog object of its name,
// or an instance of the one it names as its asset.
function declaredObjects(scene: Scene, workcell: Workcell) {
  const catalog = new Map(workcell.objects.map((o) => [o.name, o])),
    entries = new Map<string, Workcell['objects'][number]>(),
    // The bodies of the objects' moving parts in the scene's model, which are named after the object and the part.
    partBodies = new Map<string, string>();
  scene.objects.forEach((object, i) => {
    const entry = catalog.get(assetOf(object)),
      field = `/scene/objects/${i}`;
    if (!entry)
      throw new InputError(
        field + (object.asset === undefined ? '/name' : '/asset'),
        'Unknown object. The workcell lists its objects'
      );
    if (entries.has(object.name))
      throw new InputError(
        field + '/name',
        'A scene names each object once. Give another instance of a workcell object its own name, and the object as its asset'
      );
    entries.set(object.name, entry);
    for (const joint of entry.joints ?? []) partBodies.set(`${object.name}_${joint.name}`, object.name);
    checkJoints(object.joints, entry, field);
  });
  const clash = scene.objects.findIndex((o) => partBodies.has(o.name));
  if (clash >= 0)
    throw new InputError(
      `/scene/objects/${clash}/name`,
      `The model names a moving part of ${partBodies.get(scene.objects[clash].name)} so. Choose another name`
    );
  return { catalog, entries };
}
// The start positions of an object's moving parts, each a joint of the object within its range, and at zero where a
// seam holds the part.
function checkJoints(joints: Record<string, number> | undefined, entry: Workcell['objects'][number], field: string) {
  for (const [joint, position] of Object.entries(joints ?? {})) {
    const range = entry.joints?.find((j) => j.name === joint)?.range;
    if (!range) throw new InputError(`${field}/joints/${joint}`, "Unknown joint. The workcell lists each object's joints");
    if (!(position >= range[0] && position <= range[1]))
      throw new InputError(`${field}/joints/${joint}`, 'The start position must lie within the joint range');
    if (position !== 0 && seamJoints(entry).includes(joint))
      throw new InputError(`${field}/joints/${joint}`, "A seam starts closed. Start the joints between its two parts at zero");
  }
}
// A task as a file or a run states it, checked against the workcell it runs on. `load` looks up the scenes it names:
// those the repository ships, unless a host that reads files gives its own.
export function resolveTask(value: unknown, workcell: Workcell, load: SceneLoader = loadBuiltin): Task {
  check(validators().task, value, 'task');
  const input = value as Omit<Task, 'scene' | 'horizonTicks'> & { scene: string | SceneFile; horizonTicks?: number };
  if (input.robot !== robotOf(workcell))
    throw new InputError(
      '/robot',
      `Task names the robot ${input.robot}, but the station's workcell is ${workcell.id}. Choose a station of ${input.robot}, or set "robot" to "${robotOf(workcell)}" and check the task on it`
    );
  const horizonTicks = input.horizonTicks ?? horizonRange.default;
  let scene: Scene;
  if (typeof input.scene === 'string') {
    const found = load(input.scene);
    if (!found) throw new InputError('/scene', `Unknown scene ${input.scene}`);
    scene = resolveScene(found.scene, found.load);
  } else scene = resolveScene(input.scene, load);
  const { catalog, entries: declared } = declaredObjects(scene, workcell),
    entries = Array.isArray(input.episodes) ? input.episodes : undefined,
    seeds = seedsOf(input);
  if (new Set(seeds).size !== seeds.length) throw new InputError('/episodes', 'Give the episodes distinct seeds');
  // Each episode is a start of its own: its poses, and the scene's for the objects it gives none.
  for (const [k, entry] of (entries ?? [{} as EpisodeEntry]).entries()) {
    const field = entries ? `/episodes/${k}` : '/episodes',
      posed = (name: string) => entry.poses?.[name];
    const unknown = Object.keys(entry.poses ?? {}).find((name) => !declared.has(name));
    if (unknown) throw new InputError(`${field}/poses/${unknown}`, 'Name an object the scene places');
    for (const [name, pose] of Object.entries(entry.poses ?? {}))
      checkJoints(pose.joints, declared.get(name)!, `${field}/poses/${name}`);
    const missing = scene.objects.findIndex((o) => !posed(o.name) && !o.positionM);
    if (missing >= 0)
      throw new InputError(`/scene/objects/${missing}`, 'Give positionM, or a pose in every episode');
    const starts = startsOf(scene.objects as Placement[], entry.poses);
    checkStart(
      starts,
      starts.map((_, i) => posed(scene.objects[i].name) !== undefined),
      catalog,
      scene,
      (i) => (posed(scene.objects[i].name) ? `${field}/poses/${scene.objects[i].name}` : `/scene/objects/${i}`)
    );
  }
  const plan = input.provenance;
  if (plan) {
    if (plan.candidates.length !== seeds.length)
      throw new InputError('/provenance/candidates', 'Give one candidate per episode, in their order');
    if ((plan.paperTrials !== undefined || plan.paperRejected !== undefined) !== (plan.set === 'validation'))
      throw new InputError('/provenance', 'Only a validation set names the trials of the run it is compared with');
    if (plan.paperTrials && plan.paperTrials.length !== seeds.length)
      throw new InputError('/provenance/paperTrials', 'Give one trial per episode, in their order');
  }
  // A goal names the scene's objects, each an instance of its catalog object.
  const placed = scene.objects,
    success = input.success && resolveGoal(input.success, placed, workcell);
  // An episode's goal fields stand in place of the task's. Each episode's whole goal is checked as the task's is.
  const episodes = entries?.map((entry, k) => {
    if (entry.success === undefined) return entry;
    const goal = { ...input.success, ...entry.success } as Goal;
    if (input.success && goal.type !== input.success.type)
      throw new InputError(`/episodes/${k}/success/type`, "An episode keeps the task's rule and states its own values");
    const problem = validGoal(goal);
    if (problem) throw new InputError(`/episodes/${k}/success${problem.instancePath}`, problem.message || 'Invalid goal');
    return { ...entry, success: resolveGoal(goal, placed, workcell, `/episodes/${k}/success`) };
  });
  return { ...input, horizonTicks, scene, ...(success && { success }), ...(episodes && { episodes }) };
}
// The success rule of one episode: the task's, with the goal fields the episode states in their place.
export function goalOf(task: Task, seed: number): Goal | undefined {
  const k = seedsOf(task).indexOf(seed);
  if (k < 0) throw new InputError('/seed', 'Choose a seed from the task');
  const own = Array.isArray(task.episodes) ? task.episodes[k].success : undefined;
  return own ? ({ ...task.success, ...own } as Goal) : task.success;
}
// The finalizer of MurmurHash3: every bit of its input reaches every bit of its output.
function mix(value: number) {
  value = Math.imul(value ^ (value >>> 16), 0x85ebca6b);
  value = Math.imul(value ^ (value >>> 13), 0xc2b2ae35);
  return (value ^ (value >>> 16)) >>> 0;
}
// Draw k of a seed, uniform in [-1, 1): a hash of the two, so the layouts of neighbouring seeds have nothing in
// common.
function draw(seed: number, k: number) {
  return (2 * mix(mix(seed) + Math.imul(k, 0x9e3779b9))) / 4294967296 - 1;
}
// The objects of a scene as one episode starts them before the seed moves any: where the episode poses them, or
// where the scene does. A posed object draws nothing of its own, and still moves with the object the scene names
// for it.
function startsOf(objects: Placement[], poses: EpisodeEntry['poses']): Placement[] {
  return objects.map((object) => {
    const pose = poses?.[object.name];
    if (!pose) return object;
    const { positionM: _, yawRad: __, rollRad: ___, pitchRad: ____, jitterXYM: _____, ...kept } = object,
      { jitterYawRad: ______, jitterYawMinRad: _______, ...rest } = kept;
    return { ...rest, ...pose };
  });
}
// The seeded turn of object i, by a draw apart from every offset: within its jitterYawRad either way, and by at
// least its jitterYawMinRad.
function seededTurn(objects: Placement[], i: number, seed: number) {
  const { jitterYawRad, jitterYawMinRad = 0 } = objects[i];
  if (jitterYawRad === undefined) return;
  const d = draw(seed, -i);
  return jitterYawMinRad > 0
    ? (d < 0 ? -1 : 1) * (jitterYawMinRad + Math.abs(d) * (jitterYawRad - jitterYawMinRad))
    : d * jitterYawRad;
}
// Where the seed starts object i of a scene. It draws its two horizontal offsets after those of the objects before
// it and its turn apart from every offset, so that an object keeps its offsets when another gains a turn. An object
// that moves with another takes that one's offsets, and that one's turn carries it round that one's place.
function seededStart(objects: Placement[], i: number, seed: number): Pick<Placement, 'positionM' | 'yawRad'> {
  const object = objects[i],
    led = object.jitterWith === undefined ? i : objects.findIndex((o) => o.name === object.jitterWith),
    reach = objects[led].jitterXYM ?? 0,
    own = seededTurn(objects, i, seed),
    swing = led === i ? undefined : seededTurn(objects, led, seed),
    [, , z] = object.positionM;
  let [x, y] = object.positionM;
  if (swing !== undefined) {
    const [lx, ly] = objects[led].positionM,
      c = Math.cos(swing),
      s = Math.sin(swing);
    [x, y] = [lx + (x - lx) * c - (y - ly) * s, ly + (x - lx) * s + (y - ly) * c];
  }
  return {
    positionM: [x + draw(seed, 2 * led + 1) * reach, y + draw(seed, 2 * led + 2) * reach, z],
    ...((own !== undefined || swing !== undefined) && { yawRad: (object.yawRad ?? 0) + (swing ?? 0) + (own ?? 0) }),
  };
}
// The episode of one seed of a task, over `horizonTicks` or the horizon the task suggests: each object where the
// episode poses it, or at the scene's start with its seeded jitter.
export function instantiate(task: Task, seed: number, horizonTicks = task.horizonTicks): EpisodeSpec {
  const k = seedsOf(task).indexOf(seed);
  if (k < 0) throw new InputError('/seed', 'Choose a seed from the task');
  const entry = Array.isArray(task.episodes) ? task.episodes[k] : undefined,
    starts = startsOf(task.scene.objects as Placement[], entry?.poses),
    prompt = entry?.prompt ?? task.prompt;
  return {
    task: task.id,
    seed,
    horizonTicks: checkedHorizon(horizonTicks),
    ...(prompt !== undefined && { prompt }),
    scene: {
      ground: sceneGround(task.scene),
      objects: task.scene.objects.map((object, i) => {
        const pose = entry?.poses?.[object.name];
        if (!pose) return { ...object, ...seededStart(starts, i, seed) };
        const { positionM: _, yawRad: __, rollRad: ___, pitchRad: ____, ...rest } = object,
          // An object that moves with another does so from where the episode poses it, unless the episode poses
          // that other too.
          led = object.jitterWith !== undefined && entry!.poses![object.jitterWith] === undefined;
        return {
          ...rest,
          ...pose,
          ...(led && seededStart(starts, i, seed)),
        };
      }),
    },
  };
}
// The task under another instruction. It words every episode, so the episodes' own instructions go.
export function withTaskPrompt(task: Task, override: string | undefined): Task {
  if (override === undefined) return task;
  const prompt = readTaskPrompt(override),
    worded = Array.isArray(task.episodes) && task.episodes.some((e) => e.prompt !== undefined);
  if (prompt === task.prompt && !worded) return task;
  const { prompt: _, ...rest } = task,
    episodes = Array.isArray(task.episodes) ? task.episodes.map(({ prompt: _, ...e }) => e) : task.episodes;
  return { ...rest, ...(prompt !== undefined && { prompt }), episodes };
}
// Actions a run plays back, checked against the workcell and the run's horizon.
export function readActions(value: unknown, workcell: Workcell, horizonTicks: number): Actions {
  check(validators().actions, value, 'actions', '/actions');
  const actions = value as Actions;
  checkCommands(actions.commands, horizonTicks, workcell);
  return actions;
}
// Joint commands with one more target, merged into the command of its tick.
export function setTarget(commands: Command[], command: Command, workcell: Workcell, horizonTicks: number): Command[] {
  if (command.tick >= horizonTicks) throw new InputError('/tick', 'Target must precede the run horizon');
  const next = commands.filter((c) => c.tick !== command.tick);
  next.push({ tick: command.tick, targets: { ...commands.find((c) => c.tick === command.tick)?.targets, ...command.targets } });
  next.sort((a, b) => a.tick - b.tick);
  checkCommands(next, horizonTicks, workcell);
  return next;
}
