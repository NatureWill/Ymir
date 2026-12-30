import { Ajv } from 'ajv';
import {
  bytes64,
  canonical,
  catalogEntry,
  checkCommands,
  InputError,
  isObject,
  isRemotePolicy,
  readPolicy,
  sampleStride,
  type Command,
  type PolicyProfile,
  type Workcell,
} from './contract';
import { defaultBackend, physicsBackend, type Backend } from '../physics/backend';
import { remotePolicyBrand } from '../policy/remote-policy/registry';
import { checkGripEngine, readGloveGrip, type GloveGrip } from '../physics/glove-grip';
import { readGoal } from './goal';
import { ruleOf, type Goal } from './rules';
import type { Outcome } from './scoring';
import { readSpec, type EpisodeSpec } from './spec';
import taskSchema from './task.schema.json';

// Lists with one entry per object follow the scene's objects.
export interface Sample {
  tick: number;
  joints: number[];
  targets: number[];
  // Position and w, x, y, z orientation of each object.
  objectPoses: number[][];
  // When a declared object has moving parts: each object's joint positions in catalog order, empty for the others.
  objectJoints?: number[][];
  // When a declared object has a seam: how far each cell of each object's seam is severed, empty for the others.
  objectRupture?: number[][];
}
export interface ContactEvent {
  tick: number;
  // `touching` holds the declared positions of the other objects in contact. An object with moving parts
  // also lists the parts the robot touches.
  objects: { table: boolean; robot: string[]; touching: number[]; robotParts?: string[] }[];
}
// What an episode came to: the verdict of its judge, where it had one, under the names its spec gives it.
export type Result = Partial<Outcome> & { task: string; seed: number; tick: number };
export interface Exposure {
  tick: number;
  jpeg: string;
}
export interface RemotePolicyBlock {
  step: number;
  startTick: number;
  endTick: number;
  frames: Exposure[];
  requestMs?: number;
  action: string;
  historyAction?: string;
  // Per-block live measured state sent for `block_state` checkpoints on rollout steps.
  prefixAction?: string;
  submitted: number[][];
  // What a controller profile records of a block beside its targets, where it has them: the tick its first target
  // leaves, and the targets that brake the robot after the block. The profile that recorded them checks them.
  firstEmissionTick?: number;
  braking?: number[][];
}
// The move to the first block, admitted at startTick. Its targets leave one Action period later: the
// plan rows, then the endpoint renewed until measured feedback settles and block 0 starts.
export interface RemotePolicyEntry {
  startTick: number;
  measured: number[];
  durationTicks: number;
  submitted: number[][];
}
export interface RemotePolicyTrace {
  // Controller profiles newer than joint PCHIP name themselves.
  profile?: string;
  heldCommand?: number[];
  protocol: 10;
  model: string;
  geometrySha256: string;
  sensor: 'head_rgb' | 'tcanvas_rgb';
  // True when rollout blocks send live measured Joint81 state in `prefix_action`.
  blockState?: boolean;
  // Inference cadence when not the default synchronous block loop.
  mode?: 'sync' | 'async';
  // What drew the frames: the workbench's view, or a registered policy renderer as its id and build.
  renderer: PolicyRendererName;
  publicationTicks: number;
  prompt: string;
  anchor: 'initial_command' | 'initial_state';
  initialState: string;
  sessionId: string;
  sessionEnded: boolean;
  // PCHIP entry between the first reply and its execution.
  entry?: RemotePolicyEntry;
  blocks: RemotePolicyBlock[];
}
// What drew a policy's frames: the workbench's Three.js view, or a renderer a program registers, named `id:build`.
export type PolicyRendererName = 'ymir-studio@1' | `${string}:${string}`;
export function isPolicyRendererName(value: unknown): value is PolicyRendererName {
  return value === 'ymir-studio@1' || (typeof value === 'string' && /^[\w.@-]+:[\w.@+-]+$/.test(value));
}
// The formats a recording may state. A host writes the default one and reads any of them.
const formats: string[] = [];
let writtenFormat = '';
// Adds a format a recording may state, and as the default the one a host writes from then on.
export function registerRecordingFormat(format: string, isDefault = false): void {
  if (!/^[a-z][a-z0-9-]*@[1-9][0-9]*$/.test(format)) throw new Error(`Invalid recording format ${format}`);
  if (!formats.includes(format)) formats.push(format);
  if (isDefault || !writtenFormat) writtenFormat = format;
}
registerRecordingFormat('ymir-episode@1', true);
// The format a host writes.
export function recordingFormat(): string {
  return writtenFormat;
}
export function isRecordingFormat(format: unknown): format is string {
  return typeof format === 'string' && formats.includes(format);
}
// The session trace of a recording, under whichever of the brand's accepted keys holds it.
export function traceOf(recording: object): RemotePolicyTrace | undefined {
  const record = recording as Record<string, unknown>;
  for (const key of remotePolicyBrand().acceptedTraceKeys)
    if (record[key] !== undefined) return record[key] as RemotePolicyTrace;
}
// A session trace as a recording keeps it: under the trace key of the brand in effect.
export function traceField(trace: RemotePolicyTrace | undefined): Partial<Recording> {
  return trace === undefined ? {} : ({ [remotePolicyBrand().traceKey]: trace } as Partial<Recording>);
}
// One episode as it ran: the spec it ran from, what controlled it, the targets the drivers admitted, the state at
// every sample tick, the contact timeline and what it came to. A replay needs nothing else but the workcell's
// package.
export interface Recording {
  format: string;
  // The engine that integrated the episode, when it is not the default. A replay runs on the same engine.
  physics?: Backend;
  // The grip of the hands, when it is not the package's. A replay drives the commands with the same grip.
  gloveGrip?: GloveGrip;
  // The session trace of a remote policy run. A file keeps it under the trace key of the brand that wrote it, which
  // traceOf reads and traceField writes.
  remotePolicy?: RemotePolicyTrace;
  measuredJoints?: { dtype: '<f8'; shape: [number, number]; data: string };
  policy: PolicyProfile;
  workcell: Workcell;
  spec: EpisodeSpec;
  // The success rule that judged the episode, where it had one.
  goal?: Goal;
  sampleStride: number;
  issued: Command[];
  samples: Sample[];
  contacts: ContactEvent[];
  result: Result;
}
// The controller that produced a model trace checks it against its own profile.
export type TraceReader = (
  input: unknown,
  run: Pick<EpisodeSpec, 'prompt' | 'horizonTicks'>,
  spec: Workcell
) => RemotePolicyTrace;

export const replayTolerance = 1e-7;
const validateCommands = new Ajv().compile({ type: 'array', items: taskSchema.definitions.command });
function vector(value: unknown, length: number): value is number[] {
  return Array.isArray(value) && value.length === length && value.every(Number.isFinite);
}
// Optional fields of a manifest that no engine reads: where the package came from and how its cameras are
// calibrated. A recording made before its package stated one still replays on that package.
const provenance = ['sourceRevision', 'wristCameras', 'tcanvas'];
function sameWorkcell(recorded: unknown, installed: Workcell) {
  if (canonical(recorded) === canonical(installed)) return true;
  if (!isObject(recorded)) return false;
  const stated = Object.entries(installed).filter(([key]) => !provenance.includes(key) || key in recorded);
  return canonical(recorded) === canonical(Object.fromEntries(stated));
}
// A recording, checked against the installed manifest of the workcell it names.
export function readRecording(input: unknown, workcell: Workcell, readTrace: TraceReader): Recording {
  if (
    !isObject(input) ||
    !isRecordingFormat(input.format) ||
    input.sampleStride !== sampleStride ||
    !sameWorkcell(input.workcell, workcell)
  )
    throw new InputError('/recording', 'Incompatible recording, workcell or sample clock');
  const policy = readPolicy(input.policy),
    spec = readSpec(input.spec, workcell),
    rec = input as unknown as Recording,
    horizonTicks = spec.horizonTicks,
    // The scene's objects, each with the catalog entry of its asset.
    objects = spec.scene.objects,
    entries = objects.map((o) => catalogEntry(workcell, o)!);
  const goal = input.goal === undefined ? undefined : readGoal(input.goal, objects, workcell, '/goal');
  if (goal && canonical(goal) !== canonical(input.goal)) throw new InputError('/goal', 'Expected the resolved goal');
  // A recording from another engine names it: one of the engines a host can start.
  const physics = input.physics;
  if (
    physics !== undefined &&
    (!isObject(physics) ||
      typeof physics.id !== 'string' ||
      !physicsBackend(physics.id) ||
      physics.id === defaultBackend ||
      ![physics.engine, physics.version, physics.device].every((v) => typeof v === 'string' && v) ||
      (physics.platform !== undefined && typeof physics.platform !== 'string') ||
      (physics.repeatable !== undefined && typeof physics.repeatable !== 'boolean'))
  )
    throw new InputError('/physics', 'Unsupported recorded physics engine');
  const gloveGrip = input.gloveGrip === undefined ? undefined : readGloveGrip(input.gloveGrip);
  checkGripEngine(gloveGrip, rec.physics?.id ?? defaultBackend);
  // A recording holds one session trace at most, under one of the keys the brand accepts.
  const { id, acceptedTraceKeys } = remotePolicyBrand();
  if (acceptedTraceKeys.filter((key) => input[key] !== undefined).length > 1)
    throw new InputError(`/${id}`, 'Expected one session trace');
  const trace = traceOf(input);
  if (isRemotePolicy(policy)) {
    // A trace names the profile that ran it, unless that is joint PCHIP, whose trace is its station's. A trace that
    // names its profile starts from the held command it records.
    const profile = trace?.profile ?? workcell.station.controller;
    if (
      profile !== policy.profile ||
      (trace?.profile !== undefined && canonical(trace.heldCommand) !== canonical(rec.samples?.[0]?.targets)) ||
      (trace?.sensor === 'tcanvas_rgb' && canonical(trace.heldCommand) !== canonical(rec.samples?.[0]?.joints))
    )
      throw new InputError(`/${id}/profile`, 'Controller, initial HOLD and recorded installation must agree');
    readTrace(trace, spec, workcell);
    const m = rec.measuredJoints;
    if (!m || m.dtype !== '<f8' || canonical(m.shape) !== canonical([horizonTicks + 1, 54]))
      throw new InputError('/measuredJoints', 'Missing 600 Hz joint measurements');
    const bytes = bytes64(m.data),
      view = new DataView(bytes.buffer);
    if (bytes.length !== (horizonTicks + 1) * 54 * 8)
      throw new InputError('/measuredJoints', 'Incorrect measurement byte count');
    for (let i = 0; i < bytes.length; i += 8)
      if (!Number.isFinite(view.getFloat64(i, true)))
        throw new InputError('/measuredJoints', 'Non-finite measurement');
  } else if (trace !== undefined || rec.measuredJoints !== undefined)
    throw new InputError(`/${id}`, `Unexpected ${remotePolicyBrand().label} recording fields`);
  if (!validateCommands(rec.issued)) throw new InputError('/issued', 'Expected tick-indexed joint targets');
  checkCommands(rec.issued, horizonTicks, workcell);
  const n = Math.ceil(horizonTicks / sampleStride) + 1;
  const strings = (v: unknown) => Array.isArray(v) && v.every((x) => typeof x === 'string');
  // Every per-object list has one entry per object of the scene. Objects with moving parts add their joints.
  const count = objects.length;
  const jointNames = entries.map((entry) => entry.joints?.map((j) => j.name) ?? []);
  const jointed = jointNames.some((names) => names.length > 0);
  // An object with a seam adds how far its cells are severed, which only grows.
  const cells = entries.map((entry) => entry.seam?.cells ?? 0),
    sealed = cells.some((n) => n > 0);
  const severed = (value: unknown, before: number[][] | undefined) =>
    Array.isArray(value) &&
    value.length === count &&
    value.every((r, k) => vector(r, cells[k]) && r.every((v, i) => v >= (before?.[k][i] ?? 0) && v <= 1));
  const parts = (value: unknown, k: number) =>
    jointNames[k].length
      ? strings(value) && (value as string[]).every((p) => p === 'base' || jointNames[k].includes(p))
      : value === undefined;
  const perObject = (value: unknown, valid: (value: unknown) => boolean) =>
    Array.isArray(value) && value.length === count && value.every(valid);
  const index = (v: unknown) => Number.isSafeInteger(v) && (v as number) >= 0 && (v as number) < count;
  if (
    !Array.isArray(rec.samples) ||
    rec.samples.length !== n ||
    rec.samples.some(
      (s, i) =>
        !isObject(s) ||
        s.tick !== Math.min(i * sampleStride, horizonTicks) ||
        !vector(s.joints, 54) ||
        !vector(s.targets, 54) ||
        !perObject(s.objectPoses, (pose) => vector(pose, 7)) ||
        (jointed
          ? !Array.isArray(s.objectJoints) ||
            s.objectJoints.length !== count ||
            s.objectJoints.some((q, k) => !vector(q, jointNames[k].length))
          : s.objectJoints !== undefined) ||
        (sealed ? !severed(s.objectRupture, rec.samples[i - 1]?.objectRupture) : s.objectRupture !== undefined)
    )
  )
    throw new InputError('/samples', 'Incomplete or invalid tick samples');
  if (
    !Array.isArray(rec.contacts) ||
    rec.contacts[0]?.tick !== 0 ||
    rec.contacts.some(
      (c, i) =>
        !isObject(c) ||
        !Number.isSafeInteger(c.tick) ||
        c.tick < 0 ||
        c.tick > horizonTicks ||
        (i > 0 && c.tick <= rec.contacts[i - 1].tick) ||
        !perObject(
          c.objects,
          (s) =>
            isObject(s) &&
            typeof s.table === 'boolean' &&
            strings(s.robot) &&
            Array.isArray(s.touching) &&
            s.touching.every(index)
        ) ||
        c.objects.some((s, k) => !parts(s.robotParts, k))
    )
  )
    throw new InputError('/contacts', 'Invalid contact timeline');
  const r = rec.result;
  const validTick = (v: unknown) =>
    typeof v === 'number' && Number.isSafeInteger(v) && v >= 0 && v <= horizonTicks;
  // The goal's rule declares its metrics and their kinds.
  const kinds = {
    number: Number.isFinite,
    tick: validTick,
    'tick?': (v: unknown) => v === null || validTick(v),
    'count?': (v: unknown) =>
      v === undefined || (Number.isSafeInteger(v) && (v as number) >= 0 && (v as number) <= count),
    'events?': (v: unknown) =>
      v === undefined || (Number.isSafeInteger(v) && (v as number) >= 0 && (v as number) <= horizonTicks + 1),
    'number?': (v: unknown) => v === undefined || Number.isFinite(v),
  };
  if (!isObject(r) || r.task !== spec.task || r.seed !== spec.seed || r.tick !== horizonTicks)
    throw new InputError('/result', 'Incomplete episode result');
  // An episode without a goal came to no verdict.
  if (
    goal
      ? typeof r.success !== 'boolean' ||
        typeof r.reason !== 'string' ||
        !Object.entries(ruleOf(goal).metrics).every(([key, kind]) => kinds[kind](r[key as keyof Result])) ||
        // An anytime goal succeeds exactly when it reports the tick that decided it.
        (goal.anytime
          ? !(r.successTick === null || validTick(r.successTick)) || r.success !== (r.successTick !== null)
          : r.successTick !== undefined) ||
        !(r.firstRobotTick === null || validTick(r.firstRobotTick)) ||
        !strings(r.robotGeoms) ||
        !perObject(r.finalObjectPoses, (pose) => vector(pose, 7))
      : r.success !== undefined
  )
    throw new InputError('/result', 'Incomplete episode result');
  return { ...rec, policy, spec, ...(gloveGrip && { gloveGrip }), ...(goal && { goal }) };
}
// The engine build a recording replays on. The machine it ran on is provenance.
const engineOf = ({ physics }: Recording) =>
  physics && { id: physics.id, engine: physics.engine, version: physics.version, device: physics.device };
// A replay runs on the recording's engine. `acrossEngines` instead measures how far another engine parts from it
// under the same commands. Either way the result reports whether the two runs passed or failed alike.
export function compareRecording(reference: Recording, current: Recording, acrossEngines = false) {
  if (
    canonical(reference.spec) !== canonical(current.spec) ||
    canonical(reference.goal) !== canonical(current.goal) ||
    canonical(reference.policy) !== canonical(current.policy) ||
    canonical(reference.gloveGrip) !== canonical(current.gloveGrip) ||
    (!acrossEngines && canonical(engineOf(reference)) !== canonical(engineOf(current))) ||
    reference.samples.length !== current.samples.length
  )
    throw new Error('Replay plan differs');
  let jointErrorRad = 0,
    targetErrorRad = 0,
    objectPositionErrorM = 0,
    quaternionComponentError = 0,
    // In radians and meters, over the joints of objects with moving parts.
    objectJointError = 0,
    // Over the cells of objects with a seam, each severed from 0 to 1.
    ruptureError = 0;
  for (let i = 0; i < reference.samples.length; i++) {
    const a = reference.samples[i],
      b = current.samples[i];
    if (a.tick !== b.tick) throw new Error('Replay sample ticks differ');
    for (let j = 0; j < a.joints.length; j++) {
      jointErrorRad = Math.max(jointErrorRad, Math.abs(a.joints[j] - b.joints[j]));
      targetErrorRad = Math.max(targetErrorRad, Math.abs(a.targets[j] - b.targets[j]));
    }
    if (a.objectPoses.length !== b.objectPoses.length) throw new Error('Replay objects differ');
    for (const [k, p] of a.objectPoses.entries()) {
      const q = b.objectPoses[k];
      for (let j = 0; j < Math.min(3, p.length); j++)
        objectPositionErrorM = Math.max(objectPositionErrorM, Math.abs(p[j] - q[j]));
      for (let j = 3; j < p.length; j++)
        quaternionComponentError = Math.max(quaternionComponentError, Math.abs(p[j] - q[j]));
    }
    if (canonical(a.objectJoints?.map((q) => q.length)) !== canonical(b.objectJoints?.map((q) => q.length)))
      throw new Error('Replay objects differ');
    a.objectJoints?.forEach((q, k) =>
      q.forEach((v, j) => (objectJointError = Math.max(objectJointError, Math.abs(v - b.objectJoints![k][j]))))
    );
    if (canonical(a.objectRupture?.map((r) => r.length)) !== canonical(b.objectRupture?.map((r) => r.length)))
      throw new Error('Replay objects differ');
    a.objectRupture?.forEach((r, k) =>
      r.forEach((v, i) => (ruptureError = Math.max(ruptureError, Math.abs(v - b.objectRupture![k][i]))))
    );
  }
  if (
    reference.measuredJoints &&
    current.measuredJoints &&
    reference.measuredJoints.data !== current.measuredJoints.data
  ) {
    const a = new DataView(bytes64(reference.measuredJoints.data).buffer);
    const b = new DataView(bytes64(current.measuredJoints.data).buffer);
    for (let i = 0; i < a.byteLength; i += 8)
      jointErrorRad = Math.max(jointErrorRad, Math.abs(a.getFloat64(i, true) - b.getFloat64(i, true)));
  }
  const sameContacts = canonical(reference.contacts) === canonical(current.contacts);
  const sameActions = canonical(reference.issued) === canonical(current.issued);
  const referenceResult = reference.result,
    actual = current.result;
  const sameVerdict = Object.keys(actual).every((k) => {
    const key = k as keyof typeof actual;
    const a = referenceResult[key],
      b = actual[key];
    if (typeof a === 'number' && typeof b === 'number') return Math.abs(a - b) <= replayTolerance;
    if (key === 'finalObjectPoses') {
      const p = [a].flat(2) as number[],
        q = [b].flat(2) as number[];
      return (
        Math.max(objectPositionErrorM, quaternionComponentError) <= replayTolerance &&
        p.length === q.length &&
        p.every((v, i) => Math.abs(v - q[i]) <= replayTolerance)
      );
    }
    return canonical(a) === canonical(b);
  });
  const matches =
    sameContacts &&
    sameActions &&
    sameVerdict &&
    Math.max(
      jointErrorRad,
      targetErrorRad,
      objectPositionErrorM,
      quaternionComponentError,
      objectJointError,
      ruptureError
    ) <= replayTolerance;
  return {
    matches,
    sameContacts,
    sameActions,
    sameVerdict,
    sameOutcome:
      reference.result.success === current.result.success && reference.result.reason === current.result.reason,
    jointErrorRad,
    targetErrorRad,
    objectPositionErrorM,
    quaternionComponentError,
    // Present when the recording has moving parts, so other comparisons keep their form.
    ...(reference.samples[0]?.objectJoints && { objectJointError }),
    ...(reference.samples[0]?.objectRupture && { ruptureError }),
    tolerance: replayTolerance,
    samples: current.samples.length,
  };
}
