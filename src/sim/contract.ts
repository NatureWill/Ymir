import { isRemotePolicyId, remotePolicyBrand, remotePolicyProfile } from '../policy/remote-policy/registry';

// The profiles of what can control a robot. A recording names one, and a replay drives its targets under it.
export const policies = {
  // The targets stand: the robot keeps its start pose.
  hold: { id: 'hold', version: 1 },
  // Joint targets played back at their ticks through the robot's drivers.
  actions: { id: 'actions', version: 1 },
  // Interactive or scripted dual-arm end-effector teleoperation through the robot's drivers.
  teleop: { id: 'teleop', version: 1 },
  teacher: { id: 'teacher', version: 1, observation: 'privileged-state', decisionHz: 60 },
} as const;
export type PolicyName = keyof typeof policies;
export const manipulationPolicy = policies.teleop;
// The teleoperation profiles a recording may name. A host runs the first and replays either.
const teleopVersions = [1, 2] as const;
export type TeleopPolicy = { id: 'teleop'; version: (typeof teleopVersions)[number] };
// How a teacher moves the robot. `human` paces and shapes its movements after a person's, and a run opts into it.
export const teacherStyles = ['baseline', 'human'] as const;
export type TeacherStyle = (typeof teacherStyles)[number];
// The teacher in the human style. The profile names the style, so a recording tells the two apart, and the baseline
// teacher keeps the profile its recordings already carry.
export const humanTeacherPolicy = { ...policies.teacher, style: 'human' } as const;
// The remote policy under one controller profile: the id of the brand in effect, and the profile a station names.
export interface RemotePolicy {
  id: string;
  version: number;
  profile: string;
}
export type PolicyProfile = (typeof policies)[PolicyName] | typeof humanTeacherPolicy | TeleopPolicy | RemotePolicy;
// Whether a policy profile is the remote policy's.
export function isRemotePolicy(policy: { id: string } | undefined): policy is RemotePolicy {
  return policy !== undefined && isRemotePolicyId(policy.id);
}
// The remote policy of a station, which names its controller profile. A station without one has no remote policy.
export function stationPolicy(spec: Pick<Workcell, 'station'>): RemotePolicy {
  const { id, controller } = spec.station;
  const profile = controller === undefined ? undefined : remotePolicyProfile(controller);
  if (!profile) throw new InputError('/policy', `Station ${id} has no ${remotePolicyBrand().label} controller`);
  return profile.policy;
}
// The policy a recording names: one of the profiles a host runs or replays. The remote policy is one under any id
// the brand accepts, with a registered controller profile at its version.
export function readPolicy(value: unknown): PolicyProfile {
  const fixed = [...Object.values(policies), humanTeacherPolicy, ...teleopVersions.map((version) => ({ id: 'teleop', version }))];
  const policy = fixed.find((p) => canonical(p) === canonical(value)) as PolicyProfile | undefined;
  if (policy) return policy;
  if (
    isObject(value) &&
    isRemotePolicyId(value.id) &&
    typeof value.profile === 'string' &&
    canonical(value) === canonical({ ...remotePolicyProfile(value.profile)?.policy, id: value.id })
  )
    return { id: value.id, version: value.version as number, profile: value.profile };
  throw new InputError('/policy', 'Unsupported recorded policy profile');
}
// The range of a run's horizon in physics ticks, and the horizon of a task that suggests none.
export const horizonRange = { minimum: 1, maximum: 144000, default: 18000 };
export function checkedHorizon(value: unknown): number {
  if (
    typeof value !== 'number' ||
    !Number.isSafeInteger(value) ||
    value < horizonRange.minimum ||
    value > horizonRange.maximum
  )
    throw new InputError('/horizonTicks', `Expected a run horizon of 1–${horizonRange.maximum.toLocaleString('en')} physics ticks`);
  return value;
}
export function ticksFromSeconds(seconds: number, hz: number): number {
  if (!Number.isFinite(seconds) || seconds < horizonRange.minimum / hz || seconds > horizonRange.maximum / hz)
    throw new InputError(
      '/time-limit',
      'Choose a simulation duration between one physics tick and ' + horizonRange.maximum / hz + ' seconds'
    );
  return Math.round(seconds * hz);
}
export const sampleStride = 12;
export type Vec3 = [number, number, number];
// How a workcell profile dresses the operator's Orbit view: `always` shows its decorative housing, `toggle` lets the
// operator show or hide it, and `off` draws none. `asset` names the housing's files.
export const housingModes = ['always', 'toggle', 'off'] as const;
export type HousingMode = (typeof housingModes)[number];
// One robot's installation configuration, which the hosts load: what a workcell profile states of its robot, built
// from the hardware archive with `archiveSha256`. `scene` names the scene the installation stands in: its table and
// fixtures, on which a scene that states none of its own is set. `library` names the library of objects its stations
// offer, which `prepare:assets` builds. A host may add libraries of its own to it. The rest are the profile's
// defaults, each optional: the station a host opens, the grip of the hands, the look of the work surface, the
// housing of the Orbit view, and the digest of the remote policy's training geometry.
export interface Installation {
  id: string;
  archiveSha256: string;
  scene: string;
  library: string;
  stations: Record<string, Omit<Station, 'id'>>;
  defaultStation?: string;
  defaultGloveGrip?: string;
  tableLook?: string;
  housing?: { mode: HousingMode; asset?: string };
  trainingGeometrySha256?: string;
}
// A station is one robot installation. `controller` names its remote-policy controller profile, where it has one,
// and `machineId` the machine it stands for, where it stands for one.
export interface Station {
  id: string;
  mountHeightM: number;
  controller?: string;
  machineId?: string;
}
const stationName = /^[A-Za-z][A-Za-z0-9_-]{0,31}$/;
const assetName = /^[a-z][a-z0-9_-]{0,31}$/;
function validStation(s: unknown): s is Omit<Station, 'id'> {
  return (
    isObject(s) &&
    Object.keys(s).every((k) => ['id', 'mountHeightM', 'controller', 'machineId'].includes(k)) &&
    typeof s.mountHeightM === 'number' &&
    Number.isFinite(s.mountHeightM) &&
    s.mountHeightM >= 0 &&
    (s.controller === undefined || (typeof s.controller === 'string' && remotePolicyProfile(s.controller) !== undefined)) &&
    (s.machineId === undefined || (typeof s.machineId === 'string' && s.machineId.length > 0))
  );
}
// An installation file, checked where a host loads it. A station's controller is one of the registered profiles, so
// a program registers its own before it loads an installation that names them.
export function readInstallation(value: unknown): Installation {
  if (
    !isObject(value) ||
    typeof value.id !== 'string' ||
    typeof value.archiveSha256 !== 'string' ||
    typeof value.scene !== 'string' ||
    typeof value.library !== 'string' ||
    !isObject(value.stations) ||
    !Object.entries(value.stations).every(
      ([name, s]) => stationName.test(name) && validStation(s) && !('id' in s)
    ) ||
    (value.defaultStation !== undefined &&
      (typeof value.defaultStation !== 'string' || !Object.hasOwn(value.stations, value.defaultStation))) ||
    (value.defaultGloveGrip !== undefined && typeof value.defaultGloveGrip !== 'string') ||
    (value.tableLook !== undefined && (typeof value.tableLook !== 'string' || !assetName.test(value.tableLook))) ||
    (value.housing !== undefined &&
      (!isObject(value.housing) ||
        !(housingModes as readonly unknown[]).includes(value.housing.mode) ||
        (value.housing.asset !== undefined &&
          (typeof value.housing.asset !== 'string' || !assetName.test(value.housing.asset))))) ||
    (value.trainingGeometrySha256 !== undefined &&
      (typeof value.trainingGeometrySha256 !== 'string' || !/^[a-f0-9]{64}$/.test(value.trainingGeometrySha256)))
  )
    throw new InputError('/installation', 'Invalid installation file');
  return value as unknown as Installation;
}
// The station a host opens where none is named: the installation's default, or `nominal`.
export function defaultStation(installation: Installation): string {
  return installation.defaultStation ?? 'nominal';
}
export function readStation(name: unknown, installation: Installation): string {
  if (typeof name !== 'string' || !Object.hasOwn(installation.stations, name))
    throw new InputError(
      '/station',
      'Choose a configured station: ' + Object.keys(installation.stations).join(', ')
    );
  return name;
}
export interface Joint {
  name: string;
  kind: 'arm' | 'hand';
  lower: number;
  upper: number;
  speed: number;
  effort: number;
  home: number;
}
export interface Workcell {
  schemaVersion: 1;
  id: string;
  engine: string;
  physicsHz: number;
  modelFile: string;
  packageSha256: string;
  modelSha256: string;
  // The meshes drawn but never collided, kept outside the physics model.
  visualsFile: string;
  visualsSha256: string;
  // The robot and object MJCF with their meshes, from which each task compiles its own scene.
  partsFile: string;
  partsSha256: string;
  joints: Joint[];
  // The hand executor follows each admitted target through this tracker before the servo sees it.
  handTracker: {
    algorithm: 'stream_tracker_v3';
    execution: { id: 'wuji-v2-mit@1'; commandHz: 250 };
    segmentS: number;
    responseTimeS: number;
    dampingRatio: number;
    velocityRadS: number;
    accelerationRadS2: number;
    jerkRadS3: number;
  };
  // Each arm projects an admitted target into the driver envelope, then follows it through
  // this tracker. Limits are per joint, J1–J7, and apply to both arms.
  armTracker: {
    algorithm: 'stream_tracker_v3';
    segmentS: number;
    responseTimeS: number;
    dampingRatio: number;
    velocityRadS: number[];
    accelerationRadS2: number[];
    jerkRadS3: number[];
    eefAngularVelocityRadS: number;
    admission: {
      lowerRad: number[];
      upperRad: number[];
      coupled: { coefficients: number[]; upperBoundRad: number }[];
      // Where a driver's soft avoidance of each travel limit begins, per joint, inside the admitted travel, or null
      // for a joint that has none. A robot description states them, and a driver that models the avoidance reads
      // them. Admission itself ends at lowerRad and upperRad.
      softLowerRad?: (number | null)[];
      softUpperRad?: (number | null)[];
    };
  };
  // The geoms of each hand that touch objects, as a measurement names them: its palm, its fingers and, among the
  // fingers', its fingertips. A rule tells the hands apart by them.
  hands: Record<'left' | 'right', { palm: string[]; fingers: string[]; tips: string[] }>;
  // The work surface of the installation's scene, which the package's own model holds.
  environments: Environment[];
  // The libraries the objects come from, each the build a host found installed: the installation's library first,
  // then those the host adds to it, as a program's own objects.
  libraries: Pick<Library, 'id' | 'packageSha256' | 'objectParts' | 'partsFile' | 'partsSha256'>[];
  // The objects a scene may place, library by library, in each library's order. A name belongs to one object. `boundsM` encloses the collision geometry in
  // the object frame, minimum then maximum corner, so the origin rests -boundsM[0][2] above a support.
  // A fixed `marker` is a weightless mocap body that collides with nothing and stays where the task
  // places it. Its bounds enclose its shape. A container's `interiorM` is its open inside, a box within
  // its bounds in the same frame. A round container's `interiorRadiusM` narrows it to the upright cylinder
  // of that radius about the box's vertical axis, within the box. A `fixed` object is a mocap body that collides: the task places it and
  // nothing moves its base. `linearDampingPerS` is the rate at which a drag slows its travel, and
  // `angularSpeedLimitRadS` the fastest its base may turn. `joints` lists an object's moving parts; then massKg includes them and the
  // bounds hold them at joint zero. `affordances` names, for each affordance the object declares, the
  // colliding primitive geoms of its base in the model that carry it.
  objects: {
    name: string;
    marker?: true;
    fixed?: true;
    massKg: number;
    linearDampingPerS?: number;
    angularSpeedLimitRadS?: number;
    color: string;
    boundsM: [Vec3, Vec3];
    interiorM?: [Vec3, Vec3];
    interiorRadiusM?: number;
    joints?: ObjectJoint[];
    affordances?: Partial<Record<Affordance, string[]>>;
    sites?: ObjectSite[];
    seam?: ObjectSeam;
    blade?: ObjectBlade;
  }[];
  camera: {
    name: string;
    opticalFrame: string;
    positionM: number[];
    cameraAxesWorld: number[][];
    verticalFovDeg: number;
    width: number;
    height: number;
    calibration: string;
  };
  solver: { integrator: string; solver: string; cone: string; impratio: number; iterations: number; tolerance: number };
  // The digest of the URDF the package was built from.
  urdfSha256: string;
  meshSetSha256: string;
  station: Station;
  archiveSha256: string;
  // The revision of the hardware description the package was built from, where the workcell profile states one.
  sourceRevision?: string;
  // The calibrated cameras on the wrists and the composite observation drawn from them and the head camera, where
  // the robot description states them. A view without them falls back to the nominal calibration.
  wristCameras?: WristCameras;
  tcanvas?: TCanvas;
}
// One calibrated wrist camera: the body of the model it is fixed to, its frame in that body's as a row-major 4 × 4
// transform, with +X right, +Y up and the view along -Z, and its horizontal and vertical focal lengths in pixels of
// the calibration image.
export interface WristCamera {
  body: string;
  bodyFromCamera: number[];
  focalLengthPx: [number, number];
}
// The wrist cameras of both arms, calibrated at an image of `imageSize` pixels, width then height. `hiddenParts`
// are substrings of the names of the drawn shapes a wrist camera does not see: its own mount around the lens.
export interface WristCameras {
  imageSize: [number, number];
  left: WristCamera;
  right: WristCamera;
  hiddenParts: string[];
}
// The composite observation of the head and both wrist cameras, `width` × `height` pixels. The head view is drawn at
// its calibrated vertical focal length for an image of `imageSize`, `fittedHeight` rows high, and placed `padY` rows
// down a band `height` rows high at the top. The wrist views follow side by side below that band, each `width`
// columns wide and `fittedHeight` rows high, `padY` rows down.
export interface TCanvas {
  width: number;
  height: number;
  head: { imageSize: [number, number]; focalLengthPx: number; height: number; fittedHeight: number; padY: number };
  wrist: { width: number; fittedHeight: number; padY: number };
}
// What a catalog object's shape is for: `handle`, where a hand takes the object, and `head`, the striking head of
// a tool. Only the teachers read them.
export const affordances = ['handle', 'head'] as const;
export type Affordance = (typeof affordances)[number];
// A moving part of a catalog object on one joint to its base, both named by the part. The model names the joint
// and the part's body object_part. A hinge's range is in radians and a slide's in meters, and it holds zero, the
// pose the catalog draws.
// A named point of an object that a rule reads, as a spout's outlet or a spoon's bowl: in the frame of the object's
// base, or of the part it names, with a unit axis where a direction belongs to it. A measurement gives it in the world.
export interface ObjectSite {
  name: string;
  part?: string;
  posM: Vec3;
  axis?: Vec3;
}
// A moving part of an object and its joint. A part hangs on the object's base, or on the part before it that it
// names as its `parent`, as a lever on a door's leaf.
export interface ObjectJoint {
  name: string;
  parent?: string;
  kind: 'hinge' | 'slide';
  range: [number, number];
}
// What holds two of an object's parts, or a part and its base, closed until a blade severs it: a glued flap or a taped
// lid. It lies along the straight line between two sites of its first part, in equal cells counted from the first
// site, and holds the two parts as they stand at joint zero. A tick's contacts of a blade with either part within
// `reachM` of the line cut when they press with at least `minLoadN` together. Each then spends its normal force times
// its slip on the cell nearest to it, and a cell gives way for good once `toughnessJPerM` times its length is spent.
export interface ObjectSeam {
  parts: [string, string];
  line: [string, string];
  cells: number;
  reachM: number;
  minLoadN: number;
  toughnessJPerM: number;
}
// What of an object cuts a seam: its collision shape within `radiusM` of one of its sites.
export interface ObjectBlade {
  site: string;
  radiusM: number;
}
const seamCells = 64;
// The joints that move one side of an object's seam against the other: those between its two parts, over the part
// they both hang on.
export function seamJoints({ seam, joints = [] }: Pick<Workcell['objects'][number], 'seam' | 'joints'>): string[] {
  if (!seam) return [];
  const chain = (part: string | undefined): string[] =>
    part === undefined || part === 'base' ? [] : [part, ...chain(joints.find((j) => j.name === part)?.parent)];
  const [first, second] = seam.parts.map(chain);
  return [...first.filter((j) => !second.includes(j)), ...second.filter((j) => !first.includes(j))];
}
// An environment's work surface is a box named table_top: its top height, and its horizontal extent, minimum then
// maximum x and y. The measurements' `table` contact is contact with it.
export interface Environment {
  name: string;
  tableTopM: number;
  tableAreaM: [[number, number], [number, number]];
}
// The environment of a task that names none.
export const defaultEnvironment = 'workstation';
const environmentName = /^[a-z][a-z0-9_]{0,31}$/;
export function environmentOf(spec: Workcell, name = defaultEnvironment): Environment {
  const found = spec.environments.find((e) => e.name === name);
  if (!found)
    throw new InputError(
      '/environment',
      'Choose an environment of the workcell: ' + spec.environments.map((e) => e.name).join(', ')
    );
  return found;
}
export interface Command {
  tick: number;
  targets: Record<string, number>;
}
// The names a catalog, a scene and a model give their objects, and the colors a scene gives them.
export const objectName = /^[a-z][a-z0-9_]{0,31}$/;
export const objectColor = /^#[0-9a-fA-F]{6}$/;
// A catalog object where a scene or an episode places it.
export interface Placement {
  // The object's name in the scene, which no other object of the scene has. Rules, `jitterWith`, episode poses,
  // contacts and recordings name the object by it.
  name: string;
  // The catalog object this one is an instance of, where that is not its name: a scene places several instances of
  // one catalog object, each under a name of its own. A resolved scene omits it where it equals the name.
  asset?: string;
  // The color the instance's untextured primitive shapes draw in, in place of the catalog's: #rrggbb.
  color?: string;
  positionM: Vec3;
  yawRad?: number;
  // A turn about the world x axis before the yaw. Only a task that tips an object over sets it.
  rollRad?: number;
  // A turn about the world y axis after the roll and before the yaw, for an object that rests leaning.
  pitchRad?: number;
  jitterXYM?: number;
  // A seeded turn about the vertical within this angle either way, added to yawRad.
  jitterYawRad?: number;
  // The least of that turn: the seed then turns the object by an angle between the two, to either side.
  jitterYawMinRad?: number;
  // Another object of the scene that this one moves with: it takes that one's horizontal offsets in place of its
  // own, and that one's seeded turn carries it round that one's place, so that the two start as posed against each
  // other: a lid on its pot, discs on their peg, a tube in its rack.
  jitterWith?: string;
  // Start positions of the object's moving parts by joint name, in radians or meters. A joint it omits starts at
  // zero.
  joints?: Record<string, number>;
}
// Where one object starts in one episode, and where its moving parts start, in place of the scene's.
export type Pose = Pick<Placement, 'positionM' | 'yawRad' | 'pitchRad' | 'rollRad' | 'joints'>;
// The catalog object a scene's object is an instance of: its asset, or its own name where it states none.
export function assetOf(obj: { name: string; asset?: string }): string {
  return obj.asset ?? obj.name;
}
// The catalog entry of a scene's object, or nothing where the workcell has no such object.
export function catalogEntry(spec: Pick<Workcell, 'objects'>, obj: { name: string; asset?: string }) {
  const asset = assetOf(obj);
  return spec.objects.find((o) => o.name === asset);
}
// A catalog entry as one instance of it stands in a scene: under the instance's name, in the instance's color where
// it states one, with the affordance geoms named after the instance, as the scene's model names them. An instance
// that is the catalog object itself keeps the entry.
export function instanceEntry(
  entry: Workcell['objects'][number],
  { name, color }: { name: string; color?: string }
): Workcell['objects'][number] {
  if (name === entry.name && color === undefined) return entry;
  const renamed = (geom: string) =>
    geom === entry.name || geom.startsWith(entry.name + '_') ? name + geom.slice(entry.name.length) : geom;
  return {
    ...entry,
    name,
    color: color ?? entry.color,
    ...(entry.affordances && {
      affordances: Object.fromEntries(
        Object.entries(entry.affordances).map(([affordance, geoms]) => [affordance, geoms.map(renamed)])
      ),
    }),
  };
}
export class InputError extends Error {
  constructor(
    public readonly field: string,
    message: string
  ) {
    super(`${field}: ${message}`);
  }
}
// An instruction for a policy, or nothing for a blank one.
export function readTaskPrompt(prompt: string | undefined): string | undefined {
  if (!prompt?.trim()) return;
  if (new TextEncoder().encode(prompt).length > 4096)
    throw new InputError('/prompt', 'Task prompts can use up to 4096 UTF-8 bytes');
  return prompt;
}
export function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}
export function canonical(value: unknown): string {
  if (Array.isArray(value)) return '[' + value.map(canonical).join(',') + ']';
  if (isObject(value))
    return (
      '{' +
      Object.keys(value)
        .sort()
        .map((k) => JSON.stringify(k) + ':' + canonical(value[k]))
        .join(',') +
      '}'
    );
  return JSON.stringify(value);
}
export async function sha256(bytes: Uint8Array<ArrayBuffer>): Promise<string> {
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return Array.from(digest, (b) => b.toString(16).padStart(2, '0')).join('');
}
type Base64Bytes = Uint8Array & { toBase64?: () => string };
type Base64Ctor = typeof Uint8Array & { fromBase64?: (value: string) => Uint8Array<ArrayBuffer> };

export function base64(bytes: Uint8Array) {
  const native = (bytes as Base64Bytes).toBase64;
  if (typeof native === 'function') return native.call(bytes);
  let raw = '';
  for (let i = 0; i < bytes.length; i += 8192) raw += String.fromCharCode(...bytes.subarray(i, i + 8192));
  return btoa(raw);
}
export function bytes64(value: string) {
  if (typeof value !== 'string') throw new Error('Expected base64 data');
  const fromBase64 = (Uint8Array as Base64Ctor).fromBase64;
  if (typeof fromBase64 === 'function') return fromBase64(value);
  return Uint8Array.from(atob(value), (c) => c.charCodeAt(0));
}
export function fingerprint(value: unknown) {
  return sha256(new TextEncoder().encode(canonical(value)));
}
// The admission envelope lies within each arm's travel and admits its home pose.
function validArmTracker(m: Workcell) {
  const t = m.armTracker;
  const vector = (v: unknown): v is number[] =>
    Array.isArray(v) && v.length === 7 && v.every(Number.isFinite);
  if (
    !isObject(t) ||
    t.algorithm !== 'stream_tracker_v3' ||
    ![t.segmentS, t.responseTimeS, t.dampingRatio, t.eefAngularVelocityRadS].every(
      (v) => Number.isFinite(v) && v > 0
    ) ||
    ![t.velocityRadS, t.accelerationRadS2, t.jerkRadS3].every((v) => vector(v) && v.every((x) => x > 0)) ||
    !isObject(t.admission)
  )
    return false;
  const { lowerRad: lower, upperRad: upper, coupled, softLowerRad: softLower, softUpperRad: softUpper } = t.admission;
  // A soft limit lies inside the admitted travel, and a joint's lower one below its upper one.
  const soft = (v: unknown): v is (number | null)[] =>
    v === undefined || (Array.isArray(v) && v.length === 7 && v.every((x) => x === null || Number.isFinite(x)));
  if (
    !vector(lower) ||
    !vector(upper) ||
    lower.some((lo, i) => !(lo < upper[i])) ||
    !soft(softLower) ||
    !soft(softUpper) ||
    lower.some((lo, i) => {
      const from = softLower?.[i] ?? lo,
        to = softUpper?.[i] ?? upper[i];
      return !(lo <= from && from < to && to <= upper[i]);
    }) ||
    !Array.isArray(coupled) ||
    coupled.some(
      (c) =>
        !isObject(c) ||
        !vector(c.coefficients) ||
        c.coefficients.every((x) => x === 0) ||
        !Number.isFinite(c.upperBoundRad)
    )
  )
    return false;
  return ['left', 'right'].every((side) => {
    const arm = Array.from({ length: 7 }, (_, i) =>
      m.joints.find((j) => j.name === `${side}_joint${i + 1}` && j.kind === 'arm')
    );
    return (
      arm.every(
        (j, i) => j && j.lower <= lower[i] && upper[i] <= j.upper && lower[i] <= j.home && j.home <= upper[i]
      ) &&
      coupled.every(
        ({ coefficients, upperBoundRad }) =>
          coefficients.reduce((sum, c, i) => sum + c * arm[i]!.home, 0) <= upperBoundRad
      )
    );
  });
}
function validSeam({ seam, sites = [], joints = [] }: Workcell['objects'][number]) {
  const pair = (v: unknown) => Array.isArray(v) && v.length === 2 && v.every((x) => typeof x === 'string') && v[0] !== v[1];
  if (!isObject(seam) || !pair(seam.parts) || !pair(seam.line)) return false;
  const ends = seam.line.map((name) => sites.find((s) => s.name === name));
  return (
    seam.parts.every((part) => part === 'base' || joints.some((j) => j.name === part)) &&
    ends.every((end) => end && (end.part ?? 'base') === seam.parts[0]) &&
    ends[0]!.posM.some((v, i) => v !== ends[1]!.posM[i]) &&
    Number.isSafeInteger(seam.cells) &&
    seam.cells >= 1 &&
    seam.cells <= seamCells &&
    [seam.reachM, seam.toughnessJPerM].every((v) => Number.isFinite(v) && v > 0) &&
    Number.isFinite(seam.minLoadN) &&
    seam.minLoadN >= 0
  );
}
// Each object has a unique name, a positive mass or none as a marker, a display color and nonempty
// bounds, and a container's interior lies within its bounds. A marker neither is fixed nor has joints.
function validObjects(m: Workcell) {
  const color = (v: unknown) => typeof v === 'string' && /^#[0-9a-f]{6}$/.test(v);
  const joints = (v: unknown) =>
    Array.isArray(v) &&
    v.length > 0 &&
    v.every(
      (j, i) =>
        isObject(j) &&
        typeof j.name === 'string' &&
        /^[a-z][a-z0-9_]{0,31}$/.test(j.name) &&
        j.name !== 'base' &&
        (j.parent === undefined || v.slice(0, i).some((before) => isObject(before) && before.name === j.parent)) &&
        (j.kind === 'hinge' || j.kind === 'slide') &&
        Array.isArray(j.range) &&
        j.range.length === 2 &&
        j.range.every(Number.isFinite) &&
        j.range[0] <= 0 &&
        0 <= j.range[1] &&
        j.range[0] < j.range[1]
    ) &&
    new Set(v.map((j) => j.name)).size === v.length;
  const box = (v: unknown, n: number) =>
    Array.isArray(v) &&
    v.length === 2 &&
    v.every((c) => Array.isArray(c) && c.length === n && c.every(Number.isFinite)) &&
    v[0].every((lo: number, i: number) => lo < v[1][i]);
  return (
    Array.isArray(m.objects) &&
    m.objects.length > 0 &&
    m.objects.every(
      (o) =>
        isObject(o) &&
        typeof o.name === 'string' &&
        /^[a-z][a-z0-9_]{0,31}$/.test(o.name) &&
        Number.isFinite(o.massKg) &&
        (o.marker === undefined
          ? o.massKg > 0
          : o.marker === true && o.massKg === 0 && o.fixed === undefined && o.joints === undefined) &&
        (o.fixed === undefined || o.fixed === true) &&
        [o.linearDampingPerS, o.angularSpeedLimitRadS].every(
          (rate) => rate === undefined || (Number.isFinite(rate) && rate > 0 && !o.fixed && !o.marker)
        ) &&
        (o.joints === undefined || joints(o.joints)) &&
        color(o.color) &&
        box(o.boundsM, 3) &&
        (o.interiorM === undefined ||
          (box(o.interiorM, 3) &&
            o.interiorM[0].every((lo, i) => o.boundsM[0][i] <= lo && o.interiorM![1][i] <= o.boundsM[1][i]))) &&
        (o.interiorRadiusM === undefined ||
          (o.interiorM !== undefined &&
            Number.isFinite(o.interiorRadiusM) &&
            o.interiorRadiusM > 0 &&
            [0, 1].every((i) => 2 * o.interiorRadiusM! <= o.interiorM![1][i] - o.interiorM![0][i]))) &&
        (o.sites === undefined ||
          (Array.isArray(o.sites) &&
            o.sites.length > 0 &&
            new Set(o.sites.map((s) => s?.name)).size === o.sites.length &&
            o.sites.every(
              (s) =>
                isObject(s) &&
                typeof s.name === 'string' &&
                /^[a-z][a-z0-9_]{0,31}$/.test(s.name) &&
                (s.part === undefined || o.joints?.some((j) => j.name === s.part) === true) &&
                [s.posM, ...(s.axis === undefined ? [] : [s.axis])].every(
                  (v) => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite)
                )
            ))) &&
        (o.seam === undefined || validSeam(o)) &&
        (o.blade === undefined ||
          (isObject(o.blade) &&
            !o.marker &&
            o.sites?.some((s) => s.name === o.blade!.site) === true &&
            Number.isFinite(o.blade.radiusM) &&
            o.blade.radiusM > 0)) &&
        (o.affordances === undefined ||
          (isObject(o.affordances) &&
            Object.entries(o.affordances).every(
              ([name, geoms]) =>
                (affordances as readonly string[]).includes(name) &&
                Array.isArray(geoms) &&
                geoms.length > 0 &&
                geoms.every((g) => typeof g === 'string') &&
                new Set(geoms).size === geoms.length
            )))
    ) &&
    new Set(m.objects.map((o) => o.name)).size === m.objects.length
  );
}
function validEnvironments(m: Workcell) {
  const area = (v: unknown) =>
    Array.isArray(v) &&
    v.length === 2 &&
    v.every((c) => Array.isArray(c) && c.length === 2 && c.every(Number.isFinite)) &&
    v[0].every((lo: number, i: number) => lo < v[1][i]);
  return (
    Array.isArray(m.environments) &&
    m.environments.every(
      (e, i) =>
        isObject(e) &&
        environmentName.test(e.name) &&
        (i === 0 || m.environments![i - 1].name < e.name) &&
        Number.isFinite(e.tableTopM) &&
        e.tableTopM > 0 &&
        area(e.tableAreaM)
    ) &&
    m.environments.some((e) => e.name === defaultEnvironment)
  );
}
const pixels = (v: unknown) => Number.isSafeInteger(v) && (v as number) > 0;
const pixelPair = (v: unknown) => Array.isArray(v) && v.length === 2 && v.every(pixels);
function validWristCameras(c: unknown) {
  const camera = (v: unknown) =>
    isObject(v) &&
    typeof v.body === 'string' &&
    v.body.length > 0 &&
    Array.isArray(v.bodyFromCamera) &&
    v.bodyFromCamera.length === 16 &&
    v.bodyFromCamera.every(Number.isFinite) &&
    canonical(v.bodyFromCamera.slice(12)) === canonical([0, 0, 0, 1]) &&
    Array.isArray(v.focalLengthPx) &&
    v.focalLengthPx.length === 2 &&
    v.focalLengthPx.every((f) => Number.isFinite(f) && f > 0);
  return (
    isObject(c) &&
    pixelPair(c.imageSize) &&
    camera(c.left) &&
    camera(c.right) &&
    Array.isArray(c.hiddenParts) &&
    c.hiddenParts.every((part) => typeof part === 'string' && part.length > 0)
  );
}
// The head band and the wrist row below it lie within the canvas, and each view within its cell.
function validTCanvas(c: unknown) {
  if (!isObject(c) || !pixels(c.width) || !pixels(c.height) || !isObject(c.head) || !isObject(c.wrist)) return false;
  const { width, height, head, wrist } = c as unknown as TCanvas;
  const rows = (v: unknown) => Number.isSafeInteger(v) && (v as number) >= 0;
  return (
    pixelPair(head.imageSize) &&
    Number.isFinite(head.focalLengthPx) &&
    head.focalLengthPx > 0 &&
    [head.height, head.fittedHeight, wrist.width, wrist.fittedHeight].every(pixels) &&
    [head.padY, wrist.padY].every(rows) &&
    head.padY + head.fittedHeight <= head.height &&
    head.height + wrist.padY + wrist.fittedHeight <= height &&
    2 * wrist.width <= width
  );
}
function validInstallation(m: Workcell, installation: Installation) {
  const s = m.station;
  return (
    m.id === installation.id &&
    m.archiveSha256 === installation.archiveSha256 &&
    validStation(s) &&
    typeof s.id === 'string' &&
    stationName.test(s.id)
  );
}
export function readWorkcell(value: unknown, installation: Installation): Workcell {
  const m = value as Workcell;
  const digest = (s: unknown) => typeof s === 'string' && /^[a-f0-9]{64}$/.test(s);
  const triple = (v: unknown) => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite);
  if (
    !isObject(value) ||
    m.schemaVersion !== 1 ||
    !validInstallation(m, installation) ||
    m.engine !== '4.2.0' ||
    m.physicsHz !== 600 ||
    ![m.modelSha256, m.packageSha256, m.urdfSha256, m.meshSetSha256].every(digest) ||
    m.modelFile !== `${m.packageSha256}/workcell.mjb` ||
    m.visualsFile !== `${m.packageSha256}/visuals.bin` ||
    !digest(m.visualsSha256) ||
    m.partsFile !== `${m.packageSha256}/parts.bin` ||
    !digest(m.partsSha256) ||
    !Array.isArray(m.libraries) ||
    m.libraries[0]?.id !== installation.library ||
    new Set(m.libraries.map((l) => l?.id)).size !== m.libraries.length ||
    m.libraries.some((l) => {
      if (!isObject(l) || typeof l.id !== 'string' || !digest(l.packageSha256)) return true;
      if (l.objectParts !== undefined) {
        if (l.partsFile !== undefined || l.partsSha256 !== undefined || !isObject(l.objectParts)) return true;
        return Object.entries(l.objectParts).some(
          ([name, hash]) => !/^[a-z][a-z0-9_]{0,31}$/.test(name) || !digest(hash)
        );
      }
      return l.partsFile !== `${l.packageSha256}/parts.bin` || !digest(l.partsSha256);
    }) ||
    (() => {
      const seen = new Set<string>();
      for (const l of m.libraries) {
        if (!l.objectParts) continue;
        for (const name of Object.keys(l.objectParts)) {
          if (seen.has(name)) return true;
          seen.add(name);
        }
      }
      return false;
    })() ||
    !Array.isArray(m.joints) ||
    m.joints.length !== 54 ||
    m.joints.some(
      (j) =>
        !isObject(j) ||
        typeof j.name !== 'string' ||
        !j.name ||
        (j.kind !== 'arm' && j.kind !== 'hand') ||
        ![j.lower, j.upper, j.home, j.speed, j.effort].every(Number.isFinite) ||
        j.speed <= 0 ||
        j.effort <= 0 ||
        j.home < j.lower ||
        j.home > j.upper
    ) ||
    new Set(m.joints.map((j) => j.name)).size !== 54 ||
    m.joints.filter((j) => j.kind === 'hand').length !== 40 ||
    m.handTracker?.algorithm !== 'stream_tracker_v3' ||
    m.handTracker.execution?.id !== 'wuji-v2-mit@1' ||
    m.handTracker.execution.commandHz !== 250 ||
    ![
      m.handTracker.segmentS,
      m.handTracker.responseTimeS,
      m.handTracker.dampingRatio,
      m.handTracker.velocityRadS,
      m.handTracker.accelerationRadS2,
      m.handTracker.jerkRadS3,
    ].every((v) => Number.isFinite(v) && v > 0) ||
    !validArmTracker(m) ||
    m.camera?.name !== 'head_rgb' ||
    m.camera.width !== 448 ||
    m.camera.height !== 256 ||
    !Number.isFinite(m.camera.verticalFovDeg) ||
    m.camera.verticalFovDeg <= 0 ||
    m.camera.verticalFovDeg >= 180 ||
    !triple(m.camera.positionM) ||
    !Array.isArray(m.camera.cameraAxesWorld) ||
    m.camera.cameraAxesWorld.length !== 3 ||
    !m.camera.cameraAxesWorld.every(triple) ||
    m.solver?.integrator !== 'implicitfast' ||
    m.solver.solver !== 'Newton' ||
    m.solver.cone !== 'elliptic' ||
    !(Number.isFinite(m.solver.impratio) && m.solver.impratio > 0) ||
    !(m.solver.iterations > 0) ||
    !(m.solver.tolerance > 0) ||
    !validObjects(m) ||
    !validEnvironments(m) ||
    !(['left', 'right'] as const).every((side) =>
      (['palm', 'fingers', 'tips'] as const).every((group) => {
        const names: unknown = m.hands?.[side]?.[group];
        return Array.isArray(names) && names.length > 0 && names.every((name) => typeof name === 'string');
      })
    ) ||
    (m.sourceRevision !== undefined && (typeof m.sourceRevision !== 'string' || !m.sourceRevision)) ||
    (m.wristCameras !== undefined && !validWristCameras(m.wristCameras)) ||
    (m.tcanvas !== undefined && !validTCanvas(m.tcanvas))
  ) {
    throw new InputError('/workcell', 'Unsupported or incomplete workcell manifest');
  }
  return m;
}
// A library of objects, built apart from any robot: each object packed as `<packageSha256>/objects/<name>.bin`
// (mapped in `objectParts`), or a legacy monolithic `<packageSha256>/parts.bin`, with each object's entry.
export interface Library {
  schemaVersion: 1;
  id: string;
  engine: string;
  packageSha256: string;
  objectParts?: Record<string, string>;
  partsFile?: string;
  partsSha256?: string;
  objects: Workcell['objects'];
}
// The relative path and SHA-256 of one object's packed parts within a per-object library, or undefined if it lives
// in a legacy monolithic library bundle.
export function objectPartRef(
  spec: Pick<Workcell, 'libraries'>,
  name: string
): { path: string; sha256: string } | undefined {
  for (const library of spec.libraries) {
    if (library.objectParts && Object.hasOwn(library.objectParts, name)) {
      return { path: `${library.packageSha256}/objects/${name}.bin`, sha256: library.objectParts[name] };
    }
  }
  return undefined;
}
// A robot package's manifest with the objects of its libraries, the installation's first: the workcell a host runs
// and a recording carries. They are built apart, by the same MuJoCo, and no two of them hold an object of one name.
export function withLibraries(manifest: unknown, libraries: unknown[]): unknown {
  if (!isObject(manifest) || 'objects' in manifest)
    throw new InputError('/workcell', 'The package holds objects of its own. Prepare the workcell again');
  const objects: unknown[] = [],
    owner = new Map<unknown, unknown>();
  const named = libraries.map((library) => {
    if (!isObject(library) || library.schemaVersion !== 1 || library.engine !== manifest.engine || !Array.isArray(library.objects))
      throw new InputError('/library', 'Prepare the object library with bun run prepare:assets');
    const names: string[] = [];
    for (const object of library.objects) {
      const name = isObject(object) ? object.name : undefined;
      if (owner.has(name))
        throw new InputError('/library', `The libraries ${owner.get(name)} and ${library.id} both hold the object ${name}`);
      owner.set(name, library.id);
      if (typeof name === 'string') names.push(name);
      objects.push(object);
    }
    const { id, packageSha256, objectParts, partsFile, partsSha256 } = library;
    if (objectParts !== undefined) {
      if (!isObject(objectParts) || Object.keys(objectParts).length !== names.length || names.some((n) => !Object.hasOwn(objectParts, n)))
        throw new InputError('/library', `Prepare the object library ${String(id)} with bun run prepare:assets`);
      return { id, packageSha256, objectParts };
    }
    return { id, packageSha256, partsFile, partsSha256 };
  });
  return { ...manifest, libraries: named, objects };
}
// What tells one set of parts from another: the digests of the package and of each library, in order.
export const partsKey = (spec: Pick<Workcell, 'packageSha256' | 'libraries'>) =>
  [spec.packageSha256, ...spec.libraries.map((l) => l.packageSha256)].join('-');
// The workcell of a station: its package's manifest in the registry of prepared stations, with the build of the
// installation's library that `libraries` lists by its name, and after it the build of each library in `added`.
export function readStationManifest(
  registry: unknown,
  name: unknown,
  installation: Installation,
  libraries: unknown,
  added: string[] = []
) {
  const id = readStation(name, installation);
  const entry = isObject(registry) ? registry[id] : undefined;
  // A manifest prepared before a station key was added lacks it.
  if (isObject(entry) && canonical(entry.station) !== canonical({ id, ...installation.stations[id] }))
    throw new InputError('/station', 'Installation configuration changed. Run bun run prepare:workcell');
  const names = [installation.library, ...added];
  for (const library of names)
    if (!isObject(libraries) || !Object.hasOwn(libraries, library))
      throw new InputError('/library', `Prepare the object library ${library} with bun run prepare:assets`);
  return readWorkcell(withLibraries(entry, names.map((library) => (libraries as Record<string, unknown>)[library])), installation);
}
// Where the prepared packages keep the manifests of the package and of the libraries a recording ran on.
export function recordedManifestPaths(input: unknown, installation: Installation) {
  if (!isObject(input)) throw new InputError('/recording', 'Expected an episode recording');
  const m = readWorkcell(input.workcell, installation);
  return {
    manifest: 'manifests/' + m.packageSha256 + '/' + m.station.id + '.json',
    libraries: m.libraries.map((l) => 'libraries/' + l.packageSha256 + '.json'),
  };
}
export function checkCommands(commands: Command[], horizon: number, workcell: Workcell) {
  let previous = -1;
  const joints = new Map(workcell.joints.map((j) => [j.name, j]));
  for (const [i, command] of commands.entries()) {
    if (!Number.isSafeInteger(command.tick) || command.tick <= previous || command.tick >= horizon)
      throw new InputError(`/commands/${i}/tick`, 'Expected increasing ticks before episode end');
    previous = command.tick;
    for (const [name, value] of Object.entries(command.targets)) {
      const joint = joints.get(name);
      if (!joint || !Number.isFinite(value) || value < joint.lower || value > joint.upper)
        throw new InputError(
          `/commands/${i}/targets/${name}`,
          'Unknown joint or target outside its travel in radians'
        );
    }
  }
}
