import type { DoubleBuffer, MainModule, MjData, MjModel } from '@mujoco/mujoco';
import {
  canonical,
  instanceEntry,
  objectColor,
  objectName,
  objectPartRef,
  partsKey,
  sha256,
  type Affordance,
  type ObjectSeam,
  type Vec3,
  type Workcell,
} from '../sim/contract';
import type { FingertipState, LimbPose, Measurement } from '../sim/measurement';
import { groundDocument, type SceneGround } from '../sim/scene';
import { defaultBackend, sceneRefs, startPose, type Backend, type Dynamics, type SceneObjectRef, type Start } from './backend';
import type { GloveGrip } from './glove-grip';

// Objects a task does not declare wait here, 1 m apart in model order, weightless and out of reach.
const parkedM: Vec3 = [0, 0, 1000];
// A free object moves through its joint's position and velocity. A fixed marker or fixed object is the mocap
// body `mocap`, which reset places and nothing moves; a marker touches nothing. `geoms` are the base body's.
// Each moving part is a child body on one hinge or slide joint, in the order of the catalog joints. `affordances`
// holds the base's geoms that declare each affordance.
type ScenePart = { name: string; body: number; geoms: number[]; position: number; velocity: number };
// A seam of the scene. Its line starts at `start` in the frame of its first body and runs along `span`. Each cell is
// held by one of the model's constraints and is severed from 0 to 1.
type SceneSeam = {
  bodies: [number, number];
  start: Vec3;
  span: Vec3;
  held: number[];
  rupture: number[];
} & Pick<ObjectSeam, 'reachM' | 'minLoadN' | 'toughnessJPerM'>;
type SceneBody = {
  // The object's name in the scene, and the catalog object it is an instance of.
  name: string;
  asset: string;
  // The color the instance draws its untextured primitive shapes in, where the scene gives it one.
  color?: string;
  body: number;
  geoms: number[];
  parts: ScenePart[];
  affordances: Partial<Record<Affordance, number[]>>;
  // The object's named points, each on the body that carries it, in that body's frame.
  sites: { name: string; body: number; pos: Vec3; axis?: Vec3 }[];
  seam?: SceneSeam;
  blade?: { body: number; pos: Vec3; radiusM: number };
} & (
  // A free body, with the fastest it may turn [rad/s] where the object limits it.
  { position: number; velocity: number; turnLimit?: number } | { mocap: number; marker: boolean }
);
type Entry = Workcell['objects'][number];
type SceneRef = ReturnType<typeof sceneRefs>[number];
// How often an object's angular speed limit is applied [1/s].
const turnLimitHz = 120;
// The primitive shapes of an object's base in its frame.
export interface Cylinder {
  center: Vec3;
  axis: Vec3;
  radius: number;
  halfLength: number;
}
export interface Box {
  center: Vec3;
  half: Vec3;
}
export interface Shapes {
  cylinders: Cylinder[];
  boxes: Box[];
  spheres: { center: Vec3; radius: number }[];
}
// Loads per-object `.bin` files on demand for a world: synchronously on a host disk, or asynchronously in a browser.
export interface PartsSource {
  readSync?: (path: string, expectedSha256: string) => Uint8Array<ArrayBuffer>;
  read?: (path: string) => Promise<Uint8Array<ArrayBuffer>>;
}
const meshPath = 'meshes\\/[A-Za-z0-9_][A-Za-z0-9_.-]*';
const partPaths = {
  robot: new RegExp(`^(robot\\.xml|${meshPath})$`),
  library: new RegExp(`^(objects\\/[a-z][a-z0-9_]{0,31}\\.xml|${meshPath})$`),
};
// The files of a robot package's parts or of an object library's, written by scripts/prepare_workcell.py: a
// little-endian header length, a JSON header naming each file and its length, padding to four bytes, then the
// contents in order. A package's parts are its robot and the robot's meshes, a library's its objects and theirs.
export function readParts(bytes: Uint8Array<ArrayBuffer>, of: keyof typeof partPaths) {
  const partPath = partPaths[of];
  const fail = () => new Error('Invalid workcell parts');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const length = bytes.byteLength >= 4 ? view.getUint32(0, true) : -1;
  if (length < 0 || length % 4 || 4 + length > bytes.byteLength) throw fail();
  let header: unknown;
  try {
    header = JSON.parse(new TextDecoder().decode(bytes.subarray(4, 4 + length)));
  } catch {
    throw fail();
  }
  const { format, files } = (header ?? {}) as Record<string, unknown>;
  if (format !== 'ymir-parts@1' || !Array.isArray(files)) throw fail();
  const parts = new Map<string, Uint8Array<ArrayBuffer>>();
  let offset = 4 + length;
  for (const entry of files) {
    const [path, size] = Array.isArray(entry) ? entry : [];
    if (typeof path !== 'string' || !partPath.test(path) || parts.has(path)) throw fail();
    if (!Number.isSafeInteger(size) || size < 0 || offset + size > bytes.byteLength) throw fail();
    parts.set(path, bytes.subarray(offset, (offset += size)));
  }
  if (offset !== bytes.byteLength || (of === 'robot' && !parts.has('robot.xml'))) throw fail();
  return parts;
}
// The parts the robot touches and the robot geoms on each, both in name order.
function partContacts(touched: Map<number, Set<string>>, name: (part: number) => string) {
  const on = Array.from(touched, ([part, geoms]) => [name(part), Array.from(geoms).sort()] as const).sort(([a], [b]) =>
    a < b ? -1 : a > b ? 1 : 0
  );
  return { robotParts: on.map(([part]) => part), robotOn: Object.fromEntries(on) };
}
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
// Every host rounds a square root alike, which Math.hypot leaves to it.
const norm = (v: ArrayLike<number>) => Math.sqrt(dot(v, v));
// The MJCF of a scene: the robot, what the scene's fixed part states, then each object's document, in order. A
// catalog object's document has the object's name, an instance's the name `instanceFile` gives it.
export function sceneDocument(ground: string, objects: string[]) {
  return (
    '<mujoco model="workcell"><include file="robot.xml"/>' +
    ground +
    objects.map((name) => `<include file="objects/${name}.xml"/>`).join('') +
    '</mujoco>'
  );
}
// The document of an instance beside the catalog's, under a name no catalog object can have.
export const instanceFile = (name: string) => `__inst_${name}`;
const assetSection = /<asset(?:\s[^<>]*)?(?:\/>|>[\s\S]*?<\/asset>)/g,
  bodySection = /<(worldbody|equality)(?:\s[^<>]*)?>[\s\S]*?<\/\1>/g,
  attribute = (tag: string, key: string) => new RegExp(`\\s${key}="([^"]*)"`).exec(tag)?.[1];
// The MJCF of one instance of a catalog object, from the object's own document as scripts/prepare_workcell.py writes
// it. The first instance of an object in a scene keeps the document's meshes, textures and materials, and the others
// leave them out and share them, as a model names each of them once. The bodies, joints, geoms and constraints take
// the instance's name where they have the object's: an element named after the object, or after the object and an
// underscore. The meshes and materials a geom draws keep their names. With a color, the untextured primitive geoms
// draw in it and keep their opacity, so a shape that is not drawn stays so. scripts/physics_sidecar.py writes the
// same document.
export function instanceDocument(xml: string, asset: string, name: string, includeAssets: boolean, color?: string) {
  // The materials that draw a texture, whose geoms keep their look.
  const textured = new Set<string>();
  for (const [section] of xml.matchAll(assetSection))
    for (const [tag] of section.matchAll(/<material\b[^<>]*>/g))
      if (attribute(tag, 'texture') !== undefined) textured.add(attribute(tag, 'name') ?? '');
  const rgb = color && [1, 3, 5].map((i) => String(Number((parseInt(color.slice(i, i + 2), 16) / 255).toPrecision(6))));
  const renamed = (value: string) =>
    value === asset || value.startsWith(asset + '_') ? name + value.slice(asset.length) : value;
  const element = (tag: string) => {
    let next =
      name === asset
        ? tag
        : tag.replace(/(\s)(name|body1|body2)="([^"]*)"/g, (_, space, key, value) => `${space}${key}="${renamed(value)}"`);
    if (!rgb || !/^<geom\b/.test(next)) return next;
    const type = attribute(next, 'type') ?? 'sphere',
      material = attribute(next, 'material');
    if (type === 'mesh' || attribute(next, 'mesh') !== undefined || (material !== undefined && textured.has(material)))
      return next;
    const alpha = attribute(next, 'rgba')?.trim().split(/\s+/)[3] ?? '1',
      rgba = ` rgba="${rgb.join(' ')} ${alpha}"`;
    next = next.replace(/\srgba="[^"]*"/, '');
    return next.replace(/\s*(\/?)>$/, (_, closed) => `${rgba}${closed ? ' /' : ''}>`);
  };
  return xml
    .replace(assetSection, (section) => (includeAssets ? section : ''))
    .replace(bodySection, (section) => section.replace(/<[A-Za-z][^<>]*>/g, element));
}
// What tells one scene's objects from another's: each object's name, asset and color, in order.
const sceneSignature = (objects: readonly SceneObjectRef[]) =>
  canonical(objects.map(({ name, asset = name, color }) => [name, asset, color ?? null]));
// The MuJoCo WebAssembly build. It integrates an episode unless a run selects another engine. Then it stays the
// episode's model: it holds the same scene and follows the measured state, so the executors, a teacher and the view
// read the robot and the objects where the other engine put them.
// Sixteen directions around a circle, as cosine and sine, from square roots alone: a host's own sine and cosine may
// round differently from another's, and a teacher that reads an object's outline issues the same targets on each.
const ROUND: [number, number][] = (() => {
  const half = Math.sqrt(0.5),
    wide = Math.sqrt((1 + half) / 2),
    narrow = Math.sqrt((1 - half) / 2);
  const quarter: [number, number][] = [
    [1, 0],
    [wide, narrow],
    [half, half],
    [narrow, wide],
  ];
  return [
    ...quarter,
    ...quarter.map(([c, s]): [number, number] => [-s, c]),
    ...quarter.map(([c, s]): [number, number] => [-c, -s]),
    ...quarter.map(([c, s]): [number, number] => [s, -c]),
  ];
})();

export class Physics implements Dynamics {
  readonly backend: Backend;
  // The compiled model and its state. A scene change replaces them.
  model!: MjModel;
  data!: MjData;
  addresses!: number[];
  geomNames!: string[];
  // The objects of the scene the model holds, in model order.
  objects!: SceneBody[];
  // The fixed part of the scene the model holds, and the body that holds its geoms: the environment's.
  ground!: SceneGround;
  environmentBodies!: number[];
  // The ground as the scene document states it, by which a scene is known to be the one the model holds.
  private groundText!: string;
  // The grip the hands of the model have in place of the package's, if any.
  private gloveGrip?: GloveGrip;
  private table!: number;
  // The geoms of each hand that touch objects.
  private hands!: Record<'left' | 'right', number[]>;
  // Model positions of the declared objects, and the declared position that owns each geom. The part of its
  // object each geom belongs to, -1 for an object's base.
  private declared: number[] = [];
  private owner!: Int32Array;
  private partOf!: Int32Array;
  // The declared objects with a seam.
  private sealed: (SceneBody & { seam: SceneSeam })[] = [];
  // The joint each slot's position actuator drives.
  private jointIds!: number[];
  actuatorCount!: number;
  // Forward kinematics at commanded joint positions, apart from the simulated state.
  private commanded!: MjData;
  private pointJacobian?: DoubleBuffer;
  private rotationJacobian?: DoubleBuffer;
  private constructor(
    readonly mj: MainModule,
    model: MjModel,
    readonly spec: Workcell,
    // The fixed part of the installation's own scene, which a scene that names none stands on.
    readonly base: SceneGround,
    ground: SceneGround,
    objects: SceneRef[],
    // Where the package's parts are in MuJoCo's file system.
    private readonly parts: string,
    gloveGrip?: GloveGrip,
    private readonly source?: PartsSource
  ) {
    this.backend = { id: defaultBackend, engine: 'mujoco', version: mj.mj_versionString(), device: 'cpu' };
    this.bind(model, ground, objects, gloveGrip);
  }
  // Takes over a model that holds the given ground and objects, in model order, after checking it against the
  // manifest. Each object is an instance of its asset: it has that catalog object's entry under its own name, in its
  // own color where it has one, and the model names its elements after it. The previous model and its state are
  // released.
  private bind(model: MjModel, ground: SceneGround, refs: SceneRef[], gloveGrip?: GloveGrip) {
    const { mj, spec } = this;
    const entries = refs.map((ref): Entry => instanceEntry(spec.objects.find((o) => o.name === ref.asset)!, ref));
    const obj = mj.mjtObj;
    const id = (type: number, name: string) => {
      const index = mj.mj_name2id(model, type, name);
      if (index < 0) throw new Error(`Missing model element ${name}`);
      return index;
    };
    if (
      mj.mj_versionString() !== spec.engine ||
      model.nq !==
        spec.joints.length +
          entries.reduce((n, o) => n + (o.marker || o.fixed ? 0 : 7) + (o.joints?.length ?? 0), 0) ||
      Math.abs(model.opt.timestep * spec.physicsHz - 1) > 1e-12 ||
      model.opt.impratio !== spec.solver.impratio
    )
      throw new Error('Incompatible MuJoCo model or clock');
    const addresses = spec.joints.map((j, i) => {
      const joint = id(obj.mjOBJ_JOINT.value, j.name);
      if (
        id(obj.mjOBJ_ACTUATOR.value, j.name) !== i ||
        model.actuator_trnid[i * 2] !== joint ||
        Math.abs(model.actuator_ctrlrange[i * 2] - j.lower) > 1e-8 ||
        Math.abs(model.actuator_ctrlrange[i * 2 + 1] - j.upper) > 1e-8
      )
        throw new Error(`Actuator mismatch: ${j.name}`);
      return model.jnt_qposadr[joint] as number;
    });
    const geomsOf = (body: number) =>
      Array.from({ length: model.ngeom }, (_, g) => g).filter((g) => model.geom_bodyid[g] === body);
    const objects = entries.map(({ name, massKg, linearDampingPerS, angularSpeedLimitRadS: turnLimit, marker, fixed, joints = [], affordances = {}, sites: named = [], seam: glued, blade: edge }, index): SceneBody => {
      const { asset, color } = refs[index],
        instance = { name, asset, ...(color !== undefined && { color }) };
      const body = id(obj.mjOBJ_BODY.value, name),
        free = model.body_jntadr[body];
      const geoms = geomsOf(body);
      // An affordance lies on colliding primitives of the base, and on a box that stands square in it.
      const declared = Object.fromEntries(
        Object.entries(affordances).map(([affordance, names]) => {
          const ids = names.map((geom) => id(obj.mjOBJ_GEOM.value, geom));
          for (const g of ids) {
            const type = model.geom_type[g];
            if (
              model.geom_bodyid[g] !== body ||
              (model.geom_contype[g] === 0 && model.geom_conaffinity[g] === 0) ||
              (type !== mj.mjtGeom.mjGEOM_BOX.value &&
                type !== mj.mjtGeom.mjGEOM_CYLINDER.value &&
                type !== mj.mjtGeom.mjGEOM_SPHERE.value) ||
              (type === mj.mjtGeom.mjGEOM_BOX.value && Math.abs(Math.abs(model.geom_quat[4 * g]) - 1) >= 1e-9)
            )
              throw new Error(`Expected the ${affordance} of ${name} on colliding primitives of its base`);
          }
          return [affordance, ids];
        })
      );
      const parts = joints.map(({ name: part, parent, kind, range }): ScenePart => {
        const child = id(obj.mjOBJ_BODY.value, `${name}_${part}`),
          joint = id(obj.mjOBJ_JOINT.value, `${name}_${part}`);
        const type = kind === 'hinge' ? mj.mjtJoint.mjJNT_HINGE.value : mj.mjtJoint.mjJNT_SLIDE.value;
        // A part hangs on the object's base, or on the part it names.
        const above = parent === undefined ? body : id(obj.mjOBJ_BODY.value, `${name}_${parent}`);
        if (
          model.body_parentid[child] !== above ||
          model.body_jntnum[child] !== 1 ||
          model.jnt_bodyid[joint] !== child ||
          model.jnt_type[joint] !== type ||
          !model.jnt_limited[joint] ||
          [0, 1].some((k) => Math.abs(model.jnt_range[2 * joint + k] - range[k]) > 1e-12)
        )
          throw new Error(`Expected the ${kind} joint ${part} of ${name} in its catalog range`);
        return {
          name: part,
          body: child,
          geoms: geomsOf(child),
          position: model.jnt_qposadr[joint],
          velocity: model.jnt_dofadr[joint],
        };
      });
      // The object's bodies are its base and its parts, which carry the declared mass.
      const subtree = Array.from({ length: model.nbody }, (_, b) => b).filter((b) => model.body_rootid[b] === body);
      if (subtree.length !== parts.length + 1 || Math.abs(model.body_subtreemass[body] - massKg) > 1e-9)
        throw new Error(`Expected the declared mass and moving parts: ${name}`);
      const sites = named.map(({ name: site, part, posM, axis }) => ({
        name: site,
        body: part === undefined ? body : parts.find((p) => p.name === part)!.body,
        pos: posM,
        ...(axis && { axis }),
      }));
      const at = (site: string) => sites.find((s) => s.name === site)!;
      const seam = glued && this.bindSeam(model, name, glued, at(glued.line[0]), at(glued.line[1]), parts, body);
      const blade = edge && { body: at(edge.site).body, pos: at(edge.site).pos, radiusM: edge.radiusM };
      const cutting = { ...(seam && { seam }), ...(blade && { blade }) };
      if (marker || fixed) {
        const mocap = model.body_mocapid[body];
        if (mocap < 0 || model.body_jntnum[body] !== 0 || (marker && geoms.some((g) => model.geom_contype[g] !== 0)))
          throw new Error(`Expected a mocap body${marker ? ' that touches nothing' : ''}: ${name}`);
        return { ...instance, body, geoms, parts, affordances: declared, sites, ...cutting, mocap, marker: !!marker };
      }
      if (model.body_jntnum[body] !== 1 || model.jnt_type[free] !== mj.mjtJoint.mjJNT_FREE.value)
        throw new Error(`Expected a free body: ${name}`);
      // MJCF gives a free joint one damping for its six freedoms, which the package spends on the object's turning.
      // The drag on its travel is set here: the force that slows a body of this mass at the declared rate.
      if (linearDampingPerS)
        for (let k = 0; k < 3; k++) model.dof_damping[model.jnt_dofadr[free] + k] = linearDampingPerS * massKg;
      return {
        ...instance,
        body,
        geoms,
        parts,
        affordances: declared,
        sites,
        ...cutting,
        position: model.jnt_qposadr[free],
        velocity: model.jnt_dofadr[free],
        ...(turnLimit && { turnLimit }),
      };
    });
    const table = id(obj.mjOBJ_GEOM.value, 'table_top');
    const platform = id(obj.mjOBJ_BODY.value, 'platform_world');
    // The table lies in the world frame, in the environment body at the origin.
    const tableSurface = model.geom_pos[table * 3 + 2] + model.geom_size[table * 3 + 2];
    if (
      Math.abs(model.body_pos[platform * 3 + 2] - spec.station.mountHeightM) > 1e-8 ||
      Math.abs(tableSurface - ground.surfaces[0].topM) > 1e-8
    )
      throw new Error('Compiled installation or tabletop differs from the workcell manifest');
    const previous = this.model && [this.commanded, this.data, this.model];
    this.pointJacobian?.delete();
    this.rotationJacobian?.delete();
    this.pointJacobian = this.rotationJacobian = undefined;
    this.model = model;
    this.addresses = addresses;
    this.jointIds = spec.joints.map((_, i) => model.actuator_trnid[i * 2] as number);
    this.actuatorCount = model.nu;
    this.objects = objects;
    this.ground = ground;
    this.groundText = groundDocument(ground);
    this.environmentBodies = [mj.mj_name2id(model, obj.mjOBJ_BODY.value, 'environment')].filter((b) => b >= 0);
    this.table = table;
    const hand = (side: 'left' | 'right') =>
      [...spec.hands[side].palm, ...spec.hands[side].fingers].map((name) => id(obj.mjOBJ_GEOM.value, name));
    this.hands = { left: hand('left'), right: hand('right') };
    this.owner = new Int32Array(model.ngeom).fill(-1);
    this.partOf = new Int32Array(model.ngeom).fill(-1);
    for (const { parts } of objects) parts.forEach((part, k) => part.geoms.forEach((g) => (this.partOf[g] = k)));
    this.declared = [];
    this.sealed = [];
    this.geomNames = Array.from({ length: model.ngeom }, (_, i) => mj.mj_id2name(model, obj.mjOBJ_GEOM.value, i));
    this.gloveGrip = gloveGrip;
    if (gloveGrip) this.applyGrip(gloveGrip);
    this.data = new mj.MjData(model);
    this.commanded = new mj.MjData(model);
    for (const handle of previous ?? []) handle.delete();
  }
  // Gives the hand geoms that touch objects this grip. The geoms the fingers of one hand meet each other with carry
  // normal forces alone and keep them, and a hand's geom is told from an object's of a like name by its contact type.
  private applyGrip({ friction, condim, noslipIterations }: GloveGrip) {
    const { model } = this,
      hands = new Set([...this.hands.left, ...this.hands.right]);
    for (let g = 0; g < model.ngeom; g++) {
      if (!hands.has(g) && !(/^[lr]_/.test(this.geomNames[g]) && this.robotGeom(g))) continue;
      if (model.geom_condim[g] <= 1) continue;
      (model.geom_friction as Float64Array).set(friction, 3 * g);
      model.geom_condim[g] = condim;
    }
    model.opt.noslip_iterations = noslipIterations;
  }
  // A catalog object's seam in a compiled model, after checking that the model holds each cell between its two bodies.
  private bindSeam(
    model: MjModel,
    name: string,
    { parts: [first, second], cells, reachM, minLoadN, toughnessJPerM }: ObjectSeam,
    start: { pos: Vec3 },
    end: { pos: Vec3 },
    parts: ScenePart[],
    base: number
  ): SceneSeam {
    const { mj } = this,
      bodyOf = (part: string) => (part === 'base' ? base : parts.find((p) => p.name === part)!.body),
      bodies: [number, number] = [bodyOf(first), bodyOf(second)];
    const held = Array.from({ length: cells }, (_, cell) => {
      const eq = mj.mj_name2id(model, mj.mjtObj.mjOBJ_EQUALITY.value, `${name}_seam_${cell}`);
      if (
        eq < 0 ||
        model.eq_type[eq] !== mj.mjtEq.mjEQ_CONNECT.value ||
        model.eq_obj1id[eq] !== bodies[0] ||
        model.eq_obj2id[eq] !== bodies[1]
      )
        throw new Error(`Expected cell ${cell} of the seam of ${name} between ${first} and ${second}`);
      return eq;
    });
    const span = start.pos.map((v, k) => end.pos[k] - v) as Vec3;
    return { bodies, start: start.pos, span, held, rupture: held.map(() => 0), reachM, minLoadN, toughnessJPerM };
  }
  private static writeParts(mj: MainModule, root: string, files: Map<string, Uint8Array<ArrayBuffer>>, checkExisting = false) {
    for (const [path, content] of files) {
      const full = `${root}/${path}`;
      if (checkExisting && mj.FS.analyzePath(full, false).exists) {
        throw new Error(`The robot and the object libraries hold ${path} more than once`);
      }
      mj.FS.mkdirTree(full.replace(/\/[^/]*$/, ''), 0o755);
      mj.FS.writeFile(full, content);
    }
  }
  // A world that composes each scene from the parts of a robot's package and of its object libraries, in the
  // workcell's order. It starts with the robot on `base`, the fixed part of the installation's own scene.
  // With a `PartsSource`, per-object libraries load each object's `.bin` on demand instead of all at once.
  static async compose(
    mj: MainModule,
    spec: Workcell,
    robot: Uint8Array<ArrayBuffer>,
    libraries: Uint8Array<ArrayBuffer>[] | PartsSource,
    base: SceneGround
  ) {
    if ((await sha256(robot)) !== spec.partsSha256) throw new Error('Workcell parts checksum mismatch');
    const source = Array.isArray(libraries) ? undefined : libraries;
    const monolithic: Uint8Array<ArrayBuffer>[] = [];
    if (Array.isArray(libraries)) {
      if (libraries.length !== spec.libraries.length) throw new Error('Expected the parts of each object library');
      for (const [i, library] of libraries.entries()) {
        if (!spec.libraries[i].partsSha256 || (await sha256(library)) !== spec.libraries[i].partsSha256)
          throw new Error('Object library checksum mismatch');
        monolithic.push(library);
      }
    } else {
      for (const lib of spec.libraries) {
        if (!lib.partsFile || !lib.partsSha256) continue;
        const bytes = source!.read
          ? await source!.read(lib.partsFile)
          : source!.readSync?.(lib.partsFile, lib.partsSha256);
        if (!bytes) throw new Error(`No loader for legacy library ${lib.id}`);
        if ((await sha256(bytes)) !== lib.partsSha256) throw new Error('Object library checksum mismatch');
        monolithic.push(bytes);
      }
    }
    // Every host writes the parts to the same paths, so the compiled models match.
    const root = `/ymir/${partsKey(spec)}`;
    if (!mj.FS.analyzePath(`${root}/robot.xml`, false).exists) {
      const parts = readParts(robot, 'robot');
      for (const library of monolithic)
        for (const [path, content] of readParts(library, 'library')) {
          // They are built apart and share one folder of meshes.
          if (parts.has(path)) throw new Error(`The robot and the object libraries hold ${path} more than once`);
          parts.set(path, content);
        }
      Physics.writeParts(mj, root, parts);
    }
    const model = Physics.compile(mj, root, groundDocument(base), []);
    try {
      return new Physics(mj, model, spec, base, base, [], root, undefined, source);
    } catch (error) {
      model.delete();
      throw error;
    }
  }
  // Ensures the MJCF and meshes of each object's asset are unpacked into MuJoCo's file system, once per catalog
  // object however many instances a scene places, fetching per-object `.bin` files in parallel when running
  // asynchronously (such as in the browser worker).
  async ensureObjects(objects: readonly (string | SceneObjectRef)[]) {
    const missing = [...new Set(sceneRefs(objects).map((ref) => ref.asset))].filter((name) => {
      if (!this.spec.objects.some((o) => o.name === name)) return false;
      return !this.mj.FS.analyzePath(`${this.parts}/objects/${name}.xml`, false).exists;
    });
    if (!missing.length) return;
    const loaded = await Promise.all(
      missing.map(async (name) => {
        const ref = objectPartRef(this.spec, name);
        if (!ref) throw new Error(`Missing object parts for ${name}`);
        const bytes = this.source?.read
          ? await this.source.read(ref.path)
          : this.source?.readSync?.(ref.path, ref.sha256);
        if (!bytes) throw new Error(`No object loader configured for ${name}`);
        if ((await sha256(bytes)) !== ref.sha256) throw new Error('Object library checksum mismatch');
        return { name, files: readParts(bytes, 'library') };
      })
    );
    for (const { name, files } of loaded) {
      if (this.mj.FS.analyzePath(`${this.parts}/objects/${name}.xml`, false).exists) continue;
      if (!files.has(`objects/${name}.xml`)) throw new Error(`Object parts for ${name} are incomplete`);
      Physics.writeParts(this.mj, this.parts, files, true);
    }
  }
  // Synchronously unpacks any missing objects via `source.readSync` (used on local disk by CLI and tests).
  private ensureObjectsSync(names: string[]) {
    for (const name of names) {
      const docPath = `objects/${name}.xml`;
      if (this.mj.FS.analyzePath(`${this.parts}/${docPath}`, false).exists) continue;
      const ref = objectPartRef(this.spec, name);
      if (!ref) throw new Error(`Missing object parts for ${name}`);
      if (!this.source?.readSync)
        throw new Error(`Object ${name} is not loaded; call ensureObjects() before scene()`);
      const bytes = this.source.readSync(ref.path, ref.sha256);
      const files = readParts(bytes, 'library');
      if (!files.has(docPath)) throw new Error(`Object parts for ${name} are incomplete`);
      Physics.writeParts(this.mj, this.parts, files, true);
    }
  }
  // Compiles the scene of the ground and the objects, in order. A catalog object under its own name and in its own
  // color is included as its library wrote it. Any other instance gets a document of its own beside it, and only the
  // first instance of a catalog object brings the object's meshes, textures and materials.
  private static compile(mj: MainModule, root: string, ground: string, objects: SceneRef[]) {
    const path = root + '/scene.xml';
    const files = objects.map(({ name, asset, color }, i) => {
      const includeAssets = objects.findIndex((o) => o.asset === asset) === i;
      if (name === asset && includeAssets && color === undefined) return asset;
      const source = new TextDecoder().decode(mj.FS.readFile(`${root}/objects/${asset}.xml`));
      mj.FS.writeFile(`${root}/objects/${instanceFile(name)}.xml`, instanceDocument(source, asset, name, includeAssets, color));
      return instanceFile(name);
    });
    mj.FS.writeFile(path, sceneDocument(ground, files));
    const vfs = new mj.MjVFS();
    try {
      return mj.MjModel.from_xml_path(path, vfs);
    } finally {
      vfs.delete();
    }
  }
  // Compiles a lightweight robot-free MJCF containing only the named catalog objects for 3D thumbnail previews.
  // The caller must delete both `data` and `model` after reading geometry.
  compilePreview(names: string[]): { model: MjModel; data: MjData } {
    this.ensureObjectsSync(names);
    const path = this.parts + '/preview.xml';
    const xml =
      '<mujoco model="preview"><compiler angle="radian" meshdir="meshes" texturedir="meshes"/>' +
      names.map((name) => `<include file="objects/${name}.xml"/>`).join('') +
      '</mujoco>';
    this.mj.FS.writeFile(path, xml);
    const vfs = new this.mj.MjVFS();
    let model: MjModel | undefined;
    try {
      model = this.mj.MjModel.from_xml_path(path, vfs);
      const data = new this.mj.MjData(model);
      this.mj.mj_kinematics(model, data);
      return { model, data };
    } catch (error) {
      model?.delete();
      throw error;
    } finally {
      vfs.delete();
    }
  }
  // Holds the ground and the given objects, in this order, for the next reset, with the hands' grip where it is not
  // the package's. An object is a catalog object by its name, or an instance of one: its own name in the scene, the
  // catalog object as its `asset`, and a `color` where it draws in its own. A scene names each object once and may
  // hold any number of instances of one catalog object. A change of scene or grip compiles it, which replaces the
  // model and its state, so readers from an earlier `trackBody` or `limb` must not run after it. Independent states
  // share a compiled model, so a grip is never changed on one that stands.
  scene(ground = this.base, objects: readonly (string | SceneObjectRef)[] = [], gloveGrip?: GloveGrip) {
    const refs = sceneRefs(objects);
    if (
      refs.some(
        ({ name, asset, color }, i) =>
          !objectName.test(name) ||
          !this.spec.objects.some((o) => o.name === asset) ||
          refs.findIndex((ref) => ref.name === name) !== i ||
          (color !== undefined && !objectColor.test(color))
      )
    )
      throw new Error('Unknown or repeated workcell object');
    const bodies = groundDocument(ground);
    if (
      bodies === this.groundText &&
      sceneSignature(refs) === sceneSignature(this.objects) &&
      canonical(gloveGrip) === canonical(this.gloveGrip)
    ) {
      this.ground = ground;
      return;
    }
    this.ensureObjectsSync([...new Set(refs.map((ref) => ref.asset))]);
    const model = Physics.compile(this.mj, this.parts, bodies, refs);
    try {
      this.bind(model, ground, refs, gloveGrip);
    } catch (error) {
      model.delete();
      throw error;
    }
  }
  independentState(spec = this.spec) {
    if (partsKey(spec) !== partsKey(this.spec))
      throw new Error('Independent states must use the same compiled workcell');
    // An Embind clone retains the compiled model. Each Physics owns its own MjData.
    const model = this.model.clone();
    try {
      return new Physics(
        this.mj,
        model,
        spec,
        this.base,
        this.ground,
        sceneRefs(this.objects.map(({ name, asset, color }) => ({ name, asset, color }))),
        this.parts,
        this.gloveGrip,
        this.source
      );
    } catch (error) {
      model.delete();
      throw error;
    }
  }
  // Places the declared objects at their resolved start poses and parks the others. The joints start at
  // home or at a measured state. `controls` holds one initial command per actuator. Without it, each
  // joint's position actuator holds the start position and any other actuator is idle.
  reset(
    placements: Start[],
    controls?: Float64Array,
    measured?: { joints: number[]; velocities: number[] }
  ) {
    if (
      measured &&
      [measured.joints, measured.velocities].some(
        (v) => v.length !== this.addresses.length || !v.every(Number.isFinite)
      )
    )
      throw new Error('Invalid measured joint reset');
    if (controls && controls.length !== this.actuatorCount)
      throw new Error('Expected one command per actuator');
    const declared = placements.map(({ name }) => this.objects.findIndex((o) => o.name === name));
    if (declared.some((i, slot) => i < 0 || declared.indexOf(i) !== slot))
      throw new Error('Unknown or repeated workcell object');
    this.mj.mj_resetData(this.model, this.data);
    const q = this.data.qpos as Float64Array;
    const ctrl = this.data.ctrl as Float64Array;
    const initial = measured?.joints ?? this.spec.joints.map((j) => j.home);
    initial.forEach((value, i) => {
      q[this.addresses[i]] = ctrl[i] = value;
      if (measured)
        this.data.qvel[this.model.jnt_dofadr[this.model.actuator_trnid[2 * i]]] = measured.velocities[i];
    });
    if (controls) ctrl.set(controls);
    this.declared = declared;
    this.owner.fill(-1);
    // mj_resetData closed every seam again.
    this.sealed = declared.map((i) => this.objects[i]).filter((o): o is (typeof this.sealed)[number] => o.seam !== undefined);
    for (const { seam } of this.sealed) seam.rupture.fill(0);
    this.objects.forEach((object, i) => {
      const slot = declared.indexOf(i);
      const pose = slot >= 0 ? startPose(placements[slot]) : [parkedM[0], parkedM[1] + i, parkedM[2], 1, 0, 0, 0];
      // A moving part starts where the task puts its joint, or at zero.
      for (const part of object.parts) q[part.position] = (slot >= 0 && placements[slot].joints?.[part.name]) || 0;
      if (slot >= 0 && !('mocap' in object && object.marker))
        for (const geom of [object.geoms, ...object.parts.map((p) => p.geoms)].flat()) this.owner[geom] = slot;
      if ('mocap' in object) {
        (this.data.mocap_pos as Float64Array).set(pose.slice(0, 3), 3 * object.mocap);
        (this.data.mocap_quat as Float64Array).set(pose.slice(3), 4 * object.mocap);
        return;
      }
      const { body, position } = object;
      q.set(pose, position);
      if (slot >= 0) return;
      // mj_resetData cleared the applied forces. A parked object gets its weight back as support.
      (this.data.xfrc_applied as Float64Array)[6 * body + 2] =
        -this.model.body_subtreemass[body] * (this.model.opt.gravity as Float64Array)[2];
    });
    this.mj.mj_forward(this.model, this.data);
  }
  step(tick: number) {
    this.mj.mj_step(this.model, this.data);
    if (this.sealed.length) this.sever();
    // An object that limits how fast it turns is slowed to the limit, as PhysX caps a rigid body's angular
    // velocity: before it solves a step's contacts, which may turn the body faster within the step. So a ball left
    // to roll keeps to the limit, and one a hand turns follows the hand. PhysX applies the cap once per step, and
    // the scenes the limits here were read from step 120 times a second: the cap falls on those ticks.
    const qvel = this.data.qvel as Float64Array;
    for (const k of tick % (this.spec.physicsHz / turnLimitHz) ? [] : this.declared) {
      const object = this.objects[k];
      if (!('turnLimit' in object) || object.turnLimit === undefined) continue;
      const w = object.velocity + 3,
        speed = Math.hypot(qvel[w], qvel[w + 1], qvel[w + 2]);
      if (speed > object.turnLimit) for (let i = 0; i < 3; i++) qvel[w + i] *= object.turnLimit / speed;
    }
    // mj_step integrates qpos after evaluating its contacts. Sample the new state.
    this.mj.mj_forward(this.model, this.data);
    if (Math.abs(this.data.time - tick / this.spec.physicsHz) > 1e-8)
      throw new Error(`MuJoCo lost the episode clock at tick ${tick}`);
  }
  // Spends on each seam what the blades did to it in the step just taken, whose contacts, forces and velocities the
  // state still holds, and lets go of the cells that gave way. scripts/physics_sidecar.py does the same for the other
  // engines, in the same order.
  private sever() {
    const { model, data, declared, objects } = this,
      cuts = this.sealed.map((): { cell: number; loadN: number; slipMS: number }[] => []);
    const contacts = data.contact;
    try {
      for (let i = 0; i < contacts.size(); i++) {
        const c = contacts.get(i)!;
        try {
          if (c.efc_address < 0) continue;
          for (const [glued, cutting] of [
            [c.geom1, c.geom2],
            [c.geom2, c.geom1],
          ]) {
            const body = model.geom_bodyid[glued],
              s = this.sealed.findIndex(({ seam }) => seam.bodies.includes(body)),
              blade = this.owner[cutting] < 0 ? undefined : objects[declared[this.owner[cutting]]].blade;
            if (s < 0 || !blade || this.owner[cutting] === this.owner[glued]) continue;
            const p = Array.from(c.pos as Float64Array) as Vec3,
              { seam } = this.sealed[s],
              tip = this.worldPoint(blade.body, blade.pos);
            if (norm(p.map((v, k) => v - tip[k])) > blade.radiusM) continue;
            // The contact's nearest point of the seam's line, as a share of its length.
            const start = this.worldPoint(seam.bodies[0], seam.start),
              span = this.worldVector(seam.bodies[0], seam.span),
              from = p.map((v, k) => v - start[k]),
              share = Math.min(1, Math.max(0, dot(from, span) / dot(span, span)));
            if (norm(from.map((v, k) => v - share * span[k])) > seam.reachM) continue;
            // An elliptic cone's first row is the contact's normal force. The slip is across that normal.
            const normal = (c.frame as Float64Array).subarray(0, 3),
              of = this.pointVelocity(body, p),
              by = this.pointVelocity(model.geom_bodyid[cutting], p),
              v = by.map((x, k) => x - of[k]),
              along = dot(v, normal);
            cuts[s].push({
              cell: Math.min(seam.held.length - 1, Math.floor(share * seam.held.length)),
              loadN: data.efc_force[c.efc_address],
              slipMS: norm(v.map((x, k) => x - along * normal[k])),
            });
          }
        } finally {
          c.delete();
        }
      }
    } finally {
      contacts.delete();
    }
    this.sealed.forEach(({ seam }, s) => {
      if (cuts[s].reduce((sum, { loadN }) => sum + loadN, 0) < seam.minLoadN) return;
      const cellJ = (seam.toughnessJPerM * norm(seam.span)) / seam.held.length;
      for (const { cell, loadN, slipMS } of cuts[s]) {
        seam.rupture[cell] = Math.min(1, seam.rupture[cell] + (loadN * slipMS) / this.spec.physicsHz / cellJ);
        if (seam.rupture[cell] === 1) (data.eq_active as Uint8Array)[seam.held[cell]] = 0;
      }
    });
  }
  // A vector of a body's frame in the world.
  private worldVector(body: number, v: Vec3): Vec3 {
    const xmat = this.data.xmat as Float64Array;
    return [0, 1, 2].map((row) => {
      const r = 9 * body + 3 * row;
      return xmat[r] * v[0] + xmat[r + 1] * v[1] + xmat[r + 2] * v[2];
    }) as Vec3;
  }
  // A point of a body's frame in the world.
  private worldPoint(body: number, pos: Vec3): Vec3 {
    const xpos = this.data.xpos as Float64Array,
      offset = this.worldVector(body, pos);
    return [0, 1, 2].map((k) => xpos[3 * body + k] + offset[k]) as Vec3;
  }
  // The velocity of the point of a body at world point p. MuJoCo gives the body's about its tree's center of mass.
  private pointVelocity(body: number, p: Vec3): Vec3 {
    const [wx, wy, wz, vx, vy, vz] = (this.data.cvel as Float64Array).subarray(6 * body, 6 * body + 6),
      com = 3 * this.model.body_rootid[body],
      [x, y, z] = p.map((v, k) => v - (this.data.subtree_com as Float64Array)[com + k]);
    return [vx + wy * z - wz * y, vy + wz * x - wx * z, vz + wx * y - wy * x];
  }
  // Takes the joints and the declared objects to where another engine measured them, without integrating: the
  // bodies, the Jacobians and the camera then stand at that state. A marker or fixed object keeps the pose reset
  // gave it.
  follow(joints: number[], measured: Measurement) {
    if (joints.length !== this.addresses.length || measured.objects.length !== this.declared.length)
      throw new Error('Expected the measured state of this scene');
    const q = this.data.qpos as Float64Array;
    this.addresses.forEach((address, i) => (q[address] = joints[i]));
    this.declared.forEach((i, slot) => {
      const object = this.objects[i],
        state = measured.objects[slot];
      if (!('mocap' in object)) q.set(state.pose, object.position);
      object.parts.forEach((part, k) => (q[part.position] = state.joints![k]));
    });
    this.mj.mj_kinematics(this.model, this.data);
    this.mj.mj_comPos(this.model, this.data);
    this.mj.mj_camlight(this.model, this.data);
  }
  actuatorTargets() {
    return Array.from((this.data.ctrl as Float64Array).subarray(0, this.addresses.length));
  }
  // Applies one command per actuator, in actuator order, to the next step.
  actuate(controls: Float64Array) {
    if (controls.length !== this.actuatorCount) throw new Error('Expected one command per actuator');
    (this.data.ctrl as Float64Array).set(controls);
  }
  // The named actuator, the joint slot its transmission drives, if any, and its control range.
  actuator(name: string) {
    const index = this.mj.mj_name2id(this.model, this.mj.mjtObj.mjOBJ_ACTUATOR.value, name);
    if (index < 0) throw new Error(`Missing model element ${name}`);
    return {
      index,
      slot: this.jointIds.indexOf(this.model.actuator_trnid[index * 2]),
      range: [this.model.actuator_ctrlrange[2 * index], this.model.actuator_ctrlrange[2 * index + 1]],
    };
  }
  // The limit on the summed actuator force at the joint in this slot, if it has one.
  forceLimit(slot: number): [number, number] | undefined {
    const joint = this.jointIds[slot];
    return this.model.jnt_actfrclimited[joint]
      ? [this.model.jnt_actfrcrange[joint * 2], this.model.jnt_actfrcrange[joint * 2 + 1]]
      : undefined;
  }
  // Whether the joints in these slots are hinges, each on the body of the one before or below it.
  serialHinges(slots: number[]) {
    const { model, mj } = this;
    const joints = slots.map((slot) => this.jointIds[slot]);
    return joints.every((joint, i) => {
      let body = model.jnt_bodyid[joint];
      if (i > 0)
        while (body > 0 && body !== model.jnt_bodyid[joints[i - 1]]) body = model.body_parentid[body];
      return model.jnt_type[joint] === mj.mjtJoint.mjJNT_HINGE.value && body > 0;
    });
  }
  // World axes of the joints in these slots, three values each, by forward kinematics with those
  // joints at positions q. Joints not listed keep the positions an earlier query gave them.
  jointAxes(slots: number[], q: number[]) {
    const qpos = this.commanded.qpos as Float64Array;
    slots.forEach((slot, j) => (qpos[this.addresses[slot]] = q[j]));
    this.mj.mj_kinematics(this.model, this.commanded);
    const xaxis = this.commanded.xaxis as Float64Array,
      axes = new Float64Array(3 * slots.length);
    slots.forEach((slot, j) => {
      const joint = this.jointIds[slot];
      axes.set(xaxis.subarray(3 * joint, 3 * joint + 3), 3 * j);
    });
    return axes;
  }
  joints(): number[] {
    const q = this.data.qpos as Float64Array;
    return this.addresses.map((address) => q[address]);
  }
  // Reads a body's position and its translational Jacobian over the named joints, on the simulated state.
  trackBody(body: string, joints: string[]): () => FingertipState {
    const tip = this.mj.mj_name2id(this.model, this.mj.mjtObj.mjOBJ_BODY.value, body);
    const arm = joints.map((name) => {
      const slot = this.spec.joints.findIndex((j) => j.name === name);
      if (slot < 0) throw new Error(`Missing joint ${name}`);
      const id = this.model.actuator_trnid[2 * slot];
      return {
        joint: this.spec.joints[slot],
        qpos: this.addresses[slot],
        dof: this.model.jnt_dofadr[id] as number,
      };
    });
    if (tip < 0) throw new Error(`Missing body ${body}`);
    const nv = this.model.nv;
    const buffer = (this.pointJacobian ??= new this.mj.DoubleBuffer(3 * nv));
    return () => {
      this.mj.mj_jacBody(this.model, this.data, buffer, null, tip);
      const jac = buffer.GetView() as Float64Array;
      const pos = this.data.xpos as Float64Array;
      const q = this.data.qpos as Float64Array;
      return {
        position: [pos[3 * tip], pos[3 * tip + 1], pos[3 * tip + 2]],
        arm: arm.map(({ joint, qpos, dof }) => ({
          joint,
          angle: q[qpos],
          jacobian: [jac[dof], jac[nv + dof], jac[2 * nv + dof]],
        })),
      };
    };
  }
  // Forward kinematics of the named bodies with the named joints at positions q, apart from the simulated
  // state. `jacobian` is that of a world point carried by the first body, over the first `columns` joints.
  limb(bodies: string[], joints: string[], columns: number): (q: number[]) => LimbPose {
    const { mj, model } = this;
    const ids = bodies.map((name) => {
      const body = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY.value, name);
      if (body < 0) throw new Error(`Missing body ${name}`);
      return body;
    });
    const slots = joints.map((name) => {
      const slot = this.spec.joints.findIndex((j) => j.name === name);
      if (slot < 0) throw new Error(`Missing joint ${name}`);
      return slot;
    });
    const dofs = slots.slice(0, columns).map((slot) => model.jnt_dofadr[this.jointIds[slot]] as number);
    const nv = model.nv;
    const linear = (this.pointJacobian ??= new mj.DoubleBuffer(3 * nv)),
      angular = (this.rotationJacobian ??= new mj.DoubleBuffer(3 * nv));
    return (q) => {
      const data = this.commanded,
        qpos = data.qpos as Float64Array;
      // Every other joint stands at the model's reference, whatever an earlier query left. The poses depend only on
      // the listed joints, but the Jacobian is taken about the root's centre of mass, so its rounding would follow
      // the queries before it, and an episode would depend on what the process ran earlier.
      qpos.set(model.qpos0 as Float64Array);
      slots.forEach((slot, j) => (qpos[this.addresses[slot]] = q[j]));
      mj.mj_kinematics(model, data);
      mj.mj_comPos(model, data);
      const xpos = data.xpos as Float64Array,
        first = ids[0];
      return {
        positions: ids.map((b) => [xpos[3 * b], xpos[3 * b + 1], xpos[3 * b + 2]]),
        rotation: Array.from((data.xmat as Float64Array).subarray(9 * first, 9 * first + 9)),
        jacobian: (point) => {
          mj.mj_jac(model, data, linear, angular, point, first);
          const p = linear.GetView() as Float64Array,
            r = angular.GetView() as Float64Array;
          return [0, 1, 2]
            .map((row) => dofs.map((dof) => p[row * nv + dof]))
            .concat([0, 1, 2].map((row) => dofs.map((dof) => r[row * nv + dof])));
        },
      };
    };
  }
  // Vertices of the convex collision geoms of a catalog object's base in the scene, in the object's frame: a mesh's
  // vertices, a box's corners, and points around the ends of a cylinder and around a sphere. Privileged: only the
  // teacher reads it.
  hull(name: string): Vec3[] {
    const { mj, model } = this,
      object = this.objects.find((o) => o.name === name);
    if (!object) throw new Error(`Missing object ${name}`);
    const points: Vec3[] = [];
    for (const g of object.geoms) {
      if (model.geom_contype[g] === 0 && model.geom_conaffinity[g] === 0) continue;
      const [w, x, y, z] = (model.geom_quat as Float64Array).subarray(4 * g, 4 * g + 4),
        at = (model.geom_pos as Float64Array).subarray(3 * g, 3 * g + 3);
      // The geom's rotation, body from geom, row by row.
      const r = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
      ];
      const local: number[][] = [];
      const type = model.geom_type[g];
      if (type === mj.mjtGeom.mjGEOM_MESH.value) {
        const mesh = model.geom_dataid[g],
          first = model.mesh_vertadr[mesh],
          vert = model.mesh_vert as Float32Array;
        for (let v = 0; v < model.mesh_vertnum[mesh]; v++) local.push([0, 1, 2].map((k) => vert[3 * (first + v) + k]));
      } else if (type === mj.mjtGeom.mjGEOM_BOX.value) {
        const size = (model.geom_size as Float64Array).subarray(3 * g, 3 * g + 3);
        for (let corner = 0; corner < 8; corner++) local.push([0, 1, 2].map((k) => (corner & (1 << k) ? 1 : -1) * size[k]));
      } else if (type === mj.mjtGeom.mjGEOM_CYLINDER.value) {
        // Sixteen points around each end, from square roots alone so that every host gives the same points.
        const [radius, half] = (model.geom_size as Float64Array).subarray(3 * g, 3 * g + 2);
        for (const [c, s] of ROUND) for (const end of [-half, half]) local.push([radius * c, radius * s, end]);
      } else if (type === mj.mjtGeom.mjGEOM_SPHERE.value) {
        // Three great circles of sixteen points.
        const radius = model.geom_size[3 * g];
        for (const [c, s] of ROUND)
          local.push([radius * c, radius * s, 0], [radius * c, 0, radius * s], [0, radius * c, radius * s]);
      }
      for (const p of local) points.push(r.map((row, k) => at[k] + row[0] * p[0] + row[1] * p[1] + row[2] * p[2]) as Vec3);
    }
    return points;
  }
  // The colliding box geoms of a catalog object's base in the scene that stand square in the object's frame, as
  // centers and half sizes, for a teacher that reads the object's shape. Privileged: only the teacher reads it.
  boxes(name: string): Box[] {
    const { mj, model } = this,
      object = this.objects.find((o) => o.name === name);
    if (!object) throw new Error(`Missing object ${name}`);
    return object.geoms
      .filter(
        (g) =>
          (model.geom_contype[g] !== 0 || model.geom_conaffinity[g] !== 0) &&
          model.geom_type[g] === mj.mjtGeom.mjGEOM_BOX.value &&
          Math.abs(Math.abs((model.geom_quat as Float64Array)[4 * g]) - 1) < 1e-9
      )
      .map((g) => ({
        center: Array.from((model.geom_pos as Float64Array).subarray(3 * g, 3 * g + 3)) as Vec3,
        half: Array.from((model.geom_size as Float64Array).subarray(3 * g, 3 * g + 3)) as Vec3,
      }));
  }
  // The shapes of a catalog object's base in the scene that declare an affordance, in model order, in the object's
  // frame: a cylinder's center, unit axis, radius and half length, a box's center and half sizes, and a sphere's
  // center and radius. An object that declares no such affordance has none. Privileged: only the teacher reads it.
  affordance(name: string, affordance: Affordance): Shapes {
    const { mj, model } = this,
      object = this.objects.find((o) => o.name === name);
    if (!object) throw new Error(`Missing object ${name}`);
    const declared = object.affordances[affordance] ?? [],
      tagged = object.geoms.filter((g) => declared.includes(g)),
      center = (g: number) => Array.from((model.geom_pos as Float64Array).subarray(3 * g, 3 * g + 3)) as Vec3,
      size = model.geom_size as Float64Array;
    return {
      cylinders: tagged
        .filter((g) => model.geom_type[g] === mj.mjtGeom.mjGEOM_CYLINDER.value)
        .map((g) => {
          const [w, x, y, z] = (model.geom_quat as Float64Array).subarray(4 * g, 4 * g + 4);
          return {
            center: center(g),
            // The geom's own z axis.
            axis: [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)] as Vec3,
            radius: size[3 * g],
            halfLength: size[3 * g + 1],
          };
        }),
      boxes: tagged
        .filter((g) => model.geom_type[g] === mj.mjtGeom.mjGEOM_BOX.value)
        .map((g) => ({ center: center(g), half: Array.from(size.subarray(3 * g, 3 * g + 3)) as Vec3 })),
      spheres: tagged
        .filter((g) => model.geom_type[g] === mj.mjtGeom.mjGEOM_SPHERE.value)
        .map((g) => ({ center: center(g), radius: size[3 * g] })),
    };
  }
  // A moving part in the object's frame with its joint at zero: the center of the top of its collision geoms, their
  // bounding box, its joint's axis and the point the axis passes through, and its box geoms as centers and half sizes,
  // for parts whose body and geoms stand square in the object. Privileged: only the teacher reads it.
  part(
    name: string,
    joint: string
  ): { top: Vec3; low: Vec3; high: Vec3; axis: Vec3; anchor: Vec3; boxes: { center: Vec3; half: Vec3 }[] } {
    const { mj, model } = this,
      part = this.objects.find((o) => o.name === name)?.parts.find((p) => p.name === joint);
    if (!part) throw new Error(`Missing part ${joint} of ${name}`);
    const low = [Infinity, Infinity, Infinity],
      high = [-Infinity, -Infinity, -Infinity];
    const at = (model.body_pos as Float64Array).subarray(3 * part.body, 3 * part.body + 3);
    for (const g of part.geoms) {
      const size = (model.geom_size as Float64Array).subarray(3 * g, 3 * g + 3),
        type = model.geom_type[g];
      const half =
        type === mj.mjtGeom.mjGEOM_BOX.value
          ? [size[0], size[1], size[2]]
          : type === mj.mjtGeom.mjGEOM_CYLINDER.value
            ? [size[0], size[0], size[1]]
            : [size[0], size[0], size[0]];
      for (let k = 0; k < 3; k++) {
        const center = at[k] + model.geom_pos[3 * g + k];
        low[k] = Math.min(low[k], center - half[k]);
        high[k] = Math.max(high[k], center + half[k]);
      }
    }
    const id = model.body_jntadr[part.body];
    const offset = (v: ArrayLike<number>) => [0, 1, 2].map((k) => at[k] + v[k]) as Vec3;
    return {
      top: [(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, high[2]],
      low: low as Vec3,
      high: high as Vec3,
      axis: Array.from((model.jnt_axis as Float64Array).subarray(3 * id, 3 * id + 3)) as Vec3,
      anchor: offset((model.jnt_pos as Float64Array).subarray(3 * id, 3 * id + 3)),
      boxes: part.geoms
        .filter((g) => model.geom_type[g] === mj.mjtGeom.mjGEOM_BOX.value)
        .map((g) => ({
          center: offset((model.geom_pos as Float64Array).subarray(3 * g, 3 * g + 3)),
          half: Array.from((model.geom_size as Float64Array).subarray(3 * g, 3 * g + 3)) as Vec3,
        })),
    };
  }
  // Adds to a measurement of the declared objects what this world's bodies and geoms give at the state it stands
  // in: each object's named points, and, when a rule reads it, how far each hand is from the object. The world
  // stands in that state after a step, a reset or `follow`.
  situate(measured: Measurement): Measurement {
    this.declared.forEach((i, slot) => {
      const object = this.objects[i],
        state = measured.objects[slot];
      if (object.sites.length)
        state.sites = Object.fromEntries(
          object.sites.map(({ name, body, pos, axis }) => [
            name,
            { positionM: this.worldPoint(body, pos), ...(axis && { axis: this.worldVector(body, axis) }) },
          ])
        );
      // The distances cost a query per pair of geoms, so they are taken when first read.
      let distance: { left: number; right: number } | undefined;
      Object.defineProperty(state, 'handDistanceM', {
        configurable: true,
        enumerable: false,
        get: () => (distance ??= { left: this.handDistance('left', object), right: this.handDistance('right', object) }),
      });
    });
    return measured;
  }
  // Whether a geom is one of the robot's collision shapes: they carry this contact type, the hands' beside the one
  // that lets the two hands meet.
  robotGeom(geom: number) {
    return (this.model.geom_contype[geom] & 2) !== 0;
  }
  // The least distance from a hand's geoms to an object's colliding geoms, or to all of a marker's, up to 0.5 m.
  private handDistance(side: 'left' | 'right', object: SceneBody) {
    const { model, data, mj } = this,
      at = data.geom_xpos as Float64Array,
      reach = model.geom_rbound as Float64Array,
      all = [...object.geoms, ...object.parts.flatMap((p) => p.geoms)],
      solid = all.filter((g) => model.geom_contype[g] !== 0 || model.geom_conaffinity[g] !== 0),
      geoms = solid.length ? solid : all;
    let least = 0.5;
    for (const h of this.hands[side])
      for (const g of geoms) {
        // Two geoms are no nearer than their centers less their bounding radii.
        const apart = Math.hypot(at[3 * h] - at[3 * g], at[3 * h + 1] - at[3 * g + 1], at[3 * h + 2] - at[3 * g + 2]);
        if (apart - reach[h] - reach[g] >= least) continue;
        least = Math.min(least, mj.mj_geomDistance(model, data, h, g, least, null));
      }
    return least;
  }
  measure(): Measurement {
    const touched = this.declared.map(() => ({
      table: false,
      robot: new Set<string>(),
      objects: new Set<number>(),
      // The robot geoms on each part, by the part's place among the object's parts, -1 for its base.
      parts: new Map<number, Set<string>>(),
    }));
    const touch = (geom: number, other: number) => {
      const slot = this.owner[geom];
      if (slot < 0) return;
      if (other === this.table) touched[slot].table = true;
      if (this.owner[other] >= 0) touched[slot].objects.add(this.owner[other]);
      if (this.robotGeom(other)) {
        touched[slot].robot.add(this.geomNames[other]);
        const part = this.partOf[geom];
        touched[slot].parts.set(part, (touched[slot].parts.get(part) ?? new Set()).add(this.geomNames[other]));
      }
    };
    const contacts = this.data.contact;
    try {
      for (let i = 0; i < contacts.size(); i++) {
        const c = contacts.get(i)!;
        try {
          if (c.efc_address < 0 || c.dist > 0) continue;
          touch(c.geom1, c.geom2);
          touch(c.geom2, c.geom1);
        } finally {
          c.delete();
        }
      }
    } finally {
      contacts.delete();
    }
    const q = this.data.qpos as Float64Array,
      qvel = this.data.qvel as Float64Array;
    return this.situate({
      objects: this.declared.map((i, slot) => {
        const object = this.objects[i];
        const contact = {
          table: touched[slot].table,
          robot: Array.from(touched[slot].robot).sort(),
          touching: Array.from(touched[slot].objects).sort((a, b) => a - b),
        };
        const { parts } = object;
        const jointed = parts.length > 0 && {
          joints: parts.map((p) => q[p.position]),
          jointVelocities: parts.map((p) => qvel[p.velocity]),
          ...partContacts(touched[slot].parts, (k) => (k < 0 ? 'base' : parts[k].name)),
          ...(object.seam && { rupture: [...object.seam.rupture] }),
        };
        // A marker or fixed object keeps the pose reset gave it. A marker touches nothing.
        if ('mocap' in object) {
          const { mocap } = object;
          return {
            pose: [
              ...(this.data.mocap_pos as Float64Array).subarray(3 * mocap, 3 * mocap + 3),
              ...(this.data.mocap_quat as Float64Array).subarray(4 * mocap, 4 * mocap + 4),
            ],
            linearSpeed: 0,
            angularSpeed: 0,
            ...contact,
            ...jointed,
          };
        }
        const { position, velocity } = object;
        const v = qvel.subarray(velocity, velocity + 6);
        return {
          pose: Array.from(q.subarray(position, position + 7)),
          linearSpeed: Math.hypot(v[0], v[1], v[2]),
          angularSpeed: Math.hypot(v[3], v[4], v[5]),
          ...contact,
          ...jointed,
        };
      }),
    });
  }
  // Where the robot touches the table or a declared object, as measure counts a contact: each robot geom with what it
  // touches, `table` or the object's name, once and sorted. measure reports no contact of the robot with the table.
  robotContacts(): string[] {
    const found = new Set<string>(),
      robot = (g: number) => this.robotGeom(g);
    const contacts = this.data.contact;
    try {
      for (let i = 0; i < contacts.size(); i++) {
        const c = contacts.get(i)!;
        try {
          if (c.efc_address < 0 || c.dist > 0 || robot(c.geom1) === robot(c.geom2)) continue;
          const [hand, other] = robot(c.geom1) ? [c.geom1, c.geom2] : [c.geom2, c.geom1];
          const slot = this.owner[other];
          if (other === this.table) found.add(`${this.geomNames[hand]} touches the table`);
          else if (slot >= 0) found.add(`${this.geomNames[hand]} touches ${this.objects[this.declared[slot]].name}`);
        } finally {
          c.delete();
        }
      }
    } finally {
      contacts.delete();
    }
    return Array.from(found).sort();
  }
  checkWarnings() {
    // The binding returns a vector owned by MjData. Its get() returns a copy.
    const warnings = this.data.warning;
    for (let i = 0; i < warnings.size(); i++) {
      const warning = warnings.get(i)!;
      try {
        if (warning.number) throw new Error(`MuJoCo warning ${i} (${warning.number})`);
      } finally {
        warning.delete();
      }
    }
  }
  close() {
    this.pointJacobian?.delete();
    this.rotationJacobian?.delete();
    this.commanded.delete();
    this.data.delete();
    this.model.delete();
  }
}
