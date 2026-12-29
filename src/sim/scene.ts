import { assetOf, InputError, type Placement, type Workcell } from './contract';

// A scene is everything of an episode but the robot. Its frame is its own: positions are in meters with z up, and the
// robot stands at the origin.

// A surface that objects are set on: a box whose top stands at topM.
export interface Surface {
  name: 'table';
  topM: number;
  centerM: [number, number];
  halfSizeM: [number, number];
  thicknessM: number;
  rgba: [number, number, number, number];
  friction: [number, number, number];
}
// A fixed box or plane, such as the floor, a leg or a rail.
export interface Fixture {
  name: string;
  type: 'box' | 'plane';
  posM: [number, number, number];
  halfSizeM: number[];
  rgba: [number, number, number, number];
}
// How a contact closes where a geom states no time constant of its own: MuJoCo's solref.
export interface Contact {
  timeConstS: number;
  dampingRatio: number;
}
// The fixed part of a scene. A scene has one work surface so far, whose geom is `table_top`. `contact` holds for
// the whole scene document: the surface, the fixtures, the objects and any geom of the robot that states none.
export interface SceneGround {
  surfaces: [Surface];
  fixtures: Fixture[];
  contact?: Contact;
}
// An object of a scene: a catalog object, or with `asset` an instance of one under a name of its own, which may
// state its own `color`. One without a position gets its pose from each episode.
export type SceneObject = Omit<Placement, 'positionM'> & Partial<Pick<Placement, 'positionM'>>;
// A scene as a file or a task states it: its own ground, or the scene it extends, and its objects.
export interface SceneFile {
  schemaVersion?: 1;
  id?: string;
  extends?: string;
  surfaces?: [Surface];
  fixtures?: Fixture[];
  contact?: Contact;
  objects?: SceneObject[];
}
// A scene with nothing left to look up: its ground, and its objects after those of the scenes it extends.
export interface Scene extends SceneGround {
  id?: string;
  objects: SceneObject[];
}
// Gives the scene a reference names, with the loader for the references that scene makes in turn, or nothing.
export type SceneLoader = (reference: string) => { scene: SceneFile; load: SceneLoader } | undefined;

const numbers = (v: unknown, count: number, positive = false): v is number[] =>
  Array.isArray(v) && v.length === count && v.every((x) => Number.isFinite(x) && (!positive || x > 0));
const color = (v: unknown) => numbers(v, 4) && v.every((x) => x >= 0 && x <= 1);
// A scene's fixed part, checked where it enters: from a file, a task or a recording.
export function readGround(value: unknown, at = '/scene'): SceneGround {
  const ground = value as SceneGround,
    table = ground?.surfaces?.[0];
  if (
    !Array.isArray(ground?.surfaces) ||
    ground.surfaces.length !== 1 ||
    table?.name !== 'table' ||
    !numbers([table.topM, table.thicknessM], 2, true) ||
    !numbers(table.centerM, 2) ||
    !numbers(table.halfSizeM, 2, true) ||
    !color(table.rgba) ||
    !numbers(table.friction, 3, true)
  )
    throw new InputError(at + '/surfaces', 'Expected one work surface named table');
  if (
    !Array.isArray(ground.fixtures) ||
    new Set(ground.fixtures.map((f) => f?.name)).size !== ground.fixtures.length ||
    !ground.fixtures.every(
      (f) =>
        typeof f.name === 'string' &&
        /^[a-z][a-z0-9_]{0,31}$/.test(f.name) &&
        f.name !== 'table_top' &&
        (f.type === 'box' || f.type === 'plane') &&
        numbers(f.posM, 3) &&
        numbers(f.halfSizeM, f.type === 'box' ? 3 : 2, true) &&
        color(f.rgba)
    )
  )
    throw new InputError(at + '/fixtures', 'Expected uniquely named boxes and planes, other than table_top');
  const { contact } = ground;
  if (contact !== undefined && !numbers([contact?.timeConstS, contact?.dampingRatio], 2, true))
    throw new InputError(at + '/contact', 'Expected a positive timeConstS and dampingRatio');
  return { surfaces: ground.surfaces, fixtures: ground.fixtures, ...(contact && { contact }) };
}
// The scene a file or a task states, with the scenes it extends looked up through `load`: the nearest ground, and
// the objects of each scene from the first extended to this one.
export function resolveScene(file: SceneFile, load: SceneLoader, at = '/scene', depth = 0): Scene {
  if (depth > 8) throw new InputError(at + '/extends', 'Scenes extend one another in a circle');
  let parent: Scene | undefined;
  if (file.extends !== undefined) {
    const found = load(file.extends);
    if (!found) throw new InputError(at + '/extends', `Unknown scene ${file.extends}`);
    parent = resolveScene(found.scene, found.load, at, depth + 1);
  }
  if (!file.surfaces && file.fixtures) throw new InputError(at + '/fixtures', 'A scene gives its fixtures with its surface');
  if (!file.surfaces && file.contact) throw new InputError(at + '/contact', 'A scene gives its contact with its surface');
  const ground = file.surfaces
    ? readGround({ surfaces: file.surfaces, fixtures: file.fixtures ?? [], contact: file.contact }, at)
    : parent;
  if (!ground) throw new InputError(at, 'Give the scene a work surface, or a scene to extend');
  return {
    ...(file.id !== undefined && { id: file.id }),
    surfaces: ground.surfaces,
    fixtures: ground.fixtures,
    ...(ground.contact && { contact: ground.contact }),
    // Copies, so that changing a resolved scene leaves the file it came from as it was. An object that names itself
    // as its asset is the catalog object, and a resolved scene says so in one way.
    objects: [...(parent?.objects ?? []), ...(file.objects ?? [])].map(({ asset, ...o }) => ({
      ...o,
      ...(asset !== undefined && asset !== o.name && { asset }),
    })),
  };
}
// The top of a scene's work surface and its horizontal extent, minimum then maximum x and y.
export function tableOf({ surfaces: [table] }: SceneGround) {
  const round = (v: number) => Math.round(v * 1e9) / 1e9,
    [cx, cy] = table.centerM,
    [hx, hy] = table.halfSizeM;
  return {
    tableTopM: table.topM,
    tableAreaM: [
      [round(cx - hx), round(cy - hy)],
      [round(cx + hx), round(cy + hy)],
    ] as [[number, number], [number, number]],
  };
}
// The MJCF bodies of a scene's fixed part, as scripts/prepare_workcell.py writes an environment's: a static body
// named `environment` with the work surface `table_top` first in it and the fixtures in order. Every geom takes the
// document's contact defaults but the friction the surface states.
export function groundBodies({ surfaces: [table], fixtures }: SceneGround) {
  const text = (values: number[]) => values.join(' '),
    half = table.thicknessM / 2,
    masks = 'contype="1" conaffinity="3"';
  const top =
    `<geom name="table_top" type="box" pos="${text([...table.centerM, table.topM - half])}" ` +
    `size="${text([...table.halfSizeM, half])}" rgba="${text(table.rgba)}" friction="${text(table.friction)}" ${masks}/>`;
  const fixed = fixtures.map(
    (f) =>
      // A plane's third size is the spacing of its rendered grid.
      `<geom name="${f.name}" type="${f.type}" pos="${text(f.posM)}" ` +
      `size="${text(f.type === 'box' ? f.halfSizeM : [...f.halfSizeM, 0.05])}" rgba="${text(f.rgba)}" ${masks}/>`
  );
  return `<body name="environment">${top}${fixed.join('')}</body>`;
}

// The fixed part of a scene, without its objects.
export const sceneGround = ({ surfaces, fixtures, contact }: SceneGround): SceneGround => ({
  surfaces,
  fixtures,
  ...(contact && { contact }),
});
// The part of a scene document that a scene's ground states: its contact default, where it gives one, and its
// bodies. An engine beside the host receives this text and compiles the same document.
export function groundDocument(ground: SceneGround) {
  const { contact } = ground;
  return (
    (contact ? `<default><geom solref="${contact.timeConstS} ${contact.dampingRatio}"/></default>` : '') +
    `<worldbody>${groundBodies(ground)}</worldbody>`
  );
}

type Entry = Workcell['objects'][number];
type Bounds = { min: number[]; max: number[] };
// The least and the greatest of r cos θ for θ within `reach` of `mid`: the ends of the arc, or r where the arc
// crosses the axis.
function arcSpan(r: number, mid: number, reach: number) {
  const crosses = (axis: number) => Math.abs(Math.atan2(Math.sin(mid - axis), Math.cos(mid - axis))) <= reach,
    ends = [r * Math.cos(mid - reach), r * Math.cos(mid + reach)];
  return [crosses(Math.PI) ? -r : Math.min(...ends), crosses(0) ? r : Math.max(...ends)];
}
// The space an object and its jitter may occupy at the start: world bounds of its turned collision box, over every
// heading the seed may give it. An object that moves with another has that one's offsets, and that one's seeded
// turn carries it round that one's place.
function startBounds(
  { positionM: [x, y, z], yawRad = 0, pitchRad = 0, rollRad = 0, jitterXYM = 0, jitterYawRad = 0 }: Placement,
  entry: Entry,
  leader?: Placement
) {
  const [[x0, y0, z0], [x1, y1, z1]] = entry.boundsM,
    swing = leader?.jitterYawRad ?? 0,
    turn = jitterYawRad + swing,
    reachM = leader ? (leader.jitterXYM ?? 0) : jitterXYM,
    c = Math.cos(yawRad),
    s = Math.sin(yawRad),
    cr = Math.cos(rollRad),
    sr = Math.sin(rollRad),
    cp = Math.cos(pitchRad),
    sp = Math.sin(pitchRad);
  // Each corner turned about x by the roll, about y by the pitch, then about the vertical by the yaw: where the
  // yaw puts it, and how far along x and y the seeded turns may carry it on its arc.
  const corners = [x0, x1].flatMap((u) =>
    [y0, y1].flatMap((v) =>
      [z0, z1].map((w) => {
        const v1 = v * cr - w * sr,
          w1 = v * sr + w * cr,
          u1 = u * cp + w1 * sp,
          r = Math.hypot(u1, v1),
          heading = Math.atan2(v1, u1) + yawRad;
        return [
          turn > 0 ? arcSpan(r, heading, turn) : [u1 * c - v1 * s],
          turn > 0 ? arcSpan(r, heading - Math.PI / 2, turn) : [u1 * s + v1 * c],
          [w1 * cp - u * sp],
        ];
      })
    )
  );
  // Where its origin may stand before the offsets: on an arc about the one it moves with, if that one turns.
  let across = [x],
    along = [y];
  if (leader && swing > 0) {
    const [lx, ly] = leader.positionM,
      r = Math.hypot(x - lx, y - ly),
      heading = Math.atan2(y - ly, x - lx);
    across = arcSpan(r, heading, swing).map((d) => lx + d);
    along = arcSpan(r, heading - Math.PI / 2, swing).map((d) => ly + d);
  }
  const reach = (axis: number, pick: (...values: number[]) => number) => pick(...corners.flatMap((p) => p[axis]));
  return {
    min: [Math.min(...across) + reach(0, Math.min) - reachM, Math.min(...along) + reach(1, Math.min) - reachM, z + reach(2, Math.min)],
    max: [Math.max(...across) + reach(0, Math.max) + reachM, Math.max(...along) + reach(1, Math.max) + reachM, z + reach(2, Math.max)],
  };
}
// The part of an object's interior that stays open wherever its jitter puts it: an upright square around the turned
// interior's center, inside the square of the interior's shorter half extent whatever the yaw. A round interior
// also keeps to its circle, narrowed by the farthest the jitter can move its center, diagonally. An object that
// moves with another has that one's offsets and turn.
type Interior = Bounds & { round?: { center: [number, number]; radius: number } };
function startInterior(
  { positionM: [x, y, z], yawRad = 0, pitchRad, rollRad, jitterXYM = 0, jitterYawRad = 0 }: Placement,
  entry: Entry,
  leader?: Placement
): Interior | undefined {
  if (!entry.interiorM || rollRad !== undefined || pitchRad !== undefined) return;
  const [low, high] = entry.interiorM,
    swing = leader?.jitterYawRad ?? 0,
    reachM = leader ? (leader.jitterXYM ?? 0) : jitterXYM,
    c = Math.cos(yawRad),
    s = Math.sin(yawRad),
    u = (low[0] + high[0]) / 2,
    v = (low[1] + high[1]) / 2,
    // A seeded turn may bring the interior's diagonal onto an axis.
    spread = jitterYawRad + swing > 0 ? Math.SQRT2 : Math.abs(c) + Math.abs(s),
    half = Math.min(high[0] - low[0], high[1] - low[1]) / 2 / spread - reachM;
  // An interior off its object's axis goes round with the turn.
  if (half <= 0 || (jitterYawRad > 0 && Math.hypot(u, v) > 1e-9)) return;
  const cx = x + u * c - v * s,
    cy = y + u * s + v * c,
    radius = entry.interiorRadiusM === undefined ? undefined : entry.interiorRadiusM - reachM * Math.SQRT2;
  // So does one that does not stand where the object it moves with turns.
  if (leader && swing > 0 && Math.hypot(cx - leader.positionM[0], cy - leader.positionM[1]) > 1e-9) return;
  if (radius !== undefined && radius <= 0) return;
  return {
    min: [cx - half, cy - half, z + low[2]],
    max: [cx + half, cy + half, z + high[2]],
    ...(radius !== undefined && { round: { center: [cx, cy], radius } }),
  };
}
type Placed = Bounds & { fixed: boolean; interior?: Interior };
// Whether an object starts inside another's open interior: its start bounds lie inside that interior, to 10 µm in
// height, and in a round interior every corner of their footprint lies within its circle. A fixed object that
// reaches through it, as a peg through a ring, counts only within the other's height.
const inside = (inner: Placed, outer: Placed) =>
  outer.interior !== undefined &&
  [0, 1, 2].every((axis) => {
    const slack = axis === 2 ? 1e-5 : 0,
      clip = axis === 2 && inner.fixed;
    return (
      outer.interior!.min[axis] <= (clip ? Math.max(inner.min[2], outer.min[2]) : inner.min[axis]) + slack &&
      (clip ? Math.min(inner.max[2], outer.max[2]) : inner.max[axis]) <= outer.interior!.max[axis] + slack
    );
  }) &&
  (outer.interior.round === undefined ||
    [inner.min[0], inner.max[0]].every((x) =>
      [inner.min[1], inner.max[1]].every((y) => {
        const { center, radius } = outer.interior!.round!;
        return (x - center[0]) ** 2 + (y - center[1]) ** 2 <= radius * radius;
      })
    ));
// Checks one start of a scene's objects against what may carry them, with `at(i)` the field of object i and `catalog`
// the workcell's objects by their catalog names. An object
// and its jitter must fit above the work surface or above the top of one fixed box, as a counter beside a sink,
// and stand apart from the others, or inside a container's interior. The work surface stays the one tabletop that
// rules and teachers know. Objects that move together are posed against each other by the scene and are not
// checked against each other: a spoon may stand in its jar and a lid on the step of its pot, and `sim scene check`
// tells whether they rest as posed. An
// object whose pose an episode gives comes from a sampler that keeps the objects apart and on the surface by
// their shapes: their bounds may overlap all the same, as those of two balls on a diagonal do, or reach past the
// edge, as those of a turned plate do. So such an object only has to stand above a support with its origin over it.
export function checkStart(
  starts: Placement[],
  sampled: boolean[],
  catalog: Map<string, Entry>,
  ground: SceneGround,
  at: (i: number) => string
) {
  const { tableTopM, tableAreaM } = tableOf(ground),
    // What an object may start over: the work surface, and the top of each fixed box, as a counter beside a sink.
    supports = [
      { min: tableAreaM[0], max: tableAreaM[1], topM: tableTopM },
      ...ground.fixtures
        .filter((f) => f.type === 'box')
        .map(({ posM: [x, y, z], halfSizeM: [hx, hy, hz] }) => ({
          min: [x - hx, y - hy],
          max: [x + hx, y + hy],
          topM: z + hz,
        })),
    ],
    // Each object as it stands against those it does not move with.
    placed: (Placed & { group: string })[] = [];
  starts.forEach((object, i) => {
    const entry = catalog.get(assetOf(object))!,
      leader = object.jitterWith === undefined ? undefined : starts.find((o) => o.name === object.jitterWith);
    if (
      object.jitterWith !== undefined &&
      (!leader || leader === object || leader.jitterWith !== undefined || object.jitterXYM)
    )
      throw new InputError(
        at(i) + '/jitterWith',
        'Name another object of the scene that draws its own offsets, and leave jitterXYM to it'
      );
    if (object.jitterYawMinRad !== undefined && !(object.jitterYawMinRad <= (object.jitterYawRad ?? 0)))
      throw new InputError(at(i) + '/jitterYawMinRad', 'Give a least turn no greater than jitterYawRad');
    const bounds = startBounds(object, entry, leader),
      // A sampled object stands over the surface by its origin, at the height its reset rests it: the bounds of an
      // object laid on its side reach below its shape. So do the turned bounds of an object a scene rolls or
      // pitches, which keeps its footprint and stands over the surface by its origin's height.
      [x0, y0] = sampled[i] ? object.positionM : bounds.min,
      [x1, y1] = sampled[i] ? object.positionM : bounds.max,
      z0 = sampled[i] || object.rollRad !== undefined || object.pitchRad !== undefined ? object.positionM[2] : bounds.min[2];
    const over = supports.some(
      ({ min, max, topM }) =>
        x0 >= min[0] - 1e-12 && x1 <= max[0] + 1e-12 && y0 >= min[1] - 1e-12 && y1 <= max[1] + 1e-12 && z0 >= topM - 1e-12
    );
    if (!over || object.positionM[2] > 2)
      throw new InputError(at(i) + '/positionM', 'The object and its jitter must fit above the tabletop or a fixed box');
    // A fixed marker touches nothing, so objects may start on it.
    if (entry.marker) return;
    const here = {
      ...bounds,
      fixed: entry.fixed === true,
      interior: startInterior(object, entry, leader),
      group: object.jitterWith ?? object.name,
    };
    // Bounds that overlap by more than a nanometer on every axis may intersect, unless one of the two objects
    // starts inside the other's interior.
    if (
      !sampled[i] &&
      placed.some(
        (other) =>
          other.group !== here.group &&
          [0, 1, 2].every((axis) => Math.min(here.max[axis], other.max[axis]) - Math.max(here.min[axis], other.min[axis]) > 1e-9) &&
          !inside(here, other) &&
          !inside(other, here)
      )
    )
      throw new InputError(
        at(i) + '/positionM',
        "Every object and its jitter must start apart from the others or inside a container's interiorM"
      );
    // A sampled object stays out of the others' checks, as its own bounds do not bind it.
    if (!sampled[i]) placed.push(here);
  });
}
