import { assetOf, catalogEntry, objectName, type Placement, type Vec3, type Workcell } from '../sim/contract';
import { checkStart, sceneGround, tableOf, type SceneGround } from '../sim/scene';
import { instantiate, robotOf, seedsOf, type Task } from '../task/task';

export const objectCategories = ['all', 'container', 'articulated', 'fixed', 'props'] as const;
export type ObjectCategory = (typeof objectCategories)[number];
export type WorkcellObjectEntry = Workcell['objects'][number];

export interface CatalogObjectSummary {
  name: string;
  category: Exclude<ObjectCategory, 'all'>;
  sizeM: Vec3;
  massKg: number;
  color: string;
  isContainer: boolean;
  isFixed: boolean;
  isMarker: boolean;
  joints: string[];
}

// An object the builder places: a catalog object under its own name, or with `asset` an instance of one under a name
// of the instance's own, which may draw in its own `color`.
export interface SandboxObject {
  name: string;
  asset?: string;
  color?: string;
  positionM: Vec3;
  yawRad: number;
  rollRad?: number;
  pitchRad?: number;
  jitterWith?: string;
  joints?: Record<string, number>;
}

const round4 = (v: number) => Math.round(v * 1e4) / 1e4;

export type BoundsXY = [[number, number], [number, number]];
// The tabletop that the two ROKAE-Wuji arms reach on the 0.84 x 1.24 m workstation table, as [low, high] XY corners.
export const DEFAULT_REACH_ZONE_M: BoundsXY = [[0.34, -0.42], [0.74, 0.42]];
// How far a placed footprint stays from the table's edge.
const tableMarginM = 0.015;

// The name of one more instance of a catalog object in a scene: the object's own name while no object of the scene
// has it, and then the name with the least number from 2 that leaves it free, as red_block_2. A name is at most 32
// characters, so a long catalog name gives way to the number.
export function nextInstanceName(asset: string, existing: readonly { name: string }[]): string {
  const taken = new Set(existing.map((o) => o.name));
  if (!taken.has(asset)) return asset;
  for (let k = 2; ; k++) {
    const suffix = `_${k}`,
      name = asset.slice(0, 32 - suffix.length) + suffix;
    if (!objectName.test(name)) throw new Error(`No instance name for ${asset}`);
    if (!taken.has(name)) return name;
  }
}
// How many objects of a scene are instances of each catalog object.
export function instanceCounts(objects: readonly { name: string; asset?: string }[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const obj of objects) counts.set(assetOf(obj), (counts.get(assetOf(obj)) ?? 0) + 1);
  return counts;
}
// The place of an object among the scene's instances of its catalog object, from 1, or nothing where it is the only
// one: what tells the instances apart where they are listed.
export function instanceOrdinal(
  obj: { name: string; asset?: string },
  objects: readonly { name: string; asset?: string }[],
): number | undefined {
  const same = objects.filter((o) => assetOf(o) === assetOf(obj));
  return same.length > 1 ? same.findIndex((o) => o.name === obj.name) + 1 : undefined;
}

export function categorizeObject(entry: WorkcellObjectEntry): Exclude<ObjectCategory, 'all'> {
  if (entry.interiorM) return 'container';
  if (entry.joints?.length) return 'articulated';
  if (entry.fixed || entry.marker) return 'fixed';
  return 'props';
}

export function objectSizeM(entry: WorkcellObjectEntry): Vec3 {
  const [low, high] = entry.boundsM;
  return [round4(high[0] - low[0]), round4(high[1] - low[1]), round4(high[2] - low[2])];
}

export function summarizeCatalogObject(entry: WorkcellObjectEntry): CatalogObjectSummary {
  return {
    name: entry.name,
    category: categorizeObject(entry),
    sizeM: objectSizeM(entry),
    massKg: round4(entry.massKg),
    color: entry.color,
    isContainer: Boolean(entry.interiorM),
    isFixed: Boolean(entry.fixed),
    isMarker: Boolean(entry.marker),
    joints: entry.joints?.map((j) => j.name) ?? [],
  };
}

export function listCatalogObjects(
  spec: Pick<Workcell, 'objects'>,
  options: { category?: ObjectCategory; search?: string } = {},
): CatalogObjectSummary[] {
  const category = options.category ?? 'all';
  const query = options.search?.trim().toLowerCase() ?? '';
  return spec.objects
    .map(summarizeCatalogObject)
    .filter((item) => {
      if (category !== 'all' && item.category !== category) return false;
      if (query && !item.name.toLowerCase().includes(query)) return false;
      return true;
    });
}

export function objectFootprintOffsets(
  entry: WorkcellObjectEntry,
  yawRad = 0,
  rollRad = 0,
  pitchRad = 0,
): { minX: number; maxX: number; minY: number; maxY: number; minZ: number; maxZ: number } {
  const [[x0, y0, z0], [x1, y1, z1]] = entry.boundsM;
  const c = Math.cos(yawRad);
  const s = Math.sin(yawRad);
  const cr = Math.cos(rollRad);
  const sr = Math.sin(rollRad);
  const cp = Math.cos(pitchRad);
  const sp = Math.sin(pitchRad);
  let minX = Infinity,
    maxX = -Infinity,
    minY = Infinity,
    maxY = -Infinity,
    minZ = Infinity,
    maxZ = -Infinity;
  for (const u of [x0, x1]) {
    for (const v of [y0, y1]) {
      for (const w of [z0, z1]) {
        const v1 = v * cr - w * sr;
        const w1 = v * sr + w * cr;
        const u1 = u * cp + w1 * sp;
        const x = u1 * c - v1 * s;
        const y = u1 * s + v1 * c;
        const z = w1 * cp - u * sp;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        if (z < minZ) minZ = z;
        if (z > maxZ) maxZ = z;
      }
    }
  }
  return { minX, maxX, minY, maxY, minZ, maxZ };
}

const hasTilt = (rollRad = 0, pitchRad = 0) => Math.abs(rollRad) > 1e-9 || Math.abs(pitchRad) > 1e-9;

export function restingZ(
  entry: WorkcellObjectEntry,
  tableTopM: number,
  yawRad = 0,
  rollRad?: number,
  pitchRad?: number,
): number {
  const clearance = 0.0005;
  const minZ = hasTilt(rollRad, pitchRad)
    ? objectFootprintOffsets(entry, yawRad, rollRad, pitchRad).minZ
    : entry.boundsM[0][2];
  return round4(tableTopM - minZ + clearance);
}

export function clampXYToTable(
  entry: WorkcellObjectEntry,
  x: number,
  y: number,
  ground: SceneGround,
  yawRad = 0,
  rollRad?: number,
  pitchRad?: number,
): [number, number] {
  const { tableAreaM } = tableOf(ground);
  const [[tx0, ty0], [tx1, ty1]] = tableAreaM;
  const fp = objectFootprintOffsets(entry, yawRad, rollRad ?? 0, pitchRad ?? 0);
  const margin = tableMarginM;
  const loX = tx0 - fp.minX + margin;
  const hiX = tx1 - fp.maxX - margin;
  const loY = ty0 - fp.minY + margin;
  const hiY = ty1 - fp.maxY - margin;
  const cx = loX <= hiX ? Math.min(hiX, Math.max(loX, x)) : (tx0 + tx1) / 2;
  const cy = loY <= hiY ? Math.min(hiY, Math.max(loY, y)) : (ty0 + ty1) / 2;
  return [round4(cx), round4(cy)];
}

// The part of the table that the arms reach. A table that the default zone misses offers all of its inset area.
export function reachZoneOf(ground: SceneGround): BoundsXY {
  const { tableAreaM } = tableOf(ground);
  // Rounds inward to the 0.1 mm grid of placed positions, so that a position clamped to an edge is within the zone.
  const inset = [0, 1].map((axis) => {
    const low = Math.ceil((tableAreaM[0][axis] + tableMarginM) * 1e4 - 1e-6) / 1e4;
    const high = Math.floor((tableAreaM[1][axis] - tableMarginM) * 1e4 + 1e-6) / 1e4;
    const middle = round4((tableAreaM[0][axis] + tableAreaM[1][axis]) / 2);
    return low <= high ? [low, high] : [middle, middle];
  });
  const shared = inset.map(([low, high], axis) => [
    Math.max(low, DEFAULT_REACH_ZONE_M[0][axis]),
    Math.min(high, DEFAULT_REACH_ZONE_M[1][axis]),
  ]);
  const [x, y] = shared.every(([low, high]) => low < high) ? shared : inset;
  return [[x[0], y[0]], [x[1], y[1]]];
}

export function isWithinReachZone(
  positionM: readonly [number, number, ...number[]],
  ground: SceneGround,
): boolean {
  const [low, high] = reachZoneOf(ground);
  return [0, 1].every((axis) => positionM[axis] >= low[axis] - 1e-9 && positionM[axis] <= high[axis] + 1e-9);
}

// The nearest point whose whole footprint is in the reach zone, or on an axis where the footprint is too long, whose
// center is. The table's own limits come last: a footprint never hangs over the edge.
export function clampXYToReachZone(
  entry: WorkcellObjectEntry,
  x: number,
  y: number,
  ground: SceneGround,
  yawRad = 0,
  rollRad?: number,
  pitchRad?: number,
): [number, number] {
  const [zoneLow, zoneHigh] = reachZoneOf(ground);
  const fp = objectFootprintOffsets(entry, yawRad, rollRad ?? 0, pitchRad ?? 0);
  const clampAxis = (v: number, axis: 0 | 1, min: number, max: number) => {
    let low = Math.max(zoneLow[axis], zoneLow[axis] - min);
    let high = Math.min(zoneHigh[axis], zoneHigh[axis] - max);
    if (low > high) [low, high] = [zoneLow[axis], zoneHigh[axis]];
    return Math.min(high, Math.max(low, v));
  };
  return clampXYToTable(
    entry, clampAxis(x, 0, fp.minX, fp.maxX), clampAxis(y, 1, fp.minY, fp.maxY), ground, yawRad, rollRad, pitchRad,
  );
}

export function toPlacement(obj: SandboxObject): Placement {
  const out: Placement = {
    name: obj.name,
    ...(obj.asset !== undefined && obj.asset !== obj.name && { asset: obj.asset }),
    ...(obj.color !== undefined && { color: obj.color }),
    positionM: [...obj.positionM],
  };
  for (const key of ['yawRad', 'rollRad', 'pitchRad'] as const) {
    const angle = obj[key];
    if (angle !== undefined && Math.abs(angle) > 1e-9) out[key] = angle;
  }
  if (obj.jitterWith) out.jitterWith = obj.jitterWith;
  if (obj.joints && Object.keys(obj.joints).length) out.joints = { ...obj.joints };
  return out;
}

export function validateSandboxObjects(
  objects: SandboxObject[],
  spec: Workcell,
  ground: SceneGround,
): { ok: true } | { ok: false; error: string } {
  const names = new Set<string>();
  for (const obj of objects) {
    if (names.has(obj.name)) return { ok: false, error: `Duplicate object: ${obj.name}` };
    names.add(obj.name);
  }
  const catalog = new Map(spec.objects.map((o) => [o.name, o]));
  const placements = objects.map(toPlacement);
  for (const p of placements) {
    if (!objectName.test(p.name)) return { ok: false, error: `Invalid object name: ${p.name}` };
    if (!catalog.has(assetOf(p))) return { ok: false, error: `Unknown catalog object: ${assetOf(p)}` };
  }
  try {
    checkStart(
      placements,
      placements.map(() => false),
      catalog,
      ground,
      (i) => `/scene/objects/${i}`,
    );
    return { ok: true };
  } catch (error) {
    return { ok: false, error: error instanceof Error ? error.message : String(error) };
  }
}

// As in seededStart, turn followers about the original leader before translating the group.
function transformGroup(objects: SandboxObject[], origin: SandboxObject, next: SandboxObject): SandboxObject[] {
  const [lx, ly, lz] = origin.positionM;
  const dx = next.positionM[0] - lx;
  const dy = next.positionM[1] - ly;
  const dz = next.positionM[2] - lz;
  const turn = next.yawRad - origin.yawRad;
  const c = Math.cos(turn), s = Math.sin(turn);
  return objects.map((obj) => {
    if (obj === origin) return next;
    if (obj.jitterWith !== origin.name) return obj;
    const [x, y, z] = obj.positionM;
    const rx = turn === 0 ? x : lx + (x - lx) * c - (y - ly) * s;
    const ry = turn === 0 ? y : ly + (x - lx) * s + (y - ly) * c;
    return { ...obj, positionM: [rx + dx, ry + dy, z + dz], yawRad: obj.yawRad + turn };
  });
}

export function moveSandboxObject(
  objects: SandboxObject[],
  name: string,
  rawXY: [number, number],
  spec: Workcell,
  ground: SceneGround,
  options?: { yawRad?: number; detachFromGroup?: boolean },
) {
  const obj = objects.find((o) => o.name === name);
  const entry = obj && catalogEntry(spec, obj);
  if (!obj || !entry) return undefined;
  const yawRad = options?.yawRad ?? obj.yawRad;
  const [x, y] = clampXYToTable(entry, rawXY[0], rawXY[1], ground, yawRad, obj.rollRad, obj.pitchRad);
  // XY and world yaw leave support height unchanged. Only re-seat an upright, neutral follower on removal.
  const moved: SandboxObject = { ...obj, positionM: [x, y, obj.positionM[2]], yawRad };
  if (options?.detachFromGroup && obj.jitterWith !== undefined) {
    delete moved.jitterWith;
    if (!hasTilt(obj.rollRad, obj.pitchRad) && Object.values(obj.joints ?? {}).every((v) => v === 0)) {
      moved.positionM[2] = restingZ(entry, tableOf(ground).tableTopM);
    }
  }
  return { objects: transformGroup(objects, obj, moved), moved };
}

export function rotateSandboxObject(
  objects: SandboxObject[],
  name: string,
  nextYaw: number,
  spec: Workcell,
  ground: SceneGround,
  options?: { clampXY?: boolean },
) {
  const obj = objects.find((o) => o.name === name);
  const entry = obj && catalogEntry(spec, obj);
  if (!obj || !entry) return undefined;
  const rotated = { ...obj, yawRad: nextYaw };
  if (options?.clampXY) {
    const [x, y, z] = obj.positionM;
    const [[x0, y0], [x1, y1]] = tableOf(ground).tableAreaM;
    const fp = objectFootprintOffsets(entry, nextYaw, obj.rollRad, obj.pitchRad);
    if (x + fp.minX < x0 || x + fp.maxX > x1 || y + fp.minY < y0 || y + fp.maxY > y1) {
      rotated.positionM = [...clampXYToTable(entry, x, y, ground, nextYaw, obj.rollRad, obj.pitchRad), z];
    }
  }
  return { objects: transformGroup(objects, obj, rotated), rotated };
}

// Where a search may put an object: anywhere on the table, or only where the arms reach.
export type PlacementBounds = 'table' | 'reach';

export function findFreeSpotForExisting(
  objects: SandboxObject[],
  name: string,
  preferredXY: [number, number],
  spec: Workcell,
  ground: SceneGround,
  yawRad?: number,
  options: { bounds?: PlacementBounds } = {},
): SandboxObject[] | undefined {
  const obj = objects.find((o) => o.name === name);
  const entry = obj && catalogEntry(spec, obj);
  if (!obj || !entry) return undefined;
  const reach = options.bounds === 'reach';
  return searchWithin(preferredXY, ground, options.bounds, (x, y) => {
    const xy: [number, number] = reach
      ? clampXYToReachZone(entry, x, y, ground, yawRad ?? obj.yawRad, obj.rollRad, obj.pitchRad)
      : [x, y];
    const next = moveSandboxObject(objects, name, xy, spec, ground, { yawRad, detachFromGroup: true });
    if (reach && next && !isWithinReachZone(next.moved.positionM, ground)) return undefined;
    return next && validateSandboxObjects(next.objects, spec, ground).ok ? next.objects : undefined;
  });
}

// A free spot for one more object of the catalog entry, nearest the preferred point. `instance` names the object and
// gives its color where it is not the catalog object under its own name, and `bounds` limits where the spot may be.
export function findFreeSpot(
  entry: WorkcellObjectEntry,
  existing: SandboxObject[],
  spec: Workcell,
  ground: SceneGround,
  preferredXY?: [number, number],
  yawRad = 0,
  instance: { name?: string; color?: string; bounds?: PlacementBounds } = {},
): SandboxObject | undefined {
  const name = instance.name ?? entry.name;
  const identity = {
    name,
    ...(name !== entry.name && { asset: entry.name }),
    ...(instance.color !== undefined && { color: instance.color }),
  };
  const { tableTopM, tableAreaM } = tableOf(ground);
  const [[tx0, ty0], [tx1, ty1]] = tableAreaM;
  const centerX = Math.min(tx1 - 0.14, Math.max(tx0 + 0.14, 0.54));
  const centerY = (ty0 + ty1) / 2;
  const z = restingZ(entry, tableTopM, yawRad);

  const reach = instance.bounds === 'reach';
  const clamp = reach ? clampXYToReachZone : clampXYToTable;
  return searchWithin(preferredXY ?? [centerX, centerY], ground, instance.bounds, (x, y) => {
    const [cx, cy] = clamp(entry, x, y, ground, yawRad);
    if (reach && !isWithinReachZone([cx, cy], ground)) return undefined;
    const candidate: SandboxObject = { ...identity, positionM: [cx, cy, z], yawRad: round4(yawRad) };
    if (validateSandboxObjects([...existing, candidate], spec, ground).ok) return candidate;
    return undefined;
  });
}

// A spiral around a corner of the reach zone ends short of the far corner, so a search of the zone that finds nothing
// near the preferred point runs again from the zone's center.
function searchWithin<T>(
  preferredXY: [number, number],
  ground: SceneGround,
  bounds: PlacementBounds | undefined,
  tryAt: (x: number, y: number) => T | undefined,
): T | undefined {
  const found = searchSpiral(preferredXY, tryAt);
  if (found || bounds !== 'reach') return found;
  const [[x0, y0], [x1, y1]] = reachZoneOf(ground);
  return searchSpiral([(x0 + x1) / 2, (y0 + y1) / 2], tryAt);
}

function searchSpiral<T>([baseX, baseY]: [number, number], tryAt: (x: number, y: number) => T | undefined): T | undefined {
  const direct = tryAt(baseX, baseY);
  if (direct) return direct;

  // Concentric spiral search around the preferred spot so dropped items land close to the cursor.
  for (let radius = 0.04; radius <= 0.55; radius += 0.045) {
    const steps = Math.max(8, Math.round((2 * Math.PI * radius) / 0.06));
    for (let i = 0; i < steps; i++) {
      const angle = (i / steps) * Math.PI * 2;
      const found = tryAt(baseX + Math.cos(angle) * radius, baseY + Math.sin(angle) * radius);
      if (found) return found;
    }
  }
  return undefined;
}

// Find a container already on the table whose horizontal footprint contains (x, y).
export function findContainerUnder(
  itemName: string,
  x: number,
  y: number,
  objects: SandboxObject[],
  spec: Pick<Workcell, 'objects'>,
): string | undefined {
  let best: { name: string; dist: number } | undefined;
  for (const obj of objects) {
    if (obj.name === itemName) continue;
    const entry = catalogEntry(spec, obj);
    if (!entry?.interiorM) continue;
    const dx = x - obj.positionM[0];
    const dy = y - obj.positionM[1];
    const c = Math.cos(-obj.yawRad);
    const s = Math.sin(-obj.yawRad);
    const lx = dx * c - dy * s;
    const ly = dx * s + dy * c;
    const [low, high] = entry.boundsM;
    const margin = 0.015;
    if (lx >= low[0] - margin && lx <= high[0] + margin && ly >= low[1] - margin && ly <= high[1] + margin) {
      const dist = Math.hypot(dx, dy);
      if (!best || dist < best.dist) best = { name: obj.name, dist };
    }
  }
  return best?.name;
}

// Puts an object of the scene, or one more, inside a container of the scene, both by their names there. An item the
// scene does not hold yet is the catalog object of its name, or with `instance` an instance of that asset.
export function placeInsideContainer(
  itemName: string,
  containerName: string,
  objects: SandboxObject[],
  spec: Workcell,
  ground: SceneGround,
  instance: { asset?: string; color?: string } = {},
): { ok: true; objects: SandboxObject[] } | { ok: false; error: string } {
  const existing = objects.find((o) => o.name === itemName);
  const item: SandboxObject = existing ?? {
    name: itemName,
    ...(instance.asset !== undefined && instance.asset !== itemName && { asset: instance.asset }),
    ...(instance.color !== undefined && { color: instance.color }),
    positionM: [0, 0, 0],
    yawRad: 0,
  };
  const itemEntry = catalogEntry(spec, item);
  const containerObj = objects.find((o) => o.name === containerName);
  const containerEntry = containerObj && catalogEntry(spec, containerObj);
  if (!itemEntry || !containerEntry || !containerObj || !containerEntry.interiorM) {
    return { ok: false, error: `Container "${containerName}" does not support interior placement` };
  }
  const baseObjects = existing ? objects : [...objects, item];

  const [low, high] = containerEntry.interiorM;
  const u = (low[0] + high[0]) / 2;
  const v = (low[1] + high[1]) / 2;
  const c = Math.cos(containerObj.yawRad);
  const s = Math.sin(containerObj.yawRad);
  const cx = containerObj.positionM[0] + u * c - v * s;
  const cy = containerObj.positionM[1] + u * s + v * c;
  const z = round4(containerObj.positionM[2] + low[2] - itemEntry.boundsM[0][2] + 0.0005);

  const offsets: [number, number][] = [
    [0, 0],
    [0.025, 0],
    [-0.025, 0],
    [0, 0.025],
    [0, -0.025],
    [0.04, 0.04],
    [-0.04, -0.04],
    [0.04, -0.04],
    [-0.04, 0.04],
  ];

  // 1) Try strict interior containment first (no jitterWith needed).
  for (const [dx, dy] of offsets) {
    const next = transformGroup(baseObjects, item, {
      ...item,
      positionM: [round4(cx + dx), round4(cy + dy), z],
      rollRad: undefined,
      pitchRad: undefined,
      jitterWith: undefined,
    });
    if (validateSandboxObjects(next, spec, ground).ok) return { ok: true, objects: next };
  }

  // 2) For shallow containers where an item sticks slightly above the rim, verify horizontal fit and link via jitterWith.
  const fp = objectFootprintOffsets(itemEntry, item.yawRad);
  const itemSpanX = fp.maxX - fp.minX;
  const itemSpanY = fp.maxY - fp.minY;
  const intSpanX = high[0] - low[0];
  const intSpanY = high[1] - low[1];
  const fitsHorizontally =
    itemSpanX <= intSpanX + 1e-6 &&
    itemSpanY <= intSpanY + 1e-6 &&
    (containerEntry.interiorRadiusM === undefined ||
      Math.hypot(itemSpanX / 2, itemSpanY / 2) <= containerEntry.interiorRadiusM + 0.008);
  if (fitsHorizontally && !containerObj.jitterWith) {
    const others = baseObjects
      .filter((o) => o.name !== itemName && o.name !== containerName)
      .map((o) => (o.jitterWith === containerName ? { ...o, jitterWith: undefined } : o));
    for (const [dx, dy] of offsets) {
      const candidateItem: SandboxObject = {
        ...item,
        positionM: [round4(cx + dx), round4(cy + dy), z] as Vec3,
        rollRad: undefined,
        pitchRad: undefined,
        jitterWith: containerName,
      };
      if (!validateSandboxObjects([...others, { ...candidateItem, jitterWith: undefined }], spec, ground).ok) continue;
      const next = baseObjects.map((obj) => (obj.name === itemName ? candidateItem : obj));
      if (validateSandboxObjects(next, spec, ground).ok) return { ok: true, objects: next };
    }
  }
  return { ok: false, error: `"${itemName}" does not fit inside "${containerName}"` };
}

export function extractSandboxObjects(task: Task, seed: number): SandboxObject[] {
  const seeded = seedsOf(task).includes(seed);
  const objects = seeded ? instantiate(task, seed).scene.objects : task.scene.objects;
  const poses = !seeded && Array.isArray(task.episodes) ? task.episodes.find((e) => e.seed === seed)?.poses : undefined;
  return objects.flatMap((obj): SandboxObject[] => {
    const pose = poses?.[obj.name] ?? obj;
    if (!pose.positionM) return [];
    const joints = pose.joints ?? obj.joints;
    return [
      {
        name: obj.name,
        ...(obj.asset !== undefined && obj.asset !== obj.name && { asset: obj.asset }),
        ...(obj.color !== undefined && { color: obj.color }),
        positionM: [...pose.positionM],
        yawRad: pose.yawRad ?? 0,
        ...(pose.rollRad !== undefined && { rollRad: pose.rollRad }),
        ...(pose.pitchRad !== undefined && { pitchRad: pose.pitchRad }),
        ...(obj.jitterWith && { jitterWith: obj.jitterWith }),
        ...(joints && { joints: { ...joints } }),
      },
    ];
  });
}

// A task id that task.schema.json accepts, from whatever the operator or an agent typed.
function sandboxTaskId(raw: string | undefined): string {
  const id = (raw ?? '')
    .replace(/[^a-zA-Z0-9_-]+/g, '-')
    .replace(/^[^a-zA-Z0-9]+/, '')
    .slice(0, 64)
    .replace(/-+$/, '');
  return id || 'custom-scene';
}
// As much of a prompt as a task may carry: 4096 UTF-8 bytes, which is also within the schema's 4096 characters. A
// character is kept whole or left out.
function sandboxPrompt(raw: string | undefined): string {
  const prompt = raw?.trim() ?? '';
  return prompt.slice(0, new TextEncoder().encodeInto(prompt, new Uint8Array(4096)).read).trimEnd();
}

export function buildSandboxTask(
  ground: SceneGround,
  objects: SandboxObject[],
  spec: Workcell,
  options?: { prompt?: string; horizonTicks?: number; id?: string },
): Task {
  const prompt = sandboxPrompt(options?.prompt);
  const id = sandboxTaskId(options?.id);
  return {
    schemaVersion: 1,
    id,
    robot: robotOf(spec),
    scene: {
      ...sceneGround(ground),
      objects: objects.map(toPlacement),
    },
    ...(prompt ? { prompt } : {}),
    episodes: { seeds: [0] },
    horizonTicks: options?.horizonTicks ?? 18000,
  };
}
