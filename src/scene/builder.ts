import type { Placement, Vec3, Workcell } from '../sim/contract';
import { checkStart, sceneGround, tableOf, type SceneGround } from '../sim/scene';
import { robotOf, type Task } from '../task/task';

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

export interface SandboxObject {
  name: string;
  positionM: Vec3;
  yawRad: number;
  rollRad?: number;
  pitchRad?: number;
  jitterWith?: string;
  joints?: Record<string, number>;
}

const round4 = (v: number) => Math.round(v * 1e4) / 1e4;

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

export function restingZ(
  entry: WorkcellObjectEntry,
  tableTopM: number,
  yawRad = 0,
  rollRad?: number,
  pitchRad?: number,
): number {
  const clearance = 0.0005;
  if (rollRad !== undefined || pitchRad !== undefined) {
    const { minZ } = objectFootprintOffsets(entry, yawRad, rollRad ?? 0, pitchRad ?? 0);
    return round4(Math.max(tableTopM + clearance, tableTopM - minZ + clearance));
  }
  return round4(tableTopM - entry.boundsM[0][2] + clearance);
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
  const margin = 0.015;
  const loX = tx0 - fp.minX + margin;
  const hiX = tx1 - fp.maxX - margin;
  const loY = ty0 - fp.minY + margin;
  const hiY = ty1 - fp.maxY - margin;
  const cx = loX <= hiX ? Math.min(hiX, Math.max(loX, x)) : (tx0 + tx1) / 2;
  const cy = loY <= hiY ? Math.min(hiY, Math.max(loY, y)) : (ty0 + ty1) / 2;
  return [round4(cx), round4(cy)];
}

export function toPlacement(obj: SandboxObject): Placement {
  const out: Placement = {
    name: obj.name,
    positionM: [round4(obj.positionM[0]), round4(obj.positionM[1]), round4(obj.positionM[2])],
  };
  if (Math.abs(obj.yawRad) > 1e-6) out.yawRad = round4(obj.yawRad);
  if (obj.rollRad !== undefined && Math.abs(obj.rollRad) > 1e-6) out.rollRad = round4(obj.rollRad);
  if (obj.pitchRad !== undefined && Math.abs(obj.pitchRad) > 1e-6) out.pitchRad = round4(obj.pitchRad);
  if (obj.jitterWith) out.jitterWith = obj.jitterWith;
  if (obj.joints && Object.keys(obj.joints).length > 0) {
    const clean: Record<string, number> = {};
    for (const [k, v] of Object.entries(obj.joints)) clean[k] = round4(v);
    out.joints = clean;
  }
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
    if (!catalog.has(p.name)) return { ok: false, error: `Unknown catalog object: ${p.name}` };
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

export function findFreeSpot(
  entry: WorkcellObjectEntry,
  existing: SandboxObject[],
  spec: Workcell,
  ground: SceneGround,
  preferredXY?: [number, number],
  yawRad = 0,
): SandboxObject | undefined {
  const { tableTopM, tableAreaM } = tableOf(ground);
  const [[tx0, ty0], [tx1, ty1]] = tableAreaM;
  const centerX = Math.min(tx1 - 0.14, Math.max(tx0 + 0.14, 0.54));
  const centerY = (ty0 + ty1) / 2;
  const baseX = preferredXY ? preferredXY[0] : centerX;
  const baseY = preferredXY ? preferredXY[1] : centerY;
  const z = restingZ(entry, tableTopM, yawRad);

  const tryAt = (x: number, y: number): SandboxObject | undefined => {
    const [cx, cy] = clampXYToTable(entry, x, y, ground, yawRad);
    const candidate: SandboxObject = { name: entry.name, positionM: [cx, cy, z], yawRad: round4(yawRad) };
    if (validateSandboxObjects([...existing, candidate], spec, ground).ok) return candidate;
    return undefined;
  };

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
    const entry = spec.objects.find((o) => o.name === obj.name);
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

export function placeInsideContainer(
  itemName: string,
  containerName: string,
  objects: SandboxObject[],
  spec: Workcell,
  ground: SceneGround,
): { ok: true; objects: SandboxObject[] } | { ok: false; error: string } {
  const itemEntry = spec.objects.find((o) => o.name === itemName);
  const containerEntry = spec.objects.find((o) => o.name === containerName);
  const containerObj = objects.find((o) => o.name === containerName);
  if (!itemEntry || !containerEntry || !containerObj || !containerEntry.interiorM) {
    return { ok: false, error: `Container "${containerName}" does not support interior placement` };
  }
  const hasItem = objects.some((o) => o.name === itemName);
  const baseObjects = hasItem
    ? objects
    : [...objects, { name: itemName, positionM: [0, 0, 0] as Vec3, yawRad: 0 }];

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
    const next = baseObjects.map((obj) =>
      obj.name === itemName
        ? {
            ...obj,
            positionM: [round4(cx + dx), round4(cy + dy), z] as Vec3,
            rollRad: undefined,
            pitchRad: undefined,
            jitterWith: undefined,
          }
        : obj,
    );
    if (validateSandboxObjects(next, spec, ground).ok) return { ok: true, objects: next };
  }

  // 2) For shallow containers where an item sticks slightly above the rim, verify horizontal fit and link via jitterWith.
  const itemSpanX = itemEntry.boundsM[1][0] - itemEntry.boundsM[0][0];
  const itemSpanY = itemEntry.boundsM[1][1] - itemEntry.boundsM[0][1];
  const intSpanX = high[0] - low[0];
  const intSpanY = high[1] - low[1];
  const fitsHorizontally =
    itemSpanX <= intSpanX + 1e-6 &&
    itemSpanY <= intSpanY + 1e-6 &&
    (containerEntry.interiorRadiusM === undefined ||
      Math.hypot(itemSpanX / 2, itemSpanY / 2) <= containerEntry.interiorRadiusM + 0.008);
  if (fitsHorizontally && !containerObj.jitterWith) {
    for (const [dx, dy] of offsets) {
      const candidateItem: SandboxObject = {
        ...baseObjects.find((o) => o.name === itemName)!,
        positionM: [round4(cx + dx), round4(cy + dy), z] as Vec3,
        rollRad: undefined,
        pitchRad: undefined,
        jitterWith: containerName,
      };
      const others = baseObjects.filter((o) => o.name !== itemName && o.name !== containerName);
      if (
        !validateSandboxObjects(
          [...others.map((o) => ({ ...o, jitterWith: undefined })), { ...candidateItem, jitterWith: undefined }],
          spec,
          ground,
        ).ok
      ) {
        continue;
      }
      const next = baseObjects.map((obj) => (obj.name === itemName ? candidateItem : obj));
      if (validateSandboxObjects(next, spec, ground).ok) return { ok: true, objects: next };
    }
  }
  return { ok: false, error: `"${itemName}" does not fit inside "${containerName}"` };
}

export function extractSandboxObjects(task: Task, seed: number): SandboxObject[] {
  const entry = Array.isArray(task.episodes) ? task.episodes.find((e) => e.seed === seed) : undefined;
  return task.scene.objects
    .map((o) => {
      const pose = entry?.poses?.[o.name];
      const positionM = pose?.positionM ?? o.positionM;
      if (!positionM) return undefined;
      return {
        name: o.name,
        positionM: [round4(positionM[0]), round4(positionM[1]), round4(positionM[2])] as Vec3,
        yawRad: round4(pose?.yawRad ?? o.yawRad ?? 0),
        ...(pose?.rollRad !== undefined
          ? { rollRad: round4(pose.rollRad) }
          : o.rollRad !== undefined
            ? { rollRad: round4(o.rollRad) }
            : {}),
        ...(pose?.pitchRad !== undefined
          ? { pitchRad: round4(pose.pitchRad) }
          : o.pitchRad !== undefined
            ? { pitchRad: round4(o.pitchRad) }
            : {}),
        ...(o.jitterWith ? { jitterWith: o.jitterWith } : {}),
        ...(pose?.joints ? { joints: { ...pose.joints } } : o.joints ? { joints: { ...o.joints } } : {}),
      } satisfies SandboxObject;
    })
    .filter((x): x is SandboxObject => x !== undefined);
}

export function buildSandboxTask(
  ground: SceneGround,
  objects: SandboxObject[],
  spec: Workcell,
  options?: { prompt?: string; horizonTicks?: number; id?: string },
): Task {
  const prompt = options?.prompt?.trim();
  const rawId = options?.id?.trim() || 'custom-scene';
  const id = rawId.replace(/[^a-zA-Z0-9_-]+/g, '-').replace(/^-+|-+$/g, '') || 'custom-scene';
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
