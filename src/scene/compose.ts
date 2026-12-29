import { assetOf, catalogEntry, type Workcell } from '../sim/contract';
import { tableOf, type SceneGround } from '../sim/scene';
import type { Task } from '../task/task';
import {
  buildSandboxTask,
  clampXYToReachZone,
  findFreeSpot,
  findFreeSpotForExisting,
  isWithinReachZone,
  listCatalogObjects,
  nextInstanceName,
  objectCategories,
  placeInsideContainer,
  reachZoneOf,
  restingZ,
  validateSandboxObjects,
  type ObjectCategory,
  type SandboxObject,
} from './builder';

import { readOpenAiChatStream, type AgentToolCall, type AgentTurnOutput } from '../vlm/stream';
export { readOpenAiChatStream };
export type SceneToolCall = AgentToolCall;
export type SceneTurnOutput = AgentTurnOutput;

export interface SceneChatMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string | null;
  tool_calls?: {
    id: string;
    type: 'function';
    function: { name: string; arguments: string };
  }[];
  tool_call_id?: string;
}

export type SceneAgentEvent =
  | { type: 'start'; model?: string }
  | { type: 'turn'; turn: number }
  | { type: 'reasoning'; delta: string }
  | { type: 'text'; delta: string }
  | { type: 'tool_call'; name: string; summary: string }
  | { type: 'tool_result'; name: string; summary: string; ok: boolean }
  | { type: 'scene_update'; objects: SandboxObject[]; id: string; prompt?: string; notes?: string }
  | { type: 'done'; elapsedMs: number; turns: number; objects: SandboxObject[]; id: string; prompt?: string; notes?: string };

export interface SceneComposePlacement {
  name: string;
  x?: number;
  y?: number;
  yawDeg?: number;
  inside?: string;
  joints?: Record<string, number>;
}

export interface SceneComposePlan {
  id?: string;
  prompt?: string;
  notes?: string;
  placements: SceneComposePlacement[];
}

export interface SceneComposeRequest {
  instruction: string;
  selectedAssets?: string[];
  currentObjects?: SandboxObject[];
  spec: Workcell;
  ground: SceneGround;
  id?: string;
  horizonTicks?: number;
  model?: string;
}

export interface SceneComposeResult {
  objects: SandboxObject[];
  task: Task;
  prompt?: string;
  notes?: string;
  repaired: string[];
  skipped: { name: string; reason: string }[];
  turns?: number;
  elapsedMs?: number;
}

export const sceneAgentTools = [
  {
    type: 'function' as const,
    function: {
      name: 'search_catalog',
      description:
        'Search the station object catalog by keyword and/or structural category (container, articulated, fixed, props). Returns exact catalog names, dimensions in mm, and container/joint flags.',
      parameters: {
        type: 'object',
        properties: {
          query: { type: 'string', description: 'Optional substring to match object names (e.g. "apple", "bowl", "cup", "block")' },
          category: { type: 'string', enum: [...objectCategories], description: 'Optional structural category filter' },
          limit: { type: 'number', description: 'Maximum results to return (default 30, max 60)' },
        },
      },
    },
  },
  {
    type: 'function' as const,
    function: {
      name: 'get_scene',
      description: 'Inspect the objects currently placed on the tabletop, their coordinates and yaw, the table bounds (tableAreaM), and the robot reach zone (reachZoneM) that every placement must stay inside.',
      parameters: { type: 'object', properties: {} },
    },
  },
  {
    type: 'function' as const,
    function: {
      name: 'set_scene',
      description:
        'Replace the tabletop layout with a validated list of object placements, set the task id and manipulation prompt, and immediately update the live 3D scene. Repeat a catalog name to place several instances of it: the first keeps the catalog name and the others are named NAME_2, NAME_3, ... in order. Every placement must be inside reachZoneM: coordinates outside it are moved into it. Automatically repairs minor overlaps and reports the placed instance names and any skipped items.',
      parameters: {
        type: 'object',
        required: ['placements'],
        properties: {
          id: { type: 'string', description: 'Short kebab-case task identifier (e.g. "fruit-sorting", "stack-three")' },
          prompt: { type: 'string', description: 'Clear manipulation task instruction for the robot matching the user language' },
          notes: { type: 'string', description: 'Brief 1-sentence layout rationale' },
          placements: {
            type: 'array',
            items: {
              type: 'object',
              required: ['name'],
              properties: {
                name: { type: 'string', description: 'Exact catalog object name. Repeat it in another placement for another instance' },
                x: { type: 'number', description: 'Table X in meters, inside the x range of reachZoneM' },
                y: { type: 'number', description: 'Table Y in meters (+Y robot left, -Y robot right), inside the y range of reachZoneM' },
                yawDeg: { type: 'number', description: 'Yaw rotation around Z in degrees' },
                inside: { type: 'string', description: 'Exact name of a container already in placements to place this item inside: its catalog name, or NAME_2, NAME_3, ... for a later instance' },
              },
            },
          },
        },
      },
    },
  },
  {
    type: 'function' as const,
    function: {
      name: 'place_object',
      description:
        'Add or move a single object on the table or inside an existing container without clearing other objects. The placement must be inside reachZoneM: coordinates outside it are moved into it and reported as `adjusted`. The name of an object on the table moves it. A catalog name that is not on the table adds it, and with `another` it adds one more instance, named NAME_2, NAME_3, ...',
      parameters: {
        type: 'object',
        required: ['name'],
        properties: {
          name: { type: 'string', description: 'Exact catalog object name, or the name of an instance on the table' },
          another: { type: 'boolean', description: 'Add one more instance of the catalog object even if one is on the table' },
          x: { type: 'number', description: 'Optional table X in meters, inside the x range of reachZoneM' },
          y: { type: 'number', description: 'Optional table Y in meters, inside the y range of reachZoneM' },
          yawDeg: { type: 'number', description: 'Optional yaw in degrees' },
          inside: { type: 'string', description: 'Optional container name already on the table' },
        },
      },
    },
  },
  {
    type: 'function' as const,
    function: {
      name: 'remove_object',
      description: 'Remove a single object from the tabletop.',
      parameters: {
        type: 'object',
        required: ['name'],
        properties: {
          name: { type: 'string', description: 'Exact object name to remove' },
        },
      },
    },
  },
];

const INLINE_CATALOG_LIMIT = 40;

export function buildSceneComposeMessages(req: SceneComposeRequest): SceneChatMessage[] {
  const { tableTopM, tableAreaM } = tableOf(req.ground);
  const [[tx0, ty0], [tx1, ty1]] = tableAreaM;
  const reachZoneM = reachZoneOf(req.ground);
  const [[rx0, ry0], [rx1, ry1]] = reachZoneM;
  const catalog = listCatalogObjects(req.spec);
  const selectedSet = new Set(req.selectedAssets ?? []);

  const formatEntry = (item: ReturnType<typeof listCatalogObjects>[number]) => {
    const dims = item.sizeM.map((v) => Math.round(v * 1000)).join('x');
    const tags = [
      item.isContainer ? 'container' : '',
      item.joints.length ? `joints:[${item.joints.join(',')}]` : '',
      item.isFixed ? 'fixed' : '',
      item.isMarker ? 'marker' : '',
    ]
      .filter(Boolean)
      .join(', ');
    return `- ${item.name} (${dims} mm${tags ? `, ${tags}` : ''})`;
  };

  const currentLines = (req.currentObjects ?? []).map((obj) => {
    const yawDeg = Math.round((obj.yawRad * 180) / Math.PI);
    return `- ${obj.name}${assetOf(obj) === obj.name ? '' : ` (instance of ${assetOf(obj)})`}: x=${obj.positionM[0].toFixed(3)}, y=${obj.positionM[1].toFixed(3)}, yawDeg=${yawDeg}${
      obj.jitterWith ? `, inside=${obj.jitterWith}` : ''
    }`;
  });

  const system = [
    'You are the Ymir Scene Builder Agent for a dual-arm tabletop manipulation simulator.',
    'Coordinate frame: robot stands at x=0 facing +X. +Y is robot left, -Y is robot right, +Z is up.',
    `Table bounds (meters): x in [${tx0.toFixed(3)}, ${tx1.toFixed(3)}], y in [${ty0.toFixed(3)}, ${ty1.toFixed(3)}], surface top z=${tableTopM.toFixed(3)}.`,
    `Robot reach zone reachZoneM=${JSON.stringify(reachZoneM)} (meters): x in [${rx0}, ${rx1}], y in [${ry0}, ${ry1}]. All placements must remain inside reachZoneM, even where the table is larger. Positions outside it are moved into it.`,
    'Leave at least 4 cm separation between outer edges unless placing an item inside a container.',
    'Workflow:',
    '1. If you need assets not already listed below, call `search_catalog` to discover exact catalog object names and sizes.',
    '2. Call `set_scene` (for a new layout) or `place_object`/`remove_object` (for incremental edits) to build and validate the scene live.',
    '3. Always provide a concise kebab-case `id` and a clear manipulation `prompt` (matching the user language) in `set_scene`.',
    '4. Use ONLY exact catalog names. Never invent names. If `selectedAssets` are provided, include all of them unless the user asks otherwise.',
    '   To place several of one object (e.g. three red blocks), repeat its catalog name in `placements`, once per instance. The instances are named NAME, NAME_2, NAME_3, ... in order.',
    '5. When `set_scene` succeeds with no issues, reply briefly in 1 sentence summarizing the scene.',
  ].join('\n');

  const userParts = [
    `User request: ${req.instruction.trim() || 'Arrange the selected objects into a clean manipulation scene.'}`,
  ];
  if (selectedSet.size > 0) {
    const picked = catalog.filter((item) => selectedSet.has(item.name));
    userParts.push(`User-selected assets to arrange (${picked.length}):\n${picked.map(formatEntry).join('\n')}`);
  } else if (catalog.length <= INLINE_CATALOG_LIMIT) {
    userParts.push(`Available catalog objects (${catalog.length}):\n${catalog.map(formatEntry).join('\n')}`);
  } else {
    const byCat = catalog.reduce<Record<string, number>>((acc, item) => {
      acc[item.category] = (acc[item.category] ?? 0) + 1;
      return acc;
    }, {});
    const summary = Object.entries(byCat)
      .map(([k, v]) => `${k}: ${v}`)
      .join(', ');
    userParts.push(
      `Catalog has ${catalog.length} objects (${summary}). Use search_catalog(query, category) to find exact names before calling set_scene.`,
    );
  }
  if (currentLines.length > 0) {
    userParts.push(`Current objects on table:\n${currentLines.join('\n')}`);
  }

  return [
    { role: 'system', content: system },
    { role: 'user', content: userParts.join('\n\n') },
  ];
}

export function parseSceneComposePlan(raw: string): SceneComposePlan {
  const trimmed = raw.trim();
  const fenced = /```(?:json)?\s*([\s\S]*?)```/i.exec(trimmed)?.[1]?.trim();
  let jsonText = fenced ?? trimmed;
  if (!jsonText.startsWith('{')) {
    const start = jsonText.indexOf('{');
    const end = jsonText.lastIndexOf('}');
    if (start >= 0 && end > start) jsonText = jsonText.slice(start, end + 1);
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(jsonText);
  } catch {
    throw new Error('Model response did not contain valid JSON');
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('Expected a JSON object from scene composer');
  }
  const obj = parsed as Record<string, unknown>;
  if (!Array.isArray(obj.placements)) {
    throw new Error('Scene composer response is missing "placements" array');
  }
  return normalizePlanObject(obj);
}

function normalizePlanObject(obj: Record<string, unknown>): SceneComposePlan {
  const placements: SceneComposePlacement[] = [];
  if (Array.isArray(obj.placements)) {
    for (const rawItem of obj.placements) {
      if (!rawItem || typeof rawItem !== 'object' || Array.isArray(rawItem)) continue;
      const item = rawItem as Record<string, unknown>;
      if (typeof item.name !== 'string' || !item.name.trim()) continue;
      const entry: SceneComposePlacement = { name: item.name.trim() };
      if (typeof item.x === 'number' && Number.isFinite(item.x)) entry.x = item.x;
      if (typeof item.y === 'number' && Number.isFinite(item.y)) entry.y = item.y;
      if (typeof item.yawDeg === 'number' && Number.isFinite(item.yawDeg)) entry.yawDeg = item.yawDeg;
      if (typeof item.inside === 'string' && item.inside.trim()) entry.inside = item.inside.trim();
      if (item.joints && typeof item.joints === 'object' && !Array.isArray(item.joints)) {
        const joints: Record<string, number> = {};
        for (const [k, v] of Object.entries(item.joints)) {
          if (typeof v === 'number' && Number.isFinite(v)) joints[k] = v;
        }
        if (Object.keys(joints).length > 0) entry.joints = joints;
      }
      placements.push(entry);
    }
  }
  return {
    ...(typeof obj.id === 'string' && obj.id.trim() && { id: obj.id.trim() }),
    ...(typeof obj.prompt === 'string' && obj.prompt.trim() && { prompt: obj.prompt.trim() }),
    ...(typeof obj.notes === 'string' && obj.notes.trim() && { notes: obj.notes.trim() }),
    placements,
  };
}

// The scene a plan states, placement by placement. A placement names a catalog object, and each further placement of
// the same catalog object is one more instance of it under a name of its own. A placement that names an instance of
// the current scene, as `get_scene` lists them, keeps that instance's name and asset.
export function materializeScenePlan(plan: SceneComposePlan, req: SceneComposeRequest): SceneComposeResult {
  const { tableTopM } = tableOf(req.ground);
  const catalogByName = new Map(req.spec.objects.map((o) => [o.name, o]));
  const repaired: string[] = [];
  const skipped: { name: string; reason: string }[] = [];

  const ordered = [
    ...plan.placements.filter((p) => !p.inside),
    ...plan.placements.filter((p) => Boolean(p.inside)),
  ];

  let objects: SandboxObject[] = [];
  for (const item of ordered) {
    const current = catalogByName.has(item.name) ? undefined : req.currentObjects?.find((o) => o.name === item.name);
    const asset = current ? assetOf(current) : item.name;
    const entry = catalogByName.get(asset);
    if (!entry) {
      skipped.push({ name: item.name, reason: 'unknown catalog object' });
      continue;
    }
    // An instance of the current scene keeps its name while it is free. Any other placement takes the next one.
    const kept = current !== undefined && !objects.some((o) => o.name === current.name);
    const name = kept ? current.name : nextInstanceName(asset, objects);
    const instance = { name, ...(kept && current.color !== undefined && { color: current.color }) };

    const yawRad = item.yawDeg !== undefined ? (item.yawDeg * Math.PI) / 180 : 0;
    const validJoints =
      item.joints && entry.joints
        ? Object.fromEntries(
            Object.entries(item.joints)
              .map(([k, v]) => {
                const j = entry.joints!.find((def) => def.name === k);
                if (!j) return undefined;
                return [k, Math.min(j.range[1], Math.max(j.range[0], v))] as const;
              })
              .filter((x): x is readonly [string, number] => x !== undefined),
          )
        : undefined;

    if (item.inside && objects.some((o) => o.name === item.inside)) {
      const placedIn = placeInsideContainer(name, item.inside, objects, req.spec, req.ground, { asset, color: instance.color });
      if (placedIn.ok) {
        objects = placedIn.objects.map((o) =>
          o.name === name && validJoints && Object.keys(validJoints).length > 0 ? { ...o, joints: validJoints } : o,
        );
        continue;
      }
      repaired.push(`${name}: could not fit in ${item.inside}, placed on table`);
    }

    const prefX = item.x ?? 0.54;
    const prefY = item.y ?? 0;
    const [cx, cy] = clampXYToReachZone(entry, prefX, prefY, req.ground, yawRad);
    const requested = item.x !== undefined || item.y !== undefined;
    const notes = requested && !isWithinReachZone([prefX, prefY], req.ground) ? ['moved into robot reach zone'] : [];
    const z = restingZ(entry, tableTopM, yawRad);
    const direct: SandboxObject = {
      ...instance,
      ...(name !== asset && { asset }),
      positionM: [cx, cy, z],
      yawRad: Math.round(yawRad * 1e4) / 1e4,
      ...(validJoints && Object.keys(validJoints).length > 0 && { joints: validJoints }),
    };

    if (
      isWithinReachZone(direct.positionM, req.ground) &&
      validateSandboxObjects([...objects, direct], req.spec, req.ground).ok
    ) {
      objects = [...objects, direct];
      if (notes.length) repaired.push(`${name}: ${notes.join(', ')}`);
      continue;
    }

    const free = findFreeSpot(entry, objects, req.spec, req.ground, [cx, cy], yawRad, { ...instance, bounds: 'reach' });
    if (free) {
      objects = [
        ...objects,
        ...(validJoints && Object.keys(validJoints).length > 0 ? [{ ...free, joints: validJoints }] : [free]),
      ];
      repaired.push(`${name}: ${[...notes, 'nudged to nearest collision-free spot'].join(', ')}`);
    } else {
      skipped.push({ name, reason: 'no collision-free space within robot reach zone' });
    }
  }

  const prompt = plan.prompt;
  const task = buildSandboxTask(req.ground, objects, req.spec, {
    id: req.id ?? plan.id ?? 'custom-scene',
    prompt,
    horizonTicks: req.horizonTicks,
  });

  return {
    objects,
    task,
    ...(prompt && { prompt }),
    ...(plan.notes && { notes: plan.notes }),
    repaired,
    skipped,
  };
}

export async function runSceneAgent(
  req: SceneComposeRequest,
  callTurn: (
    messages: SceneChatMessage[],
    tools: typeof sceneAgentTools,
    callbacks: { onReasoning: (delta: string) => void; onText: (delta: string) => void },
  ) => Promise<SceneTurnOutput>,
  options: {
    maxTurns?: number;
    signal?: AbortSignal;
    onEvent?: (event: SceneAgentEvent) => void;
    onSceneUpdate?: (objects: SandboxObject[], meta: { id: string; prompt?: string; notes?: string }) => Promise<void> | void;
  } = {},
): Promise<SceneComposeResult> {
  const started = performance.now();
  const maxTurns = options.maxTurns ?? 6;
  const emit = (ev: SceneAgentEvent) => options.onEvent?.(ev);
  emit({ type: 'start', model: req.model });

  const messages = buildSceneComposeMessages(req);
  let objects: SandboxObject[] = [...(req.currentObjects ?? [])];
  let sceneId = req.id ?? 'custom-scene';
  let prompt: string | undefined;
  let notes: string | undefined;
  let repaired: string[] = [];
  let skipped: { name: string; reason: string }[] = [];
  let sceneMutated = false;
  let turns = 0;

  for (let turn = 1; turn <= maxTurns; turn++) {
    if (options.signal?.aborted) throw new Error('Aborted');
    turns = turn;
    emit({ type: 'turn', turn });

    const out = await callTurn(messages, sceneAgentTools, {
      onReasoning: (delta) => emit({ type: 'reasoning', delta }),
      onText: (delta) => emit({ type: 'text', delta }),
    });

    if (out.toolCalls.length === 0) {
      if (!sceneMutated && out.content.trim()) {
        // Fallback for models that return raw JSON directly instead of invoking tool calls.
        try {
          const plan = parseSceneComposePlan(out.content);
          const mat = materializeScenePlan(plan, req);
          objects = mat.objects;
          sceneId = mat.task.id;
          prompt = mat.prompt ?? prompt;
          notes = mat.notes ?? notes;
          repaired = mat.repaired;
          skipped = mat.skipped;
          sceneMutated = true;
          emit({ type: 'scene_update', objects, id: sceneId, prompt, notes });
          await options.onSceneUpdate?.(objects, { id: sceneId, prompt, notes });
        } catch {
          // Non-JSON text reply without mutating scene.
        }
      }
      break;
    }

    messages.push({
      role: 'assistant',
      content: out.content || null,
      tool_calls: out.toolCalls.map((tc) => ({
        id: tc.id,
        type: 'function',
        function: { name: tc.name, arguments: tc.arguments },
      })),
    });

    for (const call of out.toolCalls) {
      let args: Record<string, unknown> = {};
      try {
        const parsed = JSON.parse(call.arguments || '{}');
        if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) args = parsed as Record<string, unknown>;
      } catch {
        args = {};
      }

      if (call.name === 'search_catalog') {
        const query = typeof args.query === 'string' ? args.query : '';
        const cat =
          typeof args.category === 'string' && objectCategories.includes(args.category as ObjectCategory)
            ? (args.category as ObjectCategory)
            : 'all';
        const limit = typeof args.limit === 'number' && Number.isFinite(args.limit) ? Math.min(60, Math.max(1, args.limit)) : 30;
        const callSummary = [query ? `"${query}"` : '', cat !== 'all' ? cat : ''].filter(Boolean).join(' · ') || 'all';
        emit({ type: 'tool_call', name: call.name, summary: callSummary });
        const matches = listCatalogObjects(req.spec, { category: cat, search: query });
        const shown = matches.slice(0, limit);
        const resultText = JSON.stringify({
          total: matches.length,
          objects: shown.map((o) => ({
            name: o.name,
            category: o.category,
            sizeMm: o.sizeM.map((v) => Math.round(v * 1000)),
            ...(o.isContainer && { isContainer: true }),
            ...(o.joints.length > 0 && { joints: o.joints }),
          })),
        });
        emit({ type: 'tool_result', name: call.name, summary: `${matches.length} matches`, ok: true });
        messages.push({ role: 'tool', tool_call_id: call.id, content: resultText });
        continue;
      }

      if (call.name === 'get_scene') {
        emit({ type: 'tool_call', name: call.name, summary: '' });
        const { tableTopM, tableAreaM } = tableOf(req.ground);
        const resultText = JSON.stringify({
          id: sceneId,
          prompt: prompt ?? null,
          tableTopM,
          tableAreaM,
          reachZoneM: reachZoneOf(req.ground),
          objects: objects.map((o) => ({
            name: o.name,
            ...(assetOf(o) !== o.name && { asset: assetOf(o) }),
            x: o.positionM[0],
            y: o.positionM[1],
            z: o.positionM[2],
            yawDeg: Math.round((o.yawRad * 180) / Math.PI),
            ...(o.jitterWith && { inside: o.jitterWith }),
          })),
        });
        emit({ type: 'tool_result', name: call.name, summary: `${objects.length} objects`, ok: true });
        messages.push({ role: 'tool', tool_call_id: call.id, content: resultText });
        continue;
      }

      if (call.name === 'set_scene') {
        const plan = normalizePlanObject(args);
        emit({
          type: 'tool_call',
          name: call.name,
          summary: `${plan.placements.length} objects${plan.id ? ` (${plan.id})` : ''}`,
        });
        const mat = materializeScenePlan(plan, { ...req, id: req.id ?? plan.id });
        objects = mat.objects;
        sceneId = mat.task.id;
        prompt = mat.prompt ?? prompt;
        notes = mat.notes ?? notes;
        repaired = mat.repaired;
        skipped = mat.skipped;
        sceneMutated = true;
        emit({ type: 'scene_update', objects, id: sceneId, prompt, notes });
        await options.onSceneUpdate?.(objects, { id: sceneId, prompt, notes });
        const summary = `${objects.length} placed${skipped.length ? `, ${skipped.length} skipped` : ''}${repaired.length ? `, ${repaired.length} adjusted` : ''}`;
        emit({ type: 'tool_result', name: call.name, summary, ok: objects.length > 0 });
        messages.push({
          role: 'tool',
          tool_call_id: call.id,
          content: JSON.stringify({
            ok: objects.length > 0,
            id: sceneId,
            placed: objects.map((o) => ({ name: o.name, x: o.positionM[0], y: o.positionM[1], yawDeg: Math.round((o.yawRad * 180) / Math.PI) })),
            repaired,
            skipped,
          }),
        });
        continue;
      }

      if (call.name === 'place_object') {
        const name = typeof args.name === 'string' ? args.name.trim() : '';
        const inside = typeof args.inside === 'string' ? args.inside.trim() : undefined;
        emit({ type: 'tool_call', name: call.name, summary: inside ? `${name} → ${inside}` : name });
        // The name of an object on the table moves it. A catalog name adds the object, or with `another` one more
        // instance of it.
        const another = args.another === true;
        const onTable = another ? undefined : objects.find((o) => o.name === name);
        const entry = onTable ? catalogEntry(req.spec, onTable) : req.spec.objects.find((o) => o.name === name);
        if (!entry) {
          emit({ type: 'tool_result', name: call.name, summary: `unknown "${name}"`, ok: false });
          messages.push({ role: 'tool', tool_call_id: call.id, content: JSON.stringify({ ok: false, error: `Unknown catalog object "${name}"` }) });
          continue;
        }
        let ok = false;
        let errMsg = '';
        let adjusted: { adjusted: string; reachZoneM: ReturnType<typeof reachZoneOf>; x: number; y: number } | undefined;
        const placedName = onTable ? onTable.name : nextInstanceName(entry.name, objects);
        if (inside && objects.some((o) => o.name === inside)) {
          const res = placeInsideContainer(placedName, inside, objects, req.spec, req.ground, { asset: entry.name });
          if (res.ok) {
            objects = res.objects;
            ok = true;
          } else {
            errMsg = res.error;
          }
        } else {
          const existing = onTable;
          const yawRad = typeof args.yawDeg === 'number' && Number.isFinite(args.yawDeg) ? (args.yawDeg * Math.PI) / 180 : undefined;
          const pref: [number, number] | undefined =
            typeof args.x === 'number' && typeof args.y === 'number' ? [args.x, args.y] : undefined;
          if (existing) {
            const xy: [number, number] = pref ?? [existing.positionM[0], existing.positionM[1]];
            const next = findFreeSpotForExisting(objects, existing.name, xy, req.spec, req.ground, yawRad, { bounds: 'reach' });
            if (next) {
              objects = next;
              ok = true;
            }
          } else {
            const xy = pref && clampXYToReachZone(entry, pref[0], pref[1], req.ground, yawRad);
            const candidate = findFreeSpot(entry, objects, req.spec, req.ground, xy, yawRad, { name: placedName, bounds: 'reach' });
            if (candidate) {
              objects = [...objects, candidate];
              ok = true;
            }
          }
          if (!ok) errMsg = 'No collision-free space within robot reach zone';
          const from = pref ?? existing?.positionM;
          if (ok && from && !isWithinReachZone(from, req.ground)) {
            const [x, y] = objects.find((o) => o.name === placedName)!.positionM;
            adjusted = { adjusted: 'moved into robot reach zone', reachZoneM: reachZoneOf(req.ground), x, y };
          }
        }
        if (ok) {
          sceneMutated = true;
          emit({ type: 'scene_update', objects, id: sceneId, prompt, notes });
          await options.onSceneUpdate?.(objects, { id: sceneId, prompt, notes });
        }
        emit({ type: 'tool_result', name: call.name, summary: ok ? (adjusted ? `placed, ${adjusted.adjusted}` : 'placed') : errMsg, ok });
        messages.push({ role: 'tool', tool_call_id: call.id, content: JSON.stringify(ok ? { ok: true, name: placedName, ...adjusted } : { ok: false, error: errMsg }) });
        continue;
      }

      if (call.name === 'remove_object') {
        const name = typeof args.name === 'string' ? args.name.trim() : '';
        emit({ type: 'tool_call', name: call.name, summary: name });
        const before = objects.length;
        objects = objects
          .filter((o) => o.name !== name)
          .map((o) => (o.jitterWith === name ? { ...o, jitterWith: undefined } : o));
        const removed = objects.length < before;
        if (removed) {
          sceneMutated = true;
          emit({ type: 'scene_update', objects, id: sceneId, prompt, notes });
          await options.onSceneUpdate?.(objects, { id: sceneId, prompt, notes });
        }
        emit({ type: 'tool_result', name: call.name, summary: removed ? 'removed' : 'not on table', ok: removed });
        messages.push({ role: 'tool', tool_call_id: call.id, content: JSON.stringify({ ok: removed }) });
        continue;
      }

      messages.push({ role: 'tool', tool_call_id: call.id, content: JSON.stringify({ ok: false, error: `Unknown tool ${call.name}` }) });
    }
  }

  const task = buildSandboxTask(req.ground, objects, req.spec, {
    id: req.id ?? sceneId,
    prompt,
    horizonTicks: req.horizonTicks,
  });
  const elapsedMs = Math.round(performance.now() - started);
  emit({ type: 'done', elapsedMs, turns, objects, id: task.id, prompt, notes });

  return {
    objects,
    task,
    ...(prompt && { prompt }),
    ...(notes && { notes }),
    repaired,
    skipped,
    turns,
    elapsedMs,
  };
}

export async function composeSceneWithVlm(
  req: SceneComposeRequest,
  callChat: (messages: SceneChatMessage[]) => Promise<string>,
): Promise<SceneComposeResult> {
  const messages = buildSceneComposeMessages(req);
  const raw = await callChat(messages);
  const plan = parseSceneComposePlan(raw);
  return materializeScenePlan(plan, req);
}
