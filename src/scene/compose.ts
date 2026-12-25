import type { Vec3, Workcell } from '../sim/contract';
import { tableOf, type SceneGround } from '../sim/scene';
import type { Task } from '../task/task';
import {
  buildSandboxTask,
  clampXYToTable,
  findFreeSpot,
  listCatalogObjects,
  objectCategories,
  placeInsideContainer,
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
      description: 'Inspect the objects currently placed on the tabletop, their coordinates, yaw, and table reach bounds.',
      parameters: { type: 'object', properties: {} },
    },
  },
  {
    type: 'function' as const,
    function: {
      name: 'set_scene',
      description:
        'Replace the tabletop layout with a validated list of object placements, set the task id and manipulation prompt, and immediately update the live 3D scene. Automatically repairs minor overlaps and reports any skipped items.',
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
                name: { type: 'string', description: 'Exact catalog object name' },
                x: { type: 'number', description: 'Table X in meters (comfortable reach 0.42..0.70)' },
                y: { type: 'number', description: 'Table Y in meters (+Y robot left, -Y robot right, reach -0.28..0.28)' },
                yawDeg: { type: 'number', description: 'Yaw rotation around Z in degrees' },
                inside: { type: 'string', description: 'Exact name of a container object already in placements to place this item inside' },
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
      description: 'Add or move a single catalog object on the table or inside an existing container without clearing other objects.',
      parameters: {
        type: 'object',
        required: ['name'],
        properties: {
          name: { type: 'string', description: 'Exact catalog object name' },
          x: { type: 'number', description: 'Optional table X in meters' },
          y: { type: 'number', description: 'Optional table Y in meters' },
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
    return `- ${obj.name}: x=${obj.positionM[0].toFixed(3)}, y=${obj.positionM[1].toFixed(3)}, yawDeg=${yawDeg}${
      obj.jitterWith ? `, inside=${obj.jitterWith}` : ''
    }`;
  });

  const system = [
    'You are the Ymir Scene Builder Agent for a dual-arm tabletop manipulation simulator.',
    'Coordinate frame: robot stands at x=0 facing +X. +Y is robot left, -Y is robot right, +Z is up.',
    `Table bounds (meters): x in [${tx0.toFixed(3)}, ${tx1.toFixed(3)}], y in [${ty0.toFixed(3)}, ${ty1.toFixed(3)}], surface top z=${tableTopM.toFixed(3)}.`,
    'Comfortable dual-arm reach zone: x in [0.42, 0.70], y in [-0.28, 0.28]. Leave at least 4 cm separation between outer edges unless placing an item inside a container.',
    'Workflow:',
    '1. If you need assets not already listed below, call `search_catalog` to discover exact catalog object names and sizes.',
    '2. Call `set_scene` (for a new layout) or `place_object`/`remove_object` (for incremental edits) to build and validate the scene live.',
    '3. Always provide a concise kebab-case `id` and a clear manipulation `prompt` (matching the user language) in `set_scene`.',
    '4. Use ONLY exact catalog names. Never invent names. If `selectedAssets` are provided, include all of them unless the user asks otherwise.',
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

export function materializeScenePlan(plan: SceneComposePlan, req: SceneComposeRequest): SceneComposeResult {
  const { tableTopM } = tableOf(req.ground);
  const catalogByName = new Map(req.spec.objects.map((o) => [o.name, o]));
  const seen = new Set<string>();
  const repaired: string[] = [];
  const skipped: { name: string; reason: string }[] = [];

  const ordered = [
    ...plan.placements.filter((p) => !p.inside),
    ...plan.placements.filter((p) => Boolean(p.inside)),
  ];

  let objects: SandboxObject[] = [];
  for (const item of ordered) {
    if (seen.has(item.name)) {
      skipped.push({ name: item.name, reason: 'duplicate object' });
      continue;
    }
    const entry = catalogByName.get(item.name);
    if (!entry) {
      skipped.push({ name: item.name, reason: 'unknown catalog object' });
      continue;
    }
    seen.add(item.name);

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
      const placedIn = placeInsideContainer(item.name, item.inside, objects, req.spec, req.ground);
      if (placedIn.ok) {
        objects = placedIn.objects.map((o) =>
          o.name === item.name && validJoints && Object.keys(validJoints).length > 0 ? { ...o, joints: validJoints } : o,
        );
        continue;
      }
      repaired.push(`${item.name}: could not fit in ${item.inside}, placed on table`);
    }

    const prefX = item.x ?? 0.54;
    const prefY = item.y ?? 0;
    const [cx, cy] = clampXYToTable(entry, prefX, prefY, req.ground, yawRad);
    const z = restingZ(entry, tableTopM, yawRad);
    const direct: SandboxObject = {
      name: item.name,
      positionM: [cx, cy, z],
      yawRad: Math.round(yawRad * 1e4) / 1e4,
      ...(validJoints && Object.keys(validJoints).length > 0 && { joints: validJoints }),
    };

    if (validateSandboxObjects([...objects, direct], req.spec, req.ground).ok) {
      objects = [...objects, direct];
      continue;
    }

    const free = findFreeSpot(entry, objects, req.spec, req.ground, [cx, cy], yawRad);
    if (free) {
      objects = [
        ...objects,
        ...(validJoints && Object.keys(validJoints).length > 0 ? [{ ...free, joints: validJoints }] : [free]),
      ];
      repaired.push(`${item.name}: nudged to nearest collision-free spot`);
    } else {
      skipped.push({ name: item.name, reason: 'no collision-free space on table' });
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
          objects: objects.map((o) => ({
            name: o.name,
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
        const entry = req.spec.objects.find((o) => o.name === name);
        if (!entry) {
          emit({ type: 'tool_result', name: call.name, summary: `unknown "${name}"`, ok: false });
          messages.push({ role: 'tool', tool_call_id: call.id, content: JSON.stringify({ ok: false, error: `Unknown catalog object "${name}"` }) });
          continue;
        }
        let ok = false;
        let errMsg = '';
        if (inside && objects.some((o) => o.name === inside)) {
          const res = placeInsideContainer(name, inside, objects, req.spec, req.ground);
          if (res.ok) {
            objects = res.objects;
            ok = true;
          } else {
            errMsg = res.error;
          }
        } else {
          const others = objects.filter((o) => o.name !== name);
          const yawRad = typeof args.yawDeg === 'number' && Number.isFinite(args.yawDeg) ? (args.yawDeg * Math.PI) / 180 : 0;
          const pref: [number, number] | undefined =
            typeof args.x === 'number' && typeof args.y === 'number' ? [args.x, args.y] : undefined;
          const { tableTopM } = tableOf(req.ground);
          let candidate: SandboxObject | undefined;
          if (pref) {
            const [cx, cy] = clampXYToTable(entry, pref[0], pref[1], req.ground, yawRad);
            const z = restingZ(entry, tableTopM, yawRad);
            const direct: SandboxObject = { name, positionM: [cx, cy, z], yawRad: Math.round(yawRad * 1e4) / 1e4 };
            candidate = validateSandboxObjects([...others, direct], req.spec, req.ground).ok
              ? direct
              : findFreeSpot(entry, others, req.spec, req.ground, [cx, cy], yawRad);
          } else {
            candidate = findFreeSpot(entry, others, req.spec, req.ground, undefined, yawRad);
          }
          if (candidate) {
            objects = [...others, candidate];
            ok = true;
          } else {
            errMsg = 'No free space on table';
          }
        }
        if (ok) {
          sceneMutated = true;
          emit({ type: 'scene_update', objects, id: sceneId, prompt, notes });
          await options.onSceneUpdate?.(objects, { id: sceneId, prompt, notes });
        }
        emit({ type: 'tool_result', name: call.name, summary: ok ? 'placed' : errMsg, ok });
        messages.push({ role: 'tool', tool_call_id: call.id, content: JSON.stringify(ok ? { ok: true } : { ok: false, error: errMsg }) });
        continue;
      }

      if (call.name === 'remove_object') {
        const name = typeof args.name === 'string' ? args.name.trim() : '';
        emit({ type: 'tool_call', name: call.name, summary: name });
        const before = objects.length;
        objects = objects.filter((o) => o.name !== name);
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
