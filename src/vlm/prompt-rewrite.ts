import { readTaskPrompt, type Vec3 } from '../sim/contract';
import type { AgentTurnOutput } from './stream';

export const rewriteStyles = ['concise', 'dense'] as const;
export type RewriteStyle = (typeof rewriteStyles)[number];
export type RewriteStatus = 'ready' | 'needs_clarification' | 'already_satisfied';

export interface RewriteSceneObject {
  name: string;
  positionM?: Vec3;
  isContainer?: boolean;
}

export interface RewriteFields {
  initial_scene_description: string;
  primary_action_and_object: string;
  left_hand_activity: string;
  right_hand_activity: string;
}

export interface PromptRewriteRequest {
  prompt: string;
  imageBase64: string;
  mimeType?: 'image/jpeg' | 'image/png';
  style?: RewriteStyle;
  sceneObjects?: RewriteSceneObject[];
  model?: string;
}

export interface PromptRewriteResult {
  status: RewriteStatus;
  prompt: string;
  originalPrompt: string;
  style: RewriteStyle;
  fields: Partial<RewriteFields>;
  reason?: string;
  model?: string;
  turns: number;
  elapsedMs: number;
}

export type PromptRewriteEvent =
  | { type: 'start'; model?: string }
  | { type: 'turn'; turn: number }
  | { type: 'reasoning'; delta: string }
  | { type: 'text'; delta: string }
  | { type: 'tool_call'; name: string; summary: string }
  | { type: 'tool_result'; name: string; summary: string; ok: boolean }
  | { type: 'done'; result: PromptRewriteResult };

export interface VisionChatMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content:
    | string
    | null
    | (
        | { type: 'text'; text: string }
        | { type: 'image_url'; image_url: { url: string } }
      )[];
  tool_calls?: {
    id: string;
    type: 'function';
    function: { name: string; arguments: string };
  }[];
  tool_call_id?: string;
}

const CONCISE_RULES = [
  'STYLE (Concise Ymir policy instruction):',
  'Write 1 to 3 crisp, natural imperative English sentences (typically 15–45 words total), directly matching tabletop manipulation training prompts such as:',
  '- "Pick up the red apple and place it into the woven basket on the left, then release it."',
  '- "Stack the blue block on top of the red block near the center, then move your hands clear."',
  '- "Push the blue block across the tabletop toward the right side and leave it at rest."',
  'Avoid repetitive boilerplate. Name each target object and container using its visible color, shape, and tabletop side from the head-camera frame.',
].join('\n');

const DENSE_RULES = [
  'STYLE (Dense visual manipulation description):',
  'Write one rich, natural English paragraph (typically 60–130 words) grounded strictly in the attached head-camera frame.',
  'Describe the visible tabletop layout, which hand (or "one hand" if unassigned) approaches which object, the decisive grasp/contact transition, movement direction in the scene, and the observable terminal state (released at rest, stacked, inside container, or held raised).',
  'Never invent hidden objects, exact millimeter distances, or retries not grounded in the frame.',
].join('\n');

export const promptRewriteTools = [
  {
    type: 'function' as const,
    function: {
      name: 'inspect_scene_objects',
      description:
        'Read the structured list of catalog objects currently on the tabletop (exact names, positions in robot frame where +X is forward, +Y is left, -Y is right, and whether each is a container) to disambiguate visually similar items.',
      parameters: { type: 'object', properties: {} },
    },
  },
  {
    type: 'function' as const,
    function: {
      name: 'submit_rewrite',
      description:
        'Submit the final visually grounded English robot policy instruction and structured scene breakdown.',
      parameters: {
        type: 'object',
        required: ['status', 'prompt', 'initial_scene_description', 'primary_action_and_object'],
        properties: {
          status: {
            type: 'string',
            enum: ['ready', 'needs_clarification', 'already_satisfied'],
            description:
              'Use "ready" when the task can be grounded from the image; "already_satisfied" if the frame already shows the goal complete; "needs_clarification" if the target object is missing or genuinely ambiguous.',
          },
          prompt: {
            type: 'string',
            description: 'The final English conditioning instruction for the robot policy (<= 4096 UTF-8 bytes).',
          },
          initial_scene_description: {
            type: 'string',
            description: 'One short factual English sentence describing the visible tabletop objects.',
          },
          primary_action_and_object: {
            type: 'string',
            description: 'One short summary sentence naming the main manipulation action and target object.',
          },
          left_hand_activity: {
            type: 'string',
            description: 'Assigned left-hand role if specified by the user, otherwise "Unspecified."',
          },
          right_hand_activity: {
            type: 'string',
            description: 'Assigned right-hand role if specified by the user, otherwise "Unspecified."',
          },
          reason: {
            type: 'string',
            description: 'Brief explanation when status is needs_clarification or already_satisfied.',
          },
        },
      },
    },
  },
];

export function isRewriteStyle(value: unknown): value is RewriteStyle {
  return typeof value === 'string' && (rewriteStyles as readonly string[]).includes(value);
}

export function normalizeImageDataUrl(imageBase64: string, mimeType: 'image/jpeg' | 'image/png' = 'image/jpeg'): string {
  const trimmed = imageBase64.trim();
  if (trimmed.startsWith('data:image/')) return trimmed;
  return `data:${mimeType};base64,${trimmed}`;
}

export function buildPromptRewriteMessages(req: PromptRewriteRequest): VisionChatMessage[] {
  const style: RewriteStyle = req.style ?? 'concise';
  const rules = style === 'dense' ? DENSE_RULES : CONCISE_RULES;
  const hasObjects = Boolean(req.sceneObjects?.length);

  const system = [
    'You are the Ymir First-Frame Vision Prompt Rewriter for a bimanual dexterous robot (left and right hands) viewing a tabletop from its head camera.',
    'The user gives a draft task instruction (in Chinese or English, possibly brief or informal) and the current tick-0 head-camera image.',
    rules,
    '',
    'FIDELITY RULES:',
    '1. Always output the rewritten policy instruction in natural English.',
    '2. Ground every object reference in what is actually visible in the attached head-camera frame (color, shape, left/right/center position).',
    '3. Preserve every explicit object, destination, order, count, and hand assignment. If the user does NOT specify left or right hand, do NOT force one hand across multiple objects—let the bimanual policy choose naturally.',
    '4. End placement/stacking tasks with releasing and moving hands clear; end pickup/lift-only tasks with holding the object raised.',
    '5. Robot arms and hands are never task objects. Anatomical left/right hands are distinct from image-left/right.',
    hasObjects
      ? '6. If an object in the image is ambiguous, you may call `inspect_scene_objects` to check the exact catalog object list.'
      : '',
    '7. Always call `submit_rewrite` to deliver the final grounded English instruction.',
  ]
    .filter(Boolean)
    .join('\n');

  const userText = req.prompt.trim()
    ? `Draft operator task instruction:\n${req.prompt.trim()}\n\nInspect the attached first-frame head-camera image and call submit_rewrite with the grounded English policy instruction.`
    : 'No draft instruction was provided. Inspect the attached first-frame head-camera image, infer a natural, physically achievable manipulation task for the visible objects, and call submit_rewrite.';

  return [
    { role: 'system', content: system },
    {
      role: 'user',
      content: [
        { type: 'text', text: userText },
        { type: 'image_url', image_url: { url: normalizeImageDataUrl(req.imageBase64, req.mimeType) } },
      ],
    },
  ];
}

function parseSubmittedPayload(obj: Record<string, unknown>, fallbackPrompt: string): {
  status: RewriteStatus;
  prompt: string;
  fields: Partial<RewriteFields>;
  reason?: string;
} {
  const rawStatus = obj.status;
  const status: RewriteStatus =
    rawStatus === 'ready' || rawStatus === 'needs_clarification' || rawStatus === 'already_satisfied'
      ? rawStatus
      : 'ready';
  const rawPrompt =
    typeof obj.prompt === 'string' && obj.prompt.trim()
      ? obj.prompt.trim()
      : typeof obj.dense_subtask_description === 'string' && obj.dense_subtask_description.trim()
        ? obj.dense_subtask_description.trim()
        : fallbackPrompt;
  const checked = readTaskPrompt(rawPrompt) ?? '';
  const fields: Partial<RewriteFields> = {};
  if (typeof obj.initial_scene_description === 'string' && obj.initial_scene_description.trim()) {
    fields.initial_scene_description = obj.initial_scene_description.trim();
  }
  if (typeof obj.primary_action_and_object === 'string' && obj.primary_action_and_object.trim()) {
    fields.primary_action_and_object = obj.primary_action_and_object.trim();
  }
  if (typeof obj.left_hand_activity === 'string' && obj.left_hand_activity.trim()) {
    fields.left_hand_activity = obj.left_hand_activity.trim();
  }
  if (typeof obj.right_hand_activity === 'string' && obj.right_hand_activity.trim()) {
    fields.right_hand_activity = obj.right_hand_activity.trim();
  }
  const reason = typeof obj.reason === 'string' && obj.reason.trim() ? obj.reason.trim() : undefined;
  return { status, prompt: checked, fields, ...(reason && { reason }) };
}

function tryParseFallbackContent(raw: string, originalPrompt: string) {
  const trimmed = raw.trim();
  if (!trimmed) return undefined;
  const fenced = /```(?:json)?\s*([\s\S]*?)```/i.exec(trimmed)?.[1]?.trim();
  const candidate = fenced ?? trimmed;
  if (candidate.startsWith('{')) {
    try {
      const parsed = JSON.parse(candidate);
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        return parseSubmittedPayload(parsed as Record<string, unknown>, originalPrompt);
      }
    } catch {
      /* fall through to plain text */
    }
  }
  const clean = trimmed.replace(/^["']|["']$/g, '').trim();
  const checked = readTaskPrompt(clean);
  if (!checked) return undefined;
  return { status: 'ready' as RewriteStatus, prompt: checked, fields: {} as Partial<RewriteFields> };
}

export async function runPromptRewriteAgent(
  req: PromptRewriteRequest,
  callTurn: (
    messages: VisionChatMessage[],
    tools: typeof promptRewriteTools,
    callbacks: { onReasoning: (delta: string) => void; onText: (delta: string) => void },
  ) => Promise<AgentTurnOutput>,
  options: {
    maxTurns?: number;
    signal?: AbortSignal;
    onEvent?: (event: PromptRewriteEvent) => void;
  } = {},
): Promise<PromptRewriteResult> {
  const started = performance.now();
  const style: RewriteStyle = req.style ?? 'concise';
  const maxTurns = options.maxTurns ?? 4;
  const emit = (ev: PromptRewriteEvent) => options.onEvent?.(ev);
  emit({ type: 'start', model: req.model });

  const messages = buildPromptRewriteMessages(req);
  let submitted:
    | { status: RewriteStatus; prompt: string; fields: Partial<RewriteFields>; reason?: string }
    | undefined;
  let turns = 0;

  for (let turn = 1; turn <= maxTurns; turn++) {
    if (options.signal?.aborted) throw new Error('Aborted');
    turns = turn;
    emit({ type: 'turn', turn });

    const out = await callTurn(messages, promptRewriteTools, {
      onReasoning: (delta) => emit({ type: 'reasoning', delta }),
      onText: (delta) => emit({ type: 'text', delta }),
    });

    if (out.toolCalls.length === 0) {
      if (!submitted) {
        submitted = tryParseFallbackContent(out.content, req.prompt);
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

      if (call.name === 'inspect_scene_objects') {
        emit({ type: 'tool_call', name: call.name, summary: '' });
        const list = (req.sceneObjects ?? []).map((o) => ({
          name: o.name,
          ...(o.positionM && { x: Number(o.positionM[0].toFixed(3)), y: Number(o.positionM[1].toFixed(3)) }),
          ...(o.isContainer && { isContainer: true }),
        }));
        emit({ type: 'tool_result', name: call.name, summary: `${list.length} objects`, ok: true });
        messages.push({ role: 'tool', tool_call_id: call.id, content: JSON.stringify({ objects: list }) });
        continue;
      }

      if (call.name === 'submit_rewrite') {
        emit({ type: 'tool_call', name: call.name, summary: String(args.status ?? 'ready') });
        try {
          submitted = parseSubmittedPayload(args, req.prompt);
          emit({ type: 'tool_result', name: call.name, summary: submitted.status, ok: submitted.status === 'ready' });
          messages.push({ role: 'tool', tool_call_id: call.id, content: JSON.stringify({ ok: true }) });
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          emit({ type: 'tool_result', name: call.name, summary: msg, ok: false });
          messages.push({ role: 'tool', tool_call_id: call.id, content: JSON.stringify({ ok: false, error: msg }) });
        }
        continue;
      }

      messages.push({
        role: 'tool',
        tool_call_id: call.id,
        content: JSON.stringify({ ok: false, error: `Unknown tool ${call.name}` }),
      });
    }

    if (submitted) break;
  }

  if (!submitted) {
    throw new Error('Model did not produce a valid rewritten instruction');
  }

  const result: PromptRewriteResult = {
    status: submitted.status,
    prompt: submitted.prompt,
    originalPrompt: req.prompt,
    style,
    fields: submitted.fields,
    ...(submitted.reason && { reason: submitted.reason }),
    ...(req.model && { model: req.model }),
    turns,
    elapsedMs: Math.round(performance.now() - started),
  };
  emit({ type: 'done', result });
  return result;
}
