import {
  AuthStorage,
  createAgentSession,
  DefaultResourceLoader,
  getAgentDir,
  ModelRegistry,
  SessionManager,
  SettingsManager,
  type ToolDefinition,
} from '@mariozechner/pi-coding-agent';
import { Type } from '@sinclair/typebox';
import { brandLabel } from '../policy/remote-policy/registry';
import {
  isStallEligible,
  isVerifierStatus,
  normalizeVerifierVerdict,
  stripDataUrlPrefix,
  type OrchestratorInstructionStyle,
  type OrchestratorPhase,
  type OrchestratorSnapshot,
  type OrchestratorTimelineItem,
  type OrchestratorUsage,
  type SubtaskExecutionOutcome,
  type TemporalFrameSample,
  type VerifierStatus,
  type VerifierVerdict,
} from '../policy/remote-policy/orchestrator';
import {
  applyServiceTierToPayload,
  buildOpenAIProviderModel,
  type AgentReasoningLevel,
  type AgentServiceTier,
  type VlmModelEntry,
} from '../vlm/config';
import type { ToolContent } from './teleop-client';

export interface OrchestratorSceneObject {
  name: string;
  label?: string;
  isContainer?: boolean;
}

export interface RemotePolicyOrchestratorEnv {
  originalTask: string;
  taskName: string;
  seed: number;
  physicsHz: number;
  horizonTicks: number;
  sceneObjects: OrchestratorSceneObject[];
  getState(): Promise<{ tick: number; done: boolean; goalSuccess?: boolean }>;
  captureHeadJpeg(scale?: number): Promise<string>;
  executeSubtask(params: {
    step: number;
    instruction: string;
    expectedOutcome: string;
    maxSimS: number;
    verifyIntervalSimS: number;
    verify: (req: {
      observationMode: 'normal' | 'extended';
      frames: TemporalFrameSample[];
    }) => Promise<VerifierVerdict>;
    signal: AbortSignal;
  }): Promise<SubtaskExecutionOutcome>;
}

export interface RunPiRemotePolicyOrchestratorOptions {
  env: RemotePolicyOrchestratorEnv;
  baseUrl: string;
  modelId: string;
  apiKey?: string;
  modelEntry?: VlmModelEntry;
  reasoning?: AgentReasoningLevel;
  serviceTier?: AgentServiceTier;
  instructionStyle?: OrchestratorInstructionStyle;
  verifyIntervalSimS?: number;
  maxSubtaskSimS?: number;
  maxSubtasks?: number;
  maxTurns?: number;
  signal?: AbortSignal;
  onSnapshot?: (snapshot: OrchestratorSnapshot) => void;
}

export interface PiRemotePolicyOrchestratorReport {
  snapshot: OrchestratorSnapshot;
  model: string;
  reasoning: AgentReasoningLevel;
  serviceTier: AgentServiceTier;
  instructionStyle: OrchestratorInstructionStyle;
  turns: number;
  subtasks: number;
  verifierCalls: number;
  totalActionBlocks: number;
  totalSentFrames: number;
  requestMs: number[];
  asyncActive: boolean;
  wallSeconds: number;
  usage: OrchestratorUsage;
}

const plannerStyleRules = (): Record<OrchestratorInstructionStyle, string> => ({
  concise: [
    `INSTRUCTION FORMAT (Concise Imperative — optimal for ${brandLabel()}):`,
    '- Write `instruction` as ONE crisp imperative English sentence (12 to 35 words) matching tabletop manipulation training captions, e.g.:',
    '  "Pick up the yellow pear and place it inside the red enamel bowl on the right, then release it."',
    '  "Pull the top drawer of the white cabinet on the left open by its dark handle."',
    '  "Press the red button on top of the control box, then move your hand clear."',
    '- Name objects by visible color, shape, and relative tabletop side when helpful. Specify "left hand", "right hand", or "both hands" only when required by original_task, clearly nearer, or bimanual.',
  ].join('\n'),
  primary_action: [
    'INSTRUCTION FORMAT (Primary Action):',
    '- Write `instruction` as ONE concise single-line English sentence (10 to 30 words) explicitly naming the operating "left hand", "right hand", or "both hands", the action, target object, and terminal state/destination.',
  ].join('\n'),
  dense_description: [
    'INSTRUCTION FORMAT (Dense Action Paragraph):',
    '- Write `instruction` as ONE single-line present-tense English action paragraph (50 to 110 words) naming the operating hand(s), approach, grasp, transport, placement, release, and withdrawal for this ONE atomic subtask.',
  ].join('\n'),
});

export function buildPlannerSystemPrompt(style: OrchestratorInstructionStyle): string {
  return [
    `You are the Ymir High-Level Vision Planner orchestrating a bimanual dexterous robot driven by the ${brandLabel()} physical foundation model policy.`,
    'You observe post-settle head-camera images and execute atomic manipulation subtasks one at a time until `original_task` is completely satisfied.',
    '',
    'CONTEXT AND AUTHORITY',
    '- `original_task` is the sole source of human goals and constraints (objects, destinations, order, counts, hands, and prohibitions).',
    `- Each \`run_policy_subtask\` call executes ${brandLabel()} continuously while an independent multi-frame Verifier monitors progress and stops early on subtask completion, failure, incident, or stall.`,
    '- Always inspect the NEW post-subtask head-camera image independently. Verifier summaries are helpful hints but visible current state is ground truth.',
    '',
    'ROBOT BODY IS NOT A TASK OBJECT',
    '- The robot hands wear BLACK knit gloves attached to white arms with gold wrist rings. They are effectors, NEVER loose gloves or task objects to pick up, tidy, or place.',
    '',
    'CHECK SATISFACTION AND PREREQUISITES CONSERVATIVELY',
    '- Before launching a subtask, check if `original_task` is already visibly satisfied in the image. If all requested goals are visibly satisfied, call `complete_task` immediately.',
    '- Leave already-completed placements alone and act only on remaining unfinished objects/steps.',
    '- NEVER hallucinate an upside-down or tipped container: vertical open bowls, cups, pots, baskets, and light-colored jars often show a bright circular interior cavity from the overhead head camera. Assume vertical containers are open-top up and ready unless unmistakably lying horizontally on their side or explicitly requested to be flipped.',
    '- Add a preparatory subtask ONLY when a lid, closed drawer, or physical obstacle visibly blocks the target.',
    '',
    'ATOMIC SUBTASK SCOPE',
    '- Execute ONE coherent atomic manipulation per `run_policy_subtask` call:',
    '  * Pick-and-place of ONE object into/onto ONE destination is ONE subtask (include pickup, placement, AND release together; do not split pickup from placement unless `original_task` asks only to lift/hold).',
    '  * Opening one lid/drawer or pressing one button/pump is ONE subtask.',
    '  * For multi-object or chained tasks (e.g. "first press X, then turn Y" or "put all fruits into the bowl"), handle ONLY ONE object or stage per `run_policy_subtask` call, then inspect the resulting frame before calling the next.',
    '- On `failed`, `stalled`, or `incident`, issue a clean corrective subtask adapted to the new visible scene (for example, re-grasping a dropped item, clearing a snag, or switching to the nearer hand if unassigned).',
    '',
    plannerStyleRules()[style],
    '',
    'TOOLS',
    `- Call \`run_policy_subtask\` to run the next atomic ${brandLabel()} manipulation.`,
    '- Call `complete_task` immediately once all goals in `original_task` are visibly achieved.',
    '- Call `wait_operator` only if the goal is genuinely impossible (e.g., required object fell off the table out of reach).',
    '- Call `inspect_scene` only if you need a fresh camera frame or catalog object list without moving.',
  ].join('\n');
}

export const VERIFIER_SYSTEM_PROMPT = [
  'You verify the CURRENT physical manipulation attempt of a bimanual robot from chronological head-camera images.',
  '`frame_times_sec` aligns with the attached images in seconds since the current subtask began: the first image is the start reference and the last image is the LATEST observation. Judge ONLY visible evidence.',
  '',
  'ROBOT BODY EXCLUSION',
  '- The robot hands wear BLACK knit gloves attached to white arms with gold wrist rings. They are robot body parts, NEVER loose objects.',
  '',
  'OUTCOME CLASSIFICATION',
  '- Compare target object, destination, and hands across the chronological frames. `current_instruction` is intended motion, NEVER proof that it happened.',
  '- Call `submit_verdict` with one of these `status` values:',
  '  * `succeeded`: the required outcome for THIS current subtask is visibly achieved. For pick-and-place, the target object is visibly supported at/inside the destination AND the hand has clearly released/disengaged from it (do not wait for full arm home retreat). For lift-only, the object is clearly held off the table. For button/pump/switch/drawer/lid, the target control or part visibly moved to the requested state.',
  '  * `failed`: a concrete attempt clearly missed or failed—e.g. hand closed and lifted EMPTY without the object, dropped the object outside the destination, or placed into the wrong container.',
  '  * `in_progress`: approaching, pre-shaping, grasping, lifting, carrying, or lowering with visible goal-directed progress and no miss/drop yet.',
  '  * `incident`: an unintended mishap requiring immediate intervention (e.g., knocking over a container or pushing the target near the table edge).',
  '  * `suspected_stall`: repeating nonproductive motion, engaging the wrong object, or hovering without progress over a short span.',
  '  * `stalled`: ONLY when `observation_mode` is `"extended"` AND `stall_eligible` is `true` (frames span >= 12s of sustained nonproductive looping or inaction). Otherwise use `suspected_stall`.',
].join('\n');

function cloneSnapshot(snap: OrchestratorSnapshot): OrchestratorSnapshot {
  return {
    ...snap,
    ...(snap.lastVerdict && { lastVerdict: { ...snap.lastVerdict } }),
    timeline: snap.timeline.map((item) => ({ ...item })),
    usage: { ...snap.usage },
  };
}

function tryParseFallbackVerdict(text: string): {
  status: VerifierStatus;
  evidence: string;
  confidence?: number;
  reason?: string;
} | null {
  const trimmed = text.trim();
  if (!trimmed) return null;
  const fenced = /```(?:json)?\s*([\s\S]*?)```/i.exec(trimmed)?.[1]?.trim();
  const candidate = fenced ?? trimmed;
  const start = candidate.indexOf('{');
  const end = candidate.lastIndexOf('}');
  if (start < 0 || end <= start) return null;
  try {
    const parsed = JSON.parse(candidate.slice(start, end + 1)) as Record<string, unknown>;
    if (!isVerifierStatus(parsed.status)) return null;
    const evidence = typeof parsed.evidence === 'string' ? parsed.evidence : parsed.status;
    const reason = typeof parsed.reason === 'string' ? parsed.reason : undefined;
    const confidence = typeof parsed.confidence === 'number' ? parsed.confidence : undefined;
    return { status: parsed.status, evidence, reason, confidence };
  } catch {
    return null;
  }
}

export async function runPiRemotePolicyOrchestrator(
  opts: RunPiRemotePolicyOrchestratorOptions
): Promise<PiRemotePolicyOrchestratorReport> {
  const { env } = opts;
  const modelId = opts.modelId.trim() || 'default';
  const reasoning: AgentReasoningLevel = opts.reasoning ?? 'high';
  const serviceTier: AgentServiceTier = opts.serviceTier ?? 'fast';
  const instructionStyle: OrchestratorInstructionStyle = opts.instructionStyle ?? 'concise';
  const verifyIntervalSimS = Math.max(1.5, opts.verifyIntervalSimS ?? 4.0);
  const maxSubtaskSimS = Math.max(4.0, opts.maxSubtaskSimS ?? 16.0);
  const maxSubtasks = Math.max(1, Math.floor(opts.maxSubtasks ?? 8));
  const maxTurns = Math.max(maxSubtasks + 4, Math.floor(opts.maxTurns ?? maxSubtasks * 2 + 4));
  const advertisedTiers = opts.modelEntry?.serviceTiers;

  const authStorage = AuthStorage.inMemory();
  authStorage.setRuntimeApiKey('ymir-provider', opts.apiKey?.trim() || 'ymir-local');
  const modelRegistry = ModelRegistry.inMemory(authStorage);
  modelRegistry.registerProvider('ymir-provider', {
    baseUrl: opts.baseUrl,
    api: 'openai-completions',
    apiKey: 'YMIR_AGENT_API_KEY',
    models: [
      buildOpenAIProviderModel(
        opts.modelEntry
          ? { ...opts.modelEntry, id: modelId }
          : { id: modelId, name: modelId, reasoning: reasoning !== 'off' },
        { omitOffEffort: reasoning === 'auto' }
      ),
    ],
  });
  const model = modelRegistry.find('ymir-provider', modelId);
  if (!model) throw new Error(`Failed to register orchestrator VLM model "${modelId}"`);

  const settingsManager = SettingsManager.inMemory({
    compaction: { enabled: false },
  });

  const usageTotals = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0 };
  const computeUsage = (): OrchestratorUsage => {
    const totalIn = usageTotals.input + usageTotals.cacheRead;
    const cacheHitRate = totalIn > 0 ? Math.round((usageTotals.cacheRead / totalIn) * 1000) / 1000 : 0;
    return { ...usageTotals, cacheHitRate };
  };
  const addUsage = (u?: {
    input?: number;
    output?: number;
    cacheRead?: number;
    cacheWrite?: number;
    totalTokens?: number;
  }) => {
    if (!u) return;
    usageTotals.input += u.input ?? 0;
    usageTotals.output += u.output ?? 0;
    usageTotals.cacheRead += u.cacheRead ?? 0;
    usageTotals.cacheWrite += u.cacheWrite ?? 0;
    usageTotals.totalTokens += u.totalTokens ?? 0;
    snapshot.usage = computeUsage();
  };

  const snapshot: OrchestratorSnapshot = {
    phase: 'planning',
    originalTask: env.originalTask,
    model: modelId,
    turns: 0,
    currentStep: 0,
    currentInstruction: '',
    currentExpectedOutcome: '',
    currentPlannerReason: '',
    observationMode: 'normal',
    timeline: [],
    usage: computeUsage(),
  };

  const emit = (phase?: OrchestratorPhase) => {
    if (phase) snapshot.phase = phase;
    snapshot.usage = computeUsage();
    opts.onSnapshot?.(cloneSnapshot(snapshot));
  };

  let verifierCalls = 0;
  let totalActionBlocks = 0;
  let totalSentFrames = 0;
  const allRequestMs: number[] = [];
  let anyAsync = false;
  let terminalReached = false;
  let abortedForLimit = false;

  // Runs one multi-frame Verifier turn in an isolated Pi AgentSession sharing the same provider & tier.
  const runVerifier = async (
    currentInstruction: string,
    expectedOutcome: string,
    req: { observationMode: 'normal' | 'extended'; frames: TemporalFrameSample[] }
  ): Promise<VerifierVerdict> => {
    verifierCalls++;
    const started = performance.now();
    const loader = new DefaultResourceLoader({
      cwd: process.cwd(),
      agentDir: getAgentDir(),
      settingsManager,
      noExtensions: true,
      noSkills: true,
      noPromptTemplates: true,
      noThemes: true,
      systemPromptOverride: () => VERIFIER_SYSTEM_PROMPT,
    });
    await loader.reload();

    let submitted: {
      status: VerifierStatus;
      evidence: string;
      confidence?: number;
      reason?: string;
    } | null = null;
    let assistantText = '';
    let verifierErr: string | undefined;

    const verifyTool: ToolDefinition = {
      name: 'submit_verdict',
      label: 'Submit Verdict',
      description: 'Submit the visual verification verdict for the active robot subtask.',
      parameters: Type.Object({
        status: Type.Union([
          Type.Literal('in_progress'),
          Type.Literal('suspected_stall'),
          Type.Literal('stalled'),
          Type.Literal('incident'),
          Type.Literal('failed'),
          Type.Literal('succeeded'),
        ]),
        evidence: Type.String({
          description:
            'One short factual sentence (<= 30 words) describing decisive visible target/support/release change.',
        }),
        confidence: Type.Number({ minimum: 0, maximum: 1 }),
        reason: Type.String({ description: 'Concise reason (<= 12 words) explaining status.' }),
      }),
      async execute(_id, params) {
        const p = params as {
          status: VerifierStatus;
          evidence: string;
          confidence: number;
          reason: string;
        };
        submitted = p;
        return {
          content: [{ type: 'text', text: 'Verdict recorded.' }],
          details: p,
        };
      },
    };

    const { session: vSession } = await createAgentSession({
      model,
      thinkingLevel: reasoning === 'auto' ? 'off' : reasoning,
      authStorage,
      modelRegistry,
      settingsManager,
      resourceLoader: loader,
      sessionManager: SessionManager.inMemory(),
      noTools: 'builtin',
      customTools: [verifyTool],
    });

    if (serviceTier !== 'auto') {
      const prev = vSession.agent.onPayload;
      vSession.agent.onPayload = async (payload, m) => {
        const next = prev ? await prev(payload, m) : payload;
        return applyServiceTierToPayload(next ?? payload, serviceTier, advertisedTiers);
      };
    }

    vSession.subscribe((ev) => {
      if (ev.type === 'message_end' && ev.message.role === 'assistant') {
        if (ev.message.stopReason === 'error' && ev.message.errorMessage) {
          verifierErr = ev.message.errorMessage;
        }
        addUsage(ev.message.usage);
        for (const b of ev.message.content) {
          if (b.type === 'text' && b.text.trim()) assistantText = b.text.trim();
        }
        // Stop immediately once submit_verdict ran without needing a second post-tool turn.
        if (submitted) void vSession.abort();
      } else if (ev.type === 'tool_execution_end' && submitted) {
        void vSession.abort();
      }
    });

    const timesSec = req.frames.map((f) => f.secondsSinceInstruction);
    const meta = {
      original_task: env.originalTask,
      current_instruction: currentInstruction,
      expected_outcome: expectedOutcome || currentInstruction,
      observation_mode: req.observationMode,
      frame_times_sec: timesSec,
      stall_eligible: isStallEligible(req.observationMode, timesSec),
    };
    const content: ({ type: 'text'; text: string } | { type: 'image'; data: string; mimeType: string })[] = [
      {
        type: 'text',
        text: `${JSON.stringify(meta)}\nInspect the chronological frames and call submit_verdict.`,
      },
    ];

    req.frames.forEach((f, idx) => {
      const tag =
        idx === 0
          ? `start reference, t=${f.secondsSinceInstruction.toFixed(1)}s:`
          : idx === req.frames.length - 1
            ? `LATEST, t=${f.secondsSinceInstruction.toFixed(1)}s:`
            : `intermediate, t=${f.secondsSinceInstruction.toFixed(1)}s:`;
      content.push({ type: 'text', text: tag });
      content.push({ type: 'image', mimeType: 'image/jpeg', data: stripDataUrlPrefix(f.jpegBase64) });
    });

    try {
      await vSession.sendUserMessage(content);
    } catch (err) {
      if (!submitted) throw err;
    } finally {
      vSession.dispose();
    }

    const raw = submitted ?? tryParseFallbackVerdict(assistantText);
    if (!raw) {
      throw new Error(verifierErr || 'Verifier returned no valid verdict');
    }
    return normalizeVerifierVerdict(raw, req.observationMode, timesSec, performance.now() - started);
  };

  // Build main persistent multi-turn Planner Pi AgentSession.
  const plannerLoader = new DefaultResourceLoader({
    cwd: process.cwd(),
    agentDir: getAgentDir(),
    settingsManager,
    noExtensions: true,
    noSkills: true,
    noPromptTemplates: true,
    noThemes: true,
    systemPromptOverride: () => buildPlannerSystemPrompt(instructionStyle),
  });
  await plannerLoader.reload();

  let piSessionRef: Awaited<ReturnType<typeof createAgentSession>>['session'] | undefined;

  const plannerTools: ToolDefinition[] = [
    {
      name: 'inspect_scene',
      label: 'Inspect Scene',
      description:
        'Capture a fresh post-settle head-camera image and inspect current simulation time, remaining horizon, and catalog objects on the tabletop.',
      parameters: Type.Object({}),
      async execute() {
        const st = await env.getState();
        const jpeg = stripDataUrlPrefix(await env.captureHeadJpeg(2));
        const summary = {
          simTimeS: Math.round((st.tick / env.physicsHz) * 100) / 100,
          remainingSimS: Math.round(((env.horizonTicks - st.tick) / env.physicsHz) * 100) / 100,
          done: st.done,
          goalSuccess: st.goalSuccess,
          sceneObjects: env.sceneObjects,
        };
        const content: ToolContent[] = [{ type: 'text', text: JSON.stringify(summary) }];
        if (jpeg) content.push({ type: 'image', mimeType: 'image/jpeg', data: jpeg });
        return { content, details: summary };
      },
    },
    {
      name: 'run_policy_subtask',
      label: `Run ${brandLabel()} Subtask`,
      description:
        `Execute ONE atomic manipulation subtask continuously with the ${brandLabel()} policy while the multi-frame Verifier monitors completion, failure, incident, or stall.`,
      parameters: Type.Object({
        reason: Type.String({
          description: 'Concise visual progress check and rationale for choosing this subtask (<= 40 words).',
        }),
        instruction: Type.String({
          description:
            `Single-line English conditioning prompt for ${brandLabel()} describing ONE atomic subtask on ONE target object.`,
        }),
        expected_outcome: Type.String({
          description: 'Observable terminal state when this single subtask succeeds.',
        }),
        max_sim_s: Type.Optional(
          Type.Number({
            minimum: 3,
            maximum: 45,
            description: 'Optional simulation-seconds cap for this subtask.',
          })
        ),
      }),
      async execute(_id, rawParams) {
        const params = rawParams as {
          reason: string;
          instruction: string;
          expected_outcome: string;
          max_sim_s?: number;
        };
        const instruction = params.instruction.replace(/\s+/g, ' ').trim();
        const expectedOutcome = (params.expected_outcome || instruction).replace(/\s+/g, ' ').trim();
        const plannerReason = params.reason.trim();

        const before = await env.getState();
        if (before.goalSuccess === true) {
          terminalReached = true;
          snapshot.finalReason = 'Native task goal satisfied.';
          emit('completed');
          void piSessionRef?.abort();
          return {
            content: [{ type: 'text', text: JSON.stringify({ status: 'goal_met', goalSuccess: true }) }],
            details: { status: 'goal_met' },
          };
        }
        if (before.done || env.horizonTicks - before.tick < 240) {
          terminalReached = true;
          snapshot.finalReason = 'Simulation time limit reached.';
          emit('completed');
          void piSessionRef?.abort();
          return {
            content: [{ type: 'text', text: JSON.stringify({ status: 'horizon_reached' }) }],
            details: { status: 'horizon_reached' },
          };
        }
        if (snapshot.timeline.length >= maxSubtasks) {
          terminalReached = true;
          snapshot.finalReason = `Reached maximum subtask limit (${maxSubtasks}).`;
          emit('waiting');
          void piSessionRef?.abort();
          return {
            content: [{ type: 'text', text: JSON.stringify({ status: 'max_subtasks_reached' }) }],
            details: { status: 'max_subtasks_reached' },
          };
        }

        const stepNum = snapshot.timeline.length + 1;
        const startSimS = Math.round((before.tick / env.physicsHz) * 100) / 100;
        const item: OrchestratorTimelineItem = {
          step: stepNum,
          instruction,
          expectedOutcome,
          plannerReason,
          startTick: before.tick,
          startSimS,
          actionBlocks: 0,
          verifierStatus: null,
          verifierEvidence: '',
          verifierReason: '',
          verifierChecks: 0,
        };
        snapshot.timeline.push(item);
        snapshot.currentStep = stepNum;
        snapshot.currentInstruction = instruction;
        snapshot.currentExpectedOutcome = expectedOutcome;
        snapshot.currentPlannerReason = plannerReason;
        snapshot.observationMode = 'normal';
        snapshot.lastVerdict = undefined;
        emit('running');

        const capSimS =
          typeof params.max_sim_s === 'number' && Number.isFinite(params.max_sim_s)
            ? Math.max(3, Math.min(45, params.max_sim_s))
            : maxSubtaskSimS;

        const subAbort = new AbortController();
        const onOuterAbort = () => subAbort.abort();
        opts.signal?.addEventListener('abort', onOuterAbort, { once: true });

        let outcome: SubtaskExecutionOutcome;
        try {
          outcome = await env.executeSubtask({
            step: stepNum,
            instruction,
            expectedOutcome,
            maxSimS: capSimS,
            verifyIntervalSimS,
            signal: subAbort.signal,
            verify: async (vReq) => {
              snapshot.observationMode = vReq.observationMode;
              emit('verifying');
              const verdict = await runVerifier(instruction, expectedOutcome, vReq);
              snapshot.lastVerdict = {
                ...verdict,
                simTimeS: vReq.frames[vReq.frames.length - 1]?.secondsSinceInstruction ?? 0,
                frameCount: vReq.frames.length,
              };
              if (verdict.status === 'in_progress' || verdict.status === 'suspected_stall') {
                emit('running');
              } else {
                emit();
              }
              return verdict;
            },
          });
        } finally {
          opts.signal?.removeEventListener('abort', onOuterAbort);
        }

        totalActionBlocks += outcome.actionBlocks;
        totalSentFrames += outcome.sentFrames;
        allRequestMs.push(...outcome.requestMs);
        if (outcome.asyncActive) anyAsync = true;

        item.endTick = outcome.endTick;
        item.endSimS = Math.round((outcome.endTick / env.physicsHz) * 100) / 100;
        item.simDurationS = outcome.simDurationS;
        item.actionBlocks = outcome.actionBlocks;
        item.stopReason = outcome.stopReason;
        item.verifierStatus = outcome.verifierStatus;
        item.verifierEvidence = outcome.verifierEvidence;
        item.verifierReason = outcome.verifierReason;
        item.verifierConfidence = outcome.verifierConfidence;
        item.verifierChecks = outcome.verifierChecks;

        if (opts.signal?.aborted || outcome.stopReason === 'interrupted') {
          terminalReached = true;
          emit('paused');
          void piSessionRef?.abort();
          return {
            content: [{ type: 'text', text: JSON.stringify({ stopReason: 'interrupted' }) }],
            details: { stopReason: 'interrupted' },
          };
        }

        if (outcome.goalSuccess === true || outcome.stopReason === 'goal_met') {
          terminalReached = true;
          snapshot.currentInstruction = '';
          snapshot.currentExpectedOutcome = '';
          snapshot.finalReason = 'Native task goal satisfied.';
          emit('completed');
          void piSessionRef?.abort();
          return {
            content: [{ type: 'text', text: JSON.stringify({ stopReason: 'goal_met', goalSuccess: true }) }],
            details: { stopReason: 'goal_met', goalSuccess: true },
          };
        }

        if (outcome.stopReason === 'horizon_reached' || env.horizonTicks - outcome.endTick < 240) {
          terminalReached = true;
          snapshot.currentInstruction = '';
          snapshot.currentExpectedOutcome = '';
          snapshot.finalReason = 'Simulation time limit reached.';
          emit('completed');
          void piSessionRef?.abort();
          return {
            content: [{ type: 'text', text: JSON.stringify({ stopReason: 'horizon_reached' }) }],
            details: { stopReason: 'horizon_reached' },
          };
        }

        if (snapshot.timeline.length >= maxSubtasks) {
          terminalReached = true;
          snapshot.currentInstruction = '';
          snapshot.currentExpectedOutcome = '';
          snapshot.finalReason = `Reached maximum subtask limit (${maxSubtasks}).`;
          emit('waiting');
          void piSessionRef?.abort();
          return {
            content: [{ type: 'text', text: JSON.stringify({ stopReason: 'max_subtasks_reached' }) }],
            details: { stopReason: 'max_subtasks_reached' },
          };
        }

        emit('replanning');

        const receiptSummary = {
          step: stepNum,
          instruction,
          expectedOutcome,
          stopReason: outcome.stopReason,
          simDurationS: outcome.simDurationS,
          currentSimTimeS: item.endSimS,
          remainingSimS: Math.round(((env.horizonTicks - outcome.endTick) / env.physicsHz) * 100) / 100,
          goalSuccess: outcome.goalSuccess,
          verifierStatus: outcome.verifierStatus,
          verifierEvidence: outcome.verifierEvidence,
          verifierReason: outcome.verifierReason,
          verifierChecks: outcome.verifierChecks,
        };
        const content: ToolContent[] = [
          {
            type: 'text',
            text: `${JSON.stringify(receiptSummary)}\nAttached is the settled post-subtask head-camera frame. Inspect it independently against original_task, then call run_policy_subtask for the next unfinished step or complete_task if all goals are visibly satisfied.`,
          },
        ];
        if (outcome.settledHeadJpeg) {
          content.push({
            type: 'image',
            mimeType: 'image/jpeg',
            data: outcome.settledHeadJpeg,
          });
        }
        return { content, details: receiptSummary };
      },
    },
    {
      name: 'complete_task',
      label: 'Complete Task',
      description: 'Declare `original_task` visually complete and stop orchestration.',
      parameters: Type.Object({
        reason: Type.String({
          description: 'Concise visual confirmation explaining how original_task is satisfied.',
        }),
      }),
      async execute(_id, rawParams) {
        const { reason } = rawParams as { reason: string };
        terminalReached = true;
        snapshot.currentInstruction = '';
        snapshot.currentExpectedOutcome = '';
        snapshot.finalReason = reason.trim() || 'Task completed.';
        emit('completed');
        return {
          content: [
            { type: 'text', text: JSON.stringify({ status: 'completed', reason: snapshot.finalReason }) },
          ],
          details: { status: 'completed', reason: snapshot.finalReason },
        };
      },
    },
    {
      name: 'wait_operator',
      label: 'Wait for Operator',
      description: 'Pause orchestration and request operator help when the goal is blocked or impossible.',
      parameters: Type.Object({
        reason: Type.String({ description: 'Why operator intervention or clarification is required.' }),
      }),
      async execute(_id, rawParams) {
        const { reason } = rawParams as { reason: string };
        terminalReached = true;
        snapshot.currentInstruction = '';
        snapshot.currentExpectedOutcome = '';
        snapshot.finalReason = reason.trim() || 'Waiting for operator.';
        emit('waiting');
        return {
          content: [
            { type: 'text', text: JSON.stringify({ status: 'waiting', reason: snapshot.finalReason }) },
          ],
          details: { status: 'waiting', reason: snapshot.finalReason },
        };
      },
    },
  ];

  const { session: piSession } = await createAgentSession({
    model,
    thinkingLevel: reasoning === 'auto' ? 'off' : reasoning,
    authStorage,
    modelRegistry,
    settingsManager,
    resourceLoader: plannerLoader,
    sessionManager: SessionManager.inMemory(),
    noTools: 'builtin',
    customTools: plannerTools,
  });
  piSessionRef = piSession;

  if (serviceTier !== 'auto') {
    const prev = piSession.agent.onPayload;
    piSession.agent.onPayload = async (payload, m) => {
      const next = prev ? await prev(payload, m) : payload;
      return applyServiceTierToPayload(next ?? payload, serviceTier, advertisedTiers);
    };
  }

  let lastAssistantError: string | undefined;
  let lastAssistantText = '';
  piSession.subscribe((ev) => {
    if (ev.type === 'turn_start') {
      snapshot.turns++;
      if (snapshot.turns > maxTurns && !abortedForLimit) {
        abortedForLimit = true;
        void piSession.abort();
      }
      emit();
    } else if (ev.type === 'message_end' && ev.message.role === 'assistant') {
      if (ev.message.stopReason === 'error' && ev.message.errorMessage) {
        lastAssistantError = ev.message.errorMessage;
      }
      addUsage(ev.message.usage);
      for (const b of ev.message.content) {
        if (b.type === 'text' && b.text.trim()) lastAssistantText = b.text.trim();
      }
      if (terminalReached) {
        void piSession.abort();
      }
      emit();
    } else if (ev.type === 'tool_execution_end' && terminalReached) {
      void piSession.abort();
    }
  });

  const onSignalAbort = () => {
    void piSession.abort();
  };
  opts.signal?.addEventListener('abort', onSignalAbort, { once: true });

  const startedWall = performance.now();
  try {
    emit('planning');
    const initialState = await env.getState();
    const initialJpeg = stripDataUrlPrefix(await env.captureHeadJpeg(2));
    const objectLines = env.sceneObjects.length
      ? env.sceneObjects
          .map(
            (o) => `- ${o.label ? `${o.label} [id:${o.name}]` : o.name}${o.isContainer ? ' (container)' : ''}`
          )
          .join('\n')
      : '(not listed)';

    const openingText = [
      `original_task: ${env.originalTask}`,
      `task_id: ${env.taskName} (seed ${env.seed})`,
      `horizon_sim_s: ${(env.horizonTicks / env.physicsHz).toFixed(1)}s (current t=${(initialState.tick / env.physicsHz).toFixed(1)}s)`,
      `scene_objects:\n${objectLines}`,
      '',
      'Inspect the attached initial head-camera frame. If original_task is already visibly satisfied, call complete_task; otherwise call run_policy_subtask for the first atomic manipulation.',
    ].join('\n');

    await piSession.prompt(openingText, {
      ...(initialJpeg && {
        images: [{ type: 'image', mimeType: 'image/jpeg', data: initialJpeg }],
      }),
    });

    // One recovery nudge if the model replied with prose instead of calling a terminal/subtask tool.
    if (!terminalReached && !opts.signal?.aborted && !abortedForLimit && !lastAssistantError) {
      const checkSt = await env.getState();
      if (checkSt.goalSuccess === true) {
        terminalReached = true;
        snapshot.finalReason = 'Native task goal satisfied.';
        emit('completed');
      } else if (!checkSt.done && snapshot.timeline.length < maxSubtasks) {
        await piSession.prompt(
          'You stopped without calling a tool. Call `run_policy_subtask` for the next atomic manipulation, `complete_task` if all goals in original_task are visibly complete, or `wait_operator` if blocked.'
        );
      }
    }

    if (lastAssistantError && !terminalReached && !opts.signal?.aborted && !abortedForLimit) {
      throw new Error(`Orchestrator VLM error: ${lastAssistantError}`);
    }

    if (!terminalReached) {
      if (opts.signal?.aborted) {
        emit('paused');
      } else {
        const finalSt = await env.getState();
        snapshot.finalReason =
          finalSt.goalSuccess === true
            ? 'Native task goal satisfied.'
            : lastAssistantText || 'Orchestration ended.';
        emit(finalSt.goalSuccess === true || finalSt.done ? 'completed' : 'paused');
      }
    }
  } catch (err) {
    if (opts.signal?.aborted || terminalReached || abortedForLimit) {
      if (opts.signal?.aborted && !terminalReached) emit('paused');
    } else {
      snapshot.error = err instanceof Error ? err.message : String(err);
      emit('error');
      throw err;
    }
  } finally {
    opts.signal?.removeEventListener('abort', onSignalAbort);
    piSession.dispose();
  }

  return {
    snapshot: cloneSnapshot(snapshot),
    model: modelId,
    reasoning,
    serviceTier,
    instructionStyle,
    turns: snapshot.turns,
    subtasks: snapshot.timeline.length,
    verifierCalls,
    totalActionBlocks,
    totalSentFrames,
    requestMs: allRequestMs,
    asyncActive: anyAsync,
    wallSeconds: Math.round(((performance.now() - startedWall) / 1000) * 100) / 100,
    usage: computeUsage(),
  };
}
