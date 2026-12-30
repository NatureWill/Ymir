import type { ServerWebSocket } from 'bun';
import {
  runPiRemotePolicyOrchestrator,
  type OrchestratorSceneObject,
  type PiRemotePolicyOrchestratorReport,
} from '../agent/remote-policy-orchestrator';
import {
  isOrchestratorInstructionStyle,
  type OrchestratorInstructionStyle,
  type SubtaskExecutionOutcome,
  type TemporalFrameSample,
  type VerifierVerdict,
} from '../policy/remote-policy/orchestrator';
import { isObject } from '../sim/contract';
import {
  isAgentReasoningLevel,
  isAgentServiceTier,
  validateModelName,
  type AgentReasoningLevel,
  type AgentServiceTier,
} from '../vlm/config';
import { listVlmModels, resolveConfigSecret, savedVlmConfig, type ServerVlmConfig } from './vlm';

export interface RemotePolicyOrchestrateWsData {
  kind: 'remote-policy-orchestrate';
  sessionId: string;
}

interface PendingBrowserCall {
  resolve(value: unknown): void;
  reject(error: Error): void;
}

interface ActiveOrchestrateSession {
  ws: ServerWebSocket<RemotePolicyOrchestrateWsData>;
  abort: AbortController;
  pending: Map<string, PendingBrowserCall>;
  activeVerify?: (req: {
    observationMode: 'normal' | 'extended';
    frames: TemporalFrameSample[];
  }) => Promise<VerifierVerdict>;
  closed: boolean;
}

export function createRemotePolicyOrchestrateHub(options: { serverVlm?: ServerVlmConfig; fetcher?: typeof fetch }) {
  const sessions = new Map<ServerWebSocket<RemotePolicyOrchestrateWsData>, ActiveOrchestrateSession>();
  const fetcher = options.fetcher ?? fetch;
  const serverVlm = options.serverVlm;

  const sendJson = (ws: ServerWebSocket<RemotePolicyOrchestrateWsData>, payload: unknown) => {
    try {
      ws.send(JSON.stringify(payload));
    } catch {}
  };

  const callBrowser = <T>(
    session: ActiveOrchestrateSession,
    method: string,
    params?: Record<string, unknown>
  ): Promise<T> => {
    if (session.closed) return Promise.reject(new Error('Orchestrator socket closed'));
    const id = crypto.randomUUID();
    return new Promise<T>((resolve, reject) => {
      session.pending.set(id, {
        resolve: (v) => resolve(v as T),
        reject,
      });
      try {
        session.ws.send(JSON.stringify({ type: 'rpc_req', id, method, params }));
      } catch (err) {
        session.pending.delete(id);
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  };

  const cleanup = (session: ActiveOrchestrateSession, reason = 'Orchestrator session closed') => {
    if (session.closed) return;
    session.closed = true;
    session.abort.abort();
    session.activeVerify = undefined;
    for (const p of session.pending.values()) {
      p.reject(new Error(reason));
    }
    session.pending.clear();
    sessions.delete(session.ws);
  };

  const startSession = async (
    session: ActiveOrchestrateSession,
    msg: Record<string, unknown>
  ): Promise<void> => {
    const saved = serverVlm ? undefined : await savedVlmConfig();
    const baseUrl = serverVlm?.baseUrl ?? saved?.baseUrl;
    if (!baseUrl) {
      throw new Error(
        'No VLM configured on host. Run `sim configure vlm --base-url URL --model MODEL` first.'
      );
    }
    const apiKey = serverVlm ? serverVlm.apiKey : saved ? await resolveConfigSecret(saved) : undefined;
    const requestedModel =
      typeof msg.model === 'string' && msg.model.trim() ? validateModelName(msg.model) : undefined;
    const modelId =
      requestedModel ??
      serverVlm?.roles?.agent ??
      serverVlm?.model ??
      saved?.roles?.agent ??
      saved?.model ??
      'default';

    const reasoning: AgentReasoningLevel = isAgentReasoningLevel(msg.reasoning)
      ? msg.reasoning
      : (serverVlm?.reasoning ?? saved?.reasoning ?? 'high');
    const serviceTier: AgentServiceTier = isAgentServiceTier(msg.serviceTier)
      ? msg.serviceTier
      : (serverVlm?.serviceTier ?? saved?.serviceTier ?? 'fast');
    const instructionStyle: OrchestratorInstructionStyle = isOrchestratorInstructionStyle(
      msg.instructionStyle
    )
      ? msg.instructionStyle
      : 'concise';

    const originalTask = typeof msg.originalTask === 'string' ? msg.originalTask.trim() : '';
    if (!originalTask) throw new Error('Missing task prompt for orchestrator');
    const taskName = typeof msg.taskName === 'string' && msg.taskName.trim() ? msg.taskName.trim() : 'task';
    const seed = typeof msg.seed === 'number' && Number.isSafeInteger(msg.seed) ? msg.seed : 0;
    const physicsHz = typeof msg.physicsHz === 'number' && msg.physicsHz > 0 ? msg.physicsHz : 600;
    const horizonTicks =
      typeof msg.horizonTicks === 'number' && msg.horizonTicks > 0 ? msg.horizonTicks : 18000;
    const verifyIntervalSimS =
      typeof msg.verifyIntervalSimS === 'number' && Number.isFinite(msg.verifyIntervalSimS)
        ? Math.max(1.5, Math.min(60, msg.verifyIntervalSimS))
        : 4.0;
    const maxSubtaskSimS =
      typeof msg.maxSubtaskSimS === 'number' && Number.isFinite(msg.maxSubtaskSimS)
        ? Math.max(4, Math.min(120, msg.maxSubtaskSimS))
        : 16.0;
    const maxSubtasks =
      typeof msg.maxSubtasks === 'number' && Number.isSafeInteger(msg.maxSubtasks)
        ? Math.max(1, Math.min(50, msg.maxSubtasks))
        : 8;

    const rawObjects = Array.isArray(msg.sceneObjects) ? msg.sceneObjects : [];
    const sceneObjects: OrchestratorSceneObject[] = rawObjects
      .filter(isObject)
      .filter((o) => typeof o.name === 'string' && o.name.trim())
      .map((o) => ({
        name: String(o.name).trim(),
        ...(typeof o.label === 'string' && o.label.trim() && { label: o.label.trim() }),
        ...(typeof o.isContainer === 'boolean' && { isContainer: o.isContainer }),
      }));

    const listed = await listVlmModels(baseUrl, apiKey, session.abort.signal, fetcher).catch(() => undefined);
    const modelEntry = listed?.find((m) => m.id === modelId);

    const report: PiRemotePolicyOrchestratorReport = await runPiRemotePolicyOrchestrator({
      baseUrl,
      modelId,
      apiKey,
      modelEntry,
      reasoning,
      serviceTier,
      instructionStyle,
      verifyIntervalSimS,
      maxSubtaskSimS,
      maxSubtasks,
      signal: session.abort.signal,
      onSnapshot: (snapshot) => {
        if (!session.closed) sendJson(session.ws, { type: 'snapshot', snapshot });
      },
      env: {
        originalTask,
        taskName,
        seed,
        physicsHz,
        horizonTicks,
        sceneObjects,
        getState: () =>
          callBrowser<{ tick: number; done: boolean; goalSuccess?: boolean }>(session, 'get_state'),
        captureHeadJpeg: async (scale = 1) => {
          const res = await callBrowser<{ jpeg: string }>(session, 'capture_head', { scale });
          return res.jpeg;
        },
        executeSubtask: async (sub) => {
          session.activeVerify = sub.verify;
          try {
            return await callBrowser<SubtaskExecutionOutcome>(session, 'execute_subtask', {
              step: sub.step,
              instruction: sub.instruction,
              expectedOutcome: sub.expectedOutcome,
              maxSimS: sub.maxSimS,
              verifyIntervalSimS: sub.verifyIntervalSimS,
            });
          } finally {
            if (session.activeVerify === sub.verify) {
              session.activeVerify = undefined;
            }
          }
        },
      },
    });

    if (!session.closed) {
      sendJson(session.ws, { type: 'done', report });
    }
  };

  return {
    open(ws: ServerWebSocket<RemotePolicyOrchestrateWsData>) {
      const session: ActiveOrchestrateSession = {
        ws,
        abort: new AbortController(),
        pending: new Map(),
        closed: false,
      };
      sessions.set(ws, session);
    },

    message(ws: ServerWebSocket<RemotePolicyOrchestrateWsData>, raw: string | Buffer) {
      const session = sessions.get(ws);
      if (!session || session.closed || typeof raw !== 'string') return;
      let msg: Record<string, unknown>;
      try {
        msg = JSON.parse(raw) as Record<string, unknown>;
      } catch {
        return;
      }

      if (msg.type === 'start') {
        void startSession(session, msg).catch((err) => {
          if (!session.closed) {
            sendJson(ws, {
              type: 'error',
              error: err instanceof Error ? err.message : String(err),
            });
          }
        });
        return;
      }

      if (msg.type === 'abort') {
        session.abort.abort();
        return;
      }

      if (msg.type === 'rpc_res' && typeof msg.id === 'string') {
        const pending = session.pending.get(msg.id);
        if (!pending) return;
        session.pending.delete(msg.id);
        if (msg.ok) pending.resolve(msg.result);
        else pending.reject(new Error(typeof msg.error === 'string' ? msg.error : 'Browser RPC error'));
        return;
      }

      if (msg.type === 'verify_req' && typeof msg.id === 'string') {
        const id = msg.id;
        const handler = session.activeVerify;
        if (!handler) {
          sendJson(ws, { type: 'verify_res', id, ok: false, error: 'No active subtask verifier' });
          return;
        }
        const observationMode: 'normal' | 'extended' =
          msg.observationMode === 'extended' ? 'extended' : 'normal';
        const frames = Array.isArray(msg.frames) ? (msg.frames as TemporalFrameSample[]) : [];
        void handler({ observationMode, frames }).then(
          (verdict) => {
            if (!session.closed) sendJson(ws, { type: 'verify_res', id, ok: true, verdict });
          },
          (err) => {
            if (!session.closed) {
              sendJson(ws, {
                type: 'verify_res',
                id,
                ok: false,
                error: err instanceof Error ? err.message : String(err),
              });
            }
          }
        );
      }
    },

    close(ws: ServerWebSocket<RemotePolicyOrchestrateWsData>) {
      const session = sessions.get(ws);
      if (session) cleanup(session);
    },

    closeAll() {
      for (const session of [...sessions.values()]) {
        cleanup(session, 'Server shutting down');
      }
      sessions.clear();
    },
  };
}
