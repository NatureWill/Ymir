import { workbenchFeatures } from './features';
import type { OrchestratorSceneObject } from '../agent/remote-policy-orchestrator';
import type { Geometry } from '../policy/remote-policy/controller';
import {
  executeRemotePolicySubtask,
  type OrchestratorPhase,
  type OrchestratorSnapshot,
  type SubtaskExecutionOutcome,
  type TemporalFrameSample,
  type VerifierVerdict,
} from '../policy/remote-policy/orchestrator';
import type { Connect, ConnectionState, EpisodeHost, RemotePolicyInferenceMode, RemotePolicyRun } from '../policy/remote-policy/run';
import type { Workcell } from '../sim/contract';
import type { Key } from './locale';

// Whether the operator turned the orchestrator on, kept in this browser under the policy's id.
const enabledStorage = () => `ymir-${workbenchFeatures().policyId}-orchestrate`;

export interface RemotePolicyOrchestratorUIHooks {
  t(key: Key): string;
  getVlmModel(): string;
  onChange(): void;
}

export interface RunBrowserOrchestratorParams {
  originalTask: string;
  taskName: string;
  seed: number;
  spec: Workcell;
  geometry: Geometry;
  policyModel: string;
  policyMode: RemotePolicyInferenceMode;
  horizonTicks: number;
  confirmedUntilTick: number;
  sceneObjects: OrchestratorSceneObject[];
  host: EpisodeHost;
  connect: Connect;
  getState: () => { tick: number; joints: number[]; done: boolean; goalSuccess?: boolean };
  captureHeadJpeg: (scale?: number) => string;
  onRunCreated: (run: RemotePolicyRun) => void;
  onConnectionState: (state: ConnectionState) => void;
  onConfirmedUntil: (untilTick: number) => void;
  shouldStop: () => boolean;
}

export class RemotePolicyOrchestratorUI {
  enabled: boolean;
  snapshot?: OrchestratorSnapshot;
  private ws?: WebSocket;
  private running = false;

  constructor(private readonly hooks: RemotePolicyOrchestratorUIHooks) {
    this.enabled = localStorage.getItem(enabledStorage()) === '1';
    const toggle = document.getElementById('remote-policy-orchestrate') as HTMLInputElement | null;
    if (toggle) {
      toggle.checked = this.enabled;
      toggle.addEventListener('change', () => {
        if (this.running) {
          toggle.checked = this.enabled;
          return;
        }
        this.enabled = toggle.checked;
        localStorage.setItem(enabledStorage(), this.enabled ? '1' : '0');
        this.render(false);
        this.hooks.onChange();
      });
    }
    this.render(false);
  }

  get isRunning(): boolean {
    return this.running;
  }

  get isCompleted(): boolean {
    return this.enabled && this.snapshot?.phase === 'completed';
  }

  get hasTimeline(): boolean {
    return Boolean(this.snapshot && this.snapshot.timeline.length > 0);
  }

  reset() {
    this.abort();
    this.snapshot = undefined;
    this.render(false);
  }

  abort() {
    const ws = this.ws;
    if (!ws) return;
    try {
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: 'abort' }));
      }
      ws.close();
    } catch {}
    this.ws = undefined;
  }

  localize() {
    this.render(this.running);
  }

  render(locked: boolean) {
    const toggle = document.getElementById('remote-policy-orchestrate') as HTMLInputElement | null;
    const badge = document.getElementById('ao-phase-badge');
    const panel = document.getElementById('ao-panel');
    if (!toggle || !badge || !panel) return;

    toggle.checked = this.enabled;
    toggle.disabled = locked || this.running;

    const phase: OrchestratorPhase = this.enabled ? (this.snapshot?.phase ?? 'idle') : 'idle';
    badge.hidden = !this.enabled;
    badge.dataset.phase = phase;
    badge.textContent = this.hooks.t(`aoPhase_${phase}` as Key);

    panel.hidden = !this.enabled;
    if (!this.enabled) return;

    const metaEl = document.getElementById('ao-meta');
    const currentBox = document.getElementById('ao-current');
    const instrEl = document.getElementById('ao-instruction');
    const verdictEl = document.getElementById('ao-verdict');
    const timelineEl = document.getElementById('ao-timeline');

    const modelName = this.snapshot?.model || this.hooks.getVlmModel() || '—';
    const metaParts = [modelName];
    if (this.snapshot) {
      if (this.snapshot.currentStep > 0) {
        metaParts.push(`${this.hooks.t('aoStep')} ${this.snapshot.currentStep}`);
      }
      if (this.snapshot.usage.totalTokens > 0) {
        const hitPct = Math.round(this.snapshot.usage.cacheHitRate * 100);
        metaParts.push(`cache ${hitPct}%`);
      }
    }
    if (metaEl) metaEl.textContent = metaParts.join(' · ');

    const activeInstr = this.snapshot?.currentInstruction || '';
    const statusNote =
      this.snapshot?.error ||
      this.snapshot?.finalReason ||
      (this.snapshot?.lastVerdict
        ? `${this.snapshot.lastVerdict.status}: ${this.snapshot.lastVerdict.evidence}`
        : this.snapshot?.currentPlannerReason || '');

    if (currentBox && instrEl && verdictEl) {
      const hasCurrent = Boolean(activeInstr || statusNote);
      currentBox.hidden = !hasCurrent;
      instrEl.hidden = !activeInstr;
      instrEl.textContent = activeInstr;
      verdictEl.hidden = !statusNote;
      verdictEl.textContent = statusNote;
      verdictEl.dataset.error = String(Boolean(this.snapshot?.error));
    }

    if (timelineEl) {
      const items = this.snapshot?.timeline ?? [];
      timelineEl.hidden = items.length === 0;
      timelineEl.replaceChildren(
        ...items.map((item) => {
          const row = document.createElement('div');
          row.className = 'ao-step-row';
          const head = document.createElement('div');
          head.className = 'ao-step-head';
          const num = document.createElement('span');
          num.className = 'ao-step-num';
          num.textContent = `#${item.step}`;
          const tag = document.createElement('span');
          tag.className = 'ao-step-tag';
          const stop = item.stopReason ?? (item.endTick === undefined ? 'running' : 'done');
          tag.dataset.stop = stop;
          const dur = item.simDurationS !== undefined ? ` · ${item.simDurationS.toFixed(1)}s` : '';
          tag.textContent = `${stop}${dur}`;
          head.append(num, tag);

          const text = document.createElement('p');
          text.className = 'ao-step-instr';
          text.textContent = item.instruction;
          row.append(head, text);
          if (item.verifierEvidence) {
            const ev = document.createElement('p');
            ev.className = 'ao-step-ev';
            ev.textContent = item.verifierEvidence;
            row.append(ev);
          }
          return row;
        })
      );
    }
  }

  async run(params: RunBrowserOrchestratorParams): Promise<OrchestratorSnapshot | undefined> {
    if (this.running) throw new Error('Orchestrator is already running');
    this.running = true;
    let untilTick = params.confirmedUntilTick;

    const wsUrl = new URL(workbenchFeatures().wsOrchestratePath, location.href);
    wsUrl.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';

    const pendingVerify = new Map<string, { resolve(v: VerifierVerdict): void; reject(e: Error): void }>();

    return await new Promise<OrchestratorSnapshot | undefined>((resolveRun, rejectRun) => {
      let settled = false;
      const ws = new WebSocket(wsUrl);
      this.ws = ws;

      const finishOk = (snap?: OrchestratorSnapshot) => {
        if (settled) return;
        settled = true;
        cleanupSocket();
        resolveRun(snap ?? this.snapshot);
      };
      const finishErr = (err: Error) => {
        if (settled) return;
        settled = true;
        cleanupSocket();
        rejectRun(err);
      };
      const cleanupSocket = () => {
        for (const p of pendingVerify.values()) {
          p.reject(new Error('Orchestrator closed'));
        }
        pendingVerify.clear();
        if (this.ws === ws) this.ws = undefined;
        try {
          if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
            ws.close();
          }
        } catch {}
        this.running = false;
        this.render(false);
        this.hooks.onChange();
      };

      ws.addEventListener('open', () => {
        const chosenVlm = this.hooks.getVlmModel();
        ws.send(
          JSON.stringify({
            type: 'start',
            originalTask: params.originalTask,
            taskName: params.taskName,
            seed: params.seed,
            physicsHz: params.spec.physicsHz,
            horizonTicks: params.horizonTicks,
            sceneObjects: params.sceneObjects,
            ...(chosenVlm && { model: chosenVlm }),
          })
        );
      });

      ws.addEventListener('message', (event) => {
        if (typeof event.data !== 'string') return;
        let msg: Record<string, unknown>;
        try {
          msg = JSON.parse(event.data) as Record<string, unknown>;
        } catch {
          return;
        }

        if (msg.type === 'snapshot' && msg.snapshot) {
          this.snapshot = msg.snapshot as OrchestratorSnapshot;
          this.render(true);
          this.hooks.onChange();
          return;
        }

        if (msg.type === 'verify_res' && typeof msg.id === 'string') {
          const waiter = pendingVerify.get(msg.id);
          if (!waiter) return;
          pendingVerify.delete(msg.id);
          if (msg.ok && msg.verdict) waiter.resolve(msg.verdict as VerifierVerdict);
          else waiter.reject(new Error(typeof msg.error === 'string' ? msg.error : 'Verifier error'));
          return;
        }

        if (msg.type === 'rpc_req' && typeof msg.id === 'string' && typeof msg.method === 'string') {
          const rpcId = msg.id;
          const rpcParams = (msg.params ?? {}) as Record<string, unknown>;
          const reply = (ok: boolean, payload: unknown) => {
            if (ws.readyState !== WebSocket.OPEN) return;
            ws.send(
              JSON.stringify(
                ok
                  ? { type: 'rpc_res', id: rpcId, ok: true, result: payload }
                  : { type: 'rpc_res', id: rpcId, ok: false, error: String(payload) }
              )
            );
          };

          void (async () => {
            if (msg.method === 'get_state') {
              const st = params.getState();
              return { tick: st.tick, done: st.done, goalSuccess: st.goalSuccess };
            }
            if (msg.method === 'capture_head') {
              const scale = typeof rpcParams.scale === 'number' ? rpcParams.scale : 1;
              return { jpeg: params.captureHeadJpeg(scale) };
            }
            if (msg.method === 'execute_subtask') {
              const outcome: SubtaskExecutionOutcome = await executeRemotePolicySubtask({
                host: params.host,
                spec: params.spec,
                geometry: params.geometry,
                seed: params.seed,
                policyModel: params.policyModel,
                horizonTicks: params.horizonTicks,
                confirmedUntilTick: untilTick,
                connect: params.connect,
                renderer: 'ymir-studio@1',
                policyMode: params.policyMode,
                instruction: String(rpcParams.instruction ?? ''),
                maxSimS: typeof rpcParams.maxSimS === 'number' ? rpcParams.maxSimS : 16,
                verifyIntervalSimS:
                  typeof rpcParams.verifyIntervalSimS === 'number' ? rpcParams.verifyIntervalSimS : 4,
                paceSliceMs: 1000 / 30,
                getState: params.getState,
                captureHeadJpeg: params.captureHeadJpeg,
                onRunCreated: params.onRunCreated,
                onState: params.onConnectionState,
                shouldStop: params.shouldStop,
                verify: ({
                  observationMode,
                  frames,
                }: {
                  observationMode: 'normal' | 'extended';
                  frames: TemporalFrameSample[];
                }) => {
                  const verifyId = crypto.randomUUID();
                  return new Promise<VerifierVerdict>((resV, rejV) => {
                    if (ws.readyState !== WebSocket.OPEN) {
                      rejV(new Error('Orchestrator socket closed'));
                      return;
                    }
                    pendingVerify.set(verifyId, { resolve: resV, reject: rejV });
                    ws.send(
                      JSON.stringify({
                        type: 'verify_req',
                        id: verifyId,
                        observationMode,
                        frames,
                      })
                    );
                  });
                },
              });
              untilTick = outcome.confirmedUntilTick;
              params.onConfirmedUntil(untilTick);
              return outcome;
            }
            throw new Error(`Unknown orchestrator RPC "${msg.method}"`);
          })().then(
            (res) => reply(true, res),
            (err) => reply(false, err instanceof Error ? err.message : String(err))
          );
          return;
        }

        if (msg.type === 'done') {
          const rep = msg.report as { snapshot?: OrchestratorSnapshot } | undefined;
          if (rep?.snapshot) this.snapshot = rep.snapshot;
          finishOk(this.snapshot);
          return;
        }

        if (msg.type === 'error') {
          finishErr(new Error(typeof msg.error === 'string' ? msg.error : 'Orchestrator error'));
        }
      });

      ws.addEventListener('error', () => {
        if (!settled && !params.shouldStop()) {
          finishErr(new Error('Orchestrator WebSocket connection failed'));
        }
      });

      ws.addEventListener('close', () => {
        if (!settled) {
          if (params.shouldStop()) finishOk(this.snapshot);
          else finishErr(new Error('Orchestrator connection closed'));
        }
      });
    });
  }
}
