import {
  AgentPanel,
  type AgentHostHooks,
  type AgentStatusPayload,
  type AgentVisionFrame,
  type AgentVisionPayload,
  type DriftPolicy,
} from './agent-panel';
import { ModelPicker } from './model-picker';
import { control } from './control-lock';
import { el, type Bind } from './dom';
import type { Key } from './locale';
import type { VlmSettingsStore } from './vlm-settings';

interface AgentUIHost {
  hooks: Omit<AgentHostHooks, 'onStatus' | 'onEndpointEdit' | 'onVisionFrames'>;
  t: (key: Key) => string;
  bind: Bind;
  vlmStore: VlmSettingsStore;
  isActive: () => boolean;
}

export function createAgentUI({ hooks, t, bind, vlmStore, isActive }: AgentUIHost) {
  let agentDriftPolicy: DriftPolicy = 'abort';
  let agentRunning = false;
  let agentTab: 'terminal' | 'context' = 'terminal';
  let lastCtxPolicy: DriftPolicy | undefined;
  let lastCtxGoalText = '';
  let ctxToolsPopulated = false;
  const approxTok = (text: string) => {
    if (!text) return 0;
    let cjk = 0;
    for (const ch of text) if (ch.charCodeAt(0) > 0x2e7f) cjk++;
    return Math.max(1, Math.ceil(cjk * 1.1 + (text.length - cjk) / 4));
  };
  const flashBlock = (id: string) => {
    const node = el(id);
    node.classList.remove('flash');
    void node.offsetWidth;
    node.classList.add('flash');
  };
  const renderAgentContext = () => {
    const snap = agentPanel.getContextSnapshot();
    if (!snap) return;
    const totalSysTok = snap.estimatedSystemTokens;
    const cachePct = snap.totalTokens > 0 ? `${Math.round(snap.cacheHitRate * 100)}%` : '—';
    el('agent-ctx-meta').textContent = snap.locked
      ? `${t('agentPrefixLocked')} ${cachePct} · ~${totalSysTok} + ${snap.estimatedToolsTokens} tok`
      : `${t('agentPrefixLive')} · ~${totalSysTok} + ${snap.estimatedToolsTokens} tok`;

    const banner = el('agent-ctx-lock-banner');
    const applyReset = el('agent-ctx-apply-reset');
    if (snap.locked) {
      banner.hidden = false;
      banner.classList.toggle('dirty', snap.dirtyWhileLocked);
      banner.textContent = snap.dirtyWhileLocked
        ? t('agentPrefixDirty')
        : `${t('agentPrefixLocked')} (${cachePct})`;
      applyReset.hidden = !snap.dirtyWhileLocked;
    } else {
      banner.hidden = true;
      applyReset.hidden = true;
    }

    el('ctx-core-text').textContent = snap.parts.core;
    el('ctx-core-tok').textContent = `~${approxTok(snap.parts.core)} tok`;

    el('ctx-policy-tag').textContent =
      snap.driftPolicy === 'abort' ? t('agentPolicyAbort') : t('agentPolicyContinue');
    el('ctx-policy-text').textContent = snap.parts.policy;
    el('ctx-policy-tok').textContent = `~${approxTok(snap.parts.policy)} tok`;
    if (lastCtxPolicy !== undefined && lastCtxPolicy !== snap.driftPolicy) flashBlock('ctx-block-policy');
    lastCtxPolicy = snap.driftPolicy;

    el('ctx-goal-text').textContent = snap.parts.taskGoal;
    el('ctx-goal-tok').textContent = `~${approxTok(snap.parts.taskGoal)} tok`;
    if (lastCtxGoalText && lastCtxGoalText !== snap.parts.taskGoal) flashBlock('ctx-block-goal');
    lastCtxGoalText = snap.parts.taskGoal;

    const customArea = el<HTMLTextAreaElement>('agent-custom-instructions');
    if (document.activeElement !== customArea && customArea.value !== snap.customInstructions) {
      customArea.value = snap.customInstructions;
    }
    const customTok = snap.parts.custom ? approxTok(snap.parts.custom) : 0;
    el('ctx-custom-tok').textContent = customTok > 0 ? `~${customTok} tok` : '0 tok';
    el('agent-custom-clear').hidden = !snap.customInstructions.trim();

    el('ctx-tools-count').textContent = `${snap.tools.length} tools`;
    el('ctx-tools-tok').textContent = `~${snap.estimatedToolsTokens} tok`;
    if (!ctxToolsPopulated) {
      ctxToolsPopulated = true;
      el('ctx-tools-pills').replaceChildren(
        ...snap.tools.map((tool) => {
          const pill = document.createElement('span');
          pill.className = 'ctx-tool-pill';
          pill.textContent = tool.name;
          return pill;
        }),
      );
      el('ctx-tools-list').replaceChildren(
        ...snap.tools.map((tool) => {
          const item = document.createElement('div');
          item.className = 'ctx-tool-item';
          const name = document.createElement('strong');
          name.textContent = `${tool.name}(`;
          const params = document.createElement('span');
          params.className = 'ctx-tool-params';
          params.textContent = tool.params.join(', ');
          const close = document.createElement('strong');
          close.textContent = ')';
          const desc = document.createElement('div');
          desc.textContent = tool.description;
          item.append(name, params, close, desc);
          return item;
        }),
      );
    }

    const openingPre = el('ctx-opening-text');
    const transcriptList = el('ctx-transcript-list');
    if (snap.transcript.length === 0) {
      el('ctx-messages-title').textContent = t('agentCtxOpeningTitle');
      el('ctx-messages-tag').textContent = t('agentCtxOpeningSource');
      el('ctx-messages-meta').textContent = `~${approxTok(snap.openingUserPrompt)} tok`;
      openingPre.textContent = snap.openingUserPrompt;
      openingPre.hidden = false;
      transcriptList.hidden = true;
    } else {
      el('ctx-messages-title').textContent = t('agentCtxMessagesTitle');
      el('ctx-messages-tag').textContent = `${snap.transcript.length} msgs`;
      el('ctx-messages-meta').textContent =
        snap.totalFramesInContext > 0 ? `${snap.totalFramesInContext} frames` : '';
      openingPre.hidden = true;
      transcriptList.hidden = false;
      transcriptList.replaceChildren(
        ...snap.transcript.map((m) => {
          const li = document.createElement('li');
          li.className = 'ctx-msg-row';
          const main = document.createElement('span');
          main.className = 'ctx-msg-main';
          const role = document.createElement('span');
          role.className = 'ctx-msg-role';
          role.dataset.role = m.role;
          role.textContent = m.label;
          const detail = document.createElement('span');
          detail.className = 'ctx-msg-detail';
          detail.textContent = m.detail;
          main.append(role, detail);
          li.append(main);
          if (m.cached) {
            const badge = document.createElement('span');
            badge.className = 'ctx-cache-badge';
            badge.textContent = t('agentCtxCached');
            li.append(badge);
          }
          return li;
        }),
      );
    }
  };

  const setAgentTab = (next: 'terminal' | 'context') => {
    agentTab = next;
    for (const btn of el('agent-tabs').querySelectorAll<HTMLButtonElement>('button')) {
      const active = btn.dataset.agentTab === next;
      btn.setAttribute('aria-selected', String(active));
      btn.setAttribute('aria-pressed', String(active));
    }
    el('agent-term-view').hidden = next !== 'terminal';
    el('agent-ctx-view').hidden = next !== 'context';
    if (next === 'context') {
      renderAgentContext();
    } else {
      agentPanel.fitTerminal();
      agentPanel.focusTerminal();
    }
  };

  const agentModelPicker = new ModelPicker(
    el('agent-model-picker'),
    {
      placeholder: t('vlmModelPlaceholder'),
      getModels: () => vlmStore.getModels(),
      onEnsureModels: () => void vlmStore.ensureModels(),
      emptyText: () => t('vlmNoModels'),
      onCommit: (modelId) => {
        if (!modelId) return;
        vlmStore.patchRoleEndpoint('agent', { model: modelId });
      },
    },
    'agent-model-input',
  );
  const applyAgentVlmEndpoint = () => {
    const endpoint = vlmStore.resolve('agent');
    agentPanel.syncConfig({
      model: endpoint.model,
      models: vlmStore.getModels(),
    });
    if (agentModelPicker.value !== endpoint.model) {
      agentModelPicker.value = endpoint.model;
    }
    agentModelPicker.setPlaceholder(t('vlmModelPlaceholder'));
  };
  vlmStore.subscribe(() => applyAgentVlmEndpoint());
  vlmStore.subscribeModels(() => {
    agentModelPicker.refresh();
    agentPanel.syncConfig({ models: vlmStore.getModels() });
  });

  let agentVisionState: { source: AgentVisionPayload['source']; frames: AgentVisionFrame[]; selected: number } | undefined;
  let agentVisionOpen = localStorage.getItem('ymir-agent-vision') !== '0';

  const setAgentVisionOpen = (open: boolean) => {
    agentVisionOpen = open;
    localStorage.setItem('ymir-agent-vision', open ? '1' : '0');
    el('agent-vision').hidden = !open;
    el('agent-vision-toggle').setAttribute('aria-pressed', String(open));
    if (open && !agentVisionState && isActive()) {
      void agentPanel.capturePreview('head');
    }
    if (agentTab === 'terminal') agentPanel.fitTerminal();
  };

  const renderAgentVisionSelected = () => {
    const st = agentVisionState;
    const img = el<HTMLImageElement>('agent-vision-img');
    const empty = el('agent-vision-empty');
    const badge = el('agent-vision-badge');
    const meta = el('agent-vision-meta');
    const strip = el('agent-vision-strip');
    if (!st || !st.frames.length) {
      img.hidden = true;
      empty.hidden = false;
      badge.dataset.source = 'preview';
      badge.textContent = t('agentVisionPreview');
      meta.textContent = '';
      strip.hidden = true;
      return;
    }
    const idx = Math.max(0, Math.min(st.frames.length - 1, st.selected));
    const frame = st.frames[idx];
    const isAgent = st.source !== 'preview';
    badge.dataset.source = isAgent ? 'agent' : 'preview';
    badge.textContent = isAgent ? `${t('agentVisionFeed')} · ${st.source}` : t('agentVisionPreview');
    const camLabel =
      frame.camera === 'left_wrist'
        ? t('agentVisionWristL')
        : frame.camera === 'right_wrist'
          ? t('agentVisionWristR')
          : t('agentVisionHead');
    const ev = frame.events.length ? ` · ${frame.events[0]}` : '';
    const count = st.frames.length > 1 ? ` · ${idx + 1}/${st.frames.length}` : '';
    meta.textContent = `${camLabel} · t=${frame.simTimeS.toFixed(1)}s${count}${ev}`;
    img.src = `data:${frame.mimeType};base64,${frame.base64}`;
    img.alt = `${camLabel} t=${frame.simTimeS.toFixed(1)}s`;
    img.hidden = false;
    empty.hidden = true;
    for (const btn of el('agent-vision-cams').querySelectorAll<HTMLButtonElement>('button')) {
      btn.setAttribute('aria-pressed', String(btn.dataset.vcam === frame.camera));
    }
    if (st.frames.length > 1) {
      strip.hidden = false;
      let headIdx = 0;
      strip.replaceChildren(
        ...st.frames.map((f, i) => {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'agent-vision-thumb';
          btn.dataset.cam = f.camera;
          btn.setAttribute('aria-pressed', String(i === idx));
          const thumb = document.createElement('img');
          thumb.src = `data:${f.mimeType};base64,${f.base64}`;
          thumb.alt = '';
          const tag = document.createElement('span');
          tag.textContent =
            f.camera === 'left_wrist' ? 'W-L' : f.camera === 'right_wrist' ? 'W-R' : `H${++headIdx}`;
          btn.append(thumb, tag);
          btn.addEventListener('click', () => {
            if (!agentVisionState) return;
            agentVisionState.selected = i;
            renderAgentVisionSelected();
          });
          return btn;
        }),
      );
    } else {
      strip.hidden = true;
      strip.replaceChildren();
    }
  };

  const renderAgentVision = (payload: AgentVisionPayload) => {
    if (!payload.frames.length) return;
    // Default to the latest frame (so when wrist close-ups are appended, they surface immediately).
    agentVisionState = {
      source: payload.source,
      frames: payload.frames,
      selected: payload.frames.length - 1,
    };
    renderAgentVisionSelected();
    if (agentTab === 'terminal') agentPanel.fitTerminal();
  };

  const updateAgentStatusUI = (st: AgentStatusPayload) => {
    agentRunning = st.running;
    const pill = el('agent-state-pill');
    const stateKey = st.goalMet ? 'goal' : st.running ? 'running' : 'idle';
    const stateLabel = t(st.goalMet ? 'agentGoalMet' : st.running ? 'agentRunning' : 'agentIdle');
    pill.dataset.state = stateKey;
    pill.textContent = stateLabel;
    el('control-open-dot').dataset.state = stateKey;
    const cacheStr = st.totalTokens > 0 ? `${Math.round(st.cacheHitRate * 100)}%` : '—';
    const sbTag = st.sandbox ? ` · ${st.sandbox}` : '';
    el('agent-stats').textContent = `${st.turns} turns · cache ${cacheStr}${sbTag}`;
    const runBtn = el('agent-run');
    runBtn.className = `${st.running ? 'outline' : 'primary'} agent-run-btn`;
    runBtn.textContent = t(st.running ? 'agentStop' : 'agentRun');
    if (st.driftPolicy !== agentDriftPolicy) {
      agentDriftPolicy = st.driftPolicy;
      for (const b of el('agent-policy').querySelectorAll('button'))
        b.setAttribute('aria-pressed', String(b.dataset.drift === agentDriftPolicy));
    }
    renderAgentContext();
  };
  const agentPanel = new AgentPanel(el('ghostty-host'), {
    ...hooks,
    onStatus: updateAgentStatusUI,
    onEndpointEdit: (patch) => vlmStore.patchRoleEndpoint('agent', patch),
    onVisionFrames: (payload) => renderAgentVision(payload),
  });
  void agentPanel.start();
  const savedAgent = agentPanel.getConfig();
  applyAgentVlmEndpoint();
  el<HTMLTextAreaElement>('agent-custom-instructions').value = savedAgent.customInstructions;
  agentDriftPolicy = savedAgent.driftPolicy;
  for (const b of el('agent-policy').querySelectorAll('button'))
    b.setAttribute('aria-pressed', String(b.dataset.drift === agentDriftPolicy));

  bind('agent-run', 'click', () => {
    if (agentRunning) {
      agentPanel.sendCommand('/stop');
      return;
    }
    const endpoint = vlmStore.resolve('agent');
    agentPanel.syncConfig({
      model: endpoint.model,
      driftPolicy: agentDriftPolicy,
      customInstructions: el<HTMLTextAreaElement>('agent-custom-instructions').value,
    });
    if (agentTab !== 'terminal') setAgentTab('terminal');
    agentPanel.sendCommand('/run');
    agentPanel.focusTerminal();
  });
  el('agent-tabs').addEventListener('click', (event) => {
    const tab = (event.target as Element).closest('button')?.dataset.agentTab;
    if (tab === 'terminal' || tab === 'context') setAgentTab(tab);
  });
  bind('agent-vision-toggle', 'click', () => setAgentVisionOpen(!agentVisionOpen));
  el('agent-vision-cams').addEventListener('click', (event) => {
    const cam = (event.target as Element).closest('button')?.dataset.vcam;
    if (cam === 'head' || cam === 'left_wrist' || cam === 'right_wrist') {
      void agentPanel.capturePreview(cam);
    }
  });
  bind('agent-vision-stage', 'click', () => {
    if (!agentVisionState?.frames.length) return;
    el('agent-vision-stage').classList.toggle('expanded');
    if (agentTab === 'terminal') agentPanel.fitTerminal();
  });
  el('agent-vision-stage').addEventListener('transitionend', () => {
    if (agentTab === 'terminal') agentPanel.fitTerminal();
  });
  el('agent-vision-img').addEventListener('load', () => {
    if (agentTab === 'terminal') agentPanel.fitTerminal();
  });
  setAgentVisionOpen(agentVisionOpen);
  bind('agent-custom-instructions', 'input', () => {
    agentPanel.syncConfig({ customInstructions: el<HTMLTextAreaElement>('agent-custom-instructions').value });
  });
  bind('agent-custom-clear', 'click', () => {
    el<HTMLTextAreaElement>('agent-custom-instructions').value = '';
    agentPanel.syncConfig({ customInstructions: '' });
  });
  bind('agent-ctx-apply-reset', 'click', () => {
    agentPanel.sendCommand('/reset');
  });
  bind('agent-ctx-copy', 'click', async () => {
    const snap = agentPanel.getContextSnapshot();
    if (!snap) return;
    await navigator.clipboard?.writeText(snap.parts.assembled).catch(() => {});
    const btn = el('agent-ctx-copy');
    btn.textContent = t('agentCopied');
    setTimeout(() => {
      btn.textContent = t('agentCopyPrompt');
    }, 1200);
  });
  const bindCopy = (id: string, label: Key, text: () => string | Promise<string>) =>
    bind(id, 'click', async () => {
      await navigator.clipboard.writeText(await text());
      el(id).textContent = t('agentCopied');
      setTimeout(() => (el(id).textContent = t(label)), 1200);
    });
  bindCopy('agent-mcp-copy', 'copyMcpUrl', () => el('agent-mcp-url').textContent!);
  bindCopy('agent-skill-url-copy', 'copySkillUrl', () => el('agent-skill-url').textContent!);
  bindCopy('agent-skill-copy', 'copySkill', async () => {
    const reply = await fetch('/agent/skill.md');
    if (!reply.ok) throw new Error(`/agent/skill.md: HTTP ${reply.status}`);
    return reply.text();
  });
  bind('control-take-over', 'click', () => agentPanel.takeOver());
  bind('control-hand-back', 'click', () => agentPanel.handBack());
  bind('control-chip', 'click', () =>
    control().state === 'operator' ? agentPanel.allowAgents() : agentPanel.holdAgents()
  );
  bind('agent-clear', 'click', () => agentPanel.sendCommand('/clear'));
  el('agent-policy').addEventListener('click', (event) => {
    const val = (event.target as Element).closest('button')?.dataset.drift as DriftPolicy | undefined;
    if (val !== 'continue' && val !== 'abort') return;
    agentDriftPolicy = val;
    for (const b of el('agent-policy').querySelectorAll('button'))
      b.setAttribute('aria-pressed', String(b.dataset.drift === val));
    agentPanel.sendCommand(`/policy ${val}`);
  });

  return {
    panel: agentPanel,
    refreshContext: renderAgentContext,
    resetModel() {
      agentModelPicker.close();
      agentModelPicker.value = vlmStore.resolve('agent').model;
    },
    focus() {
      if (agentTab === 'terminal') {
        agentPanel.fitTerminal();
        agentPanel.focusTerminal();
      } else renderAgentContext();
    },
    localize() {
      el('agent-run').textContent = t(agentRunning ? 'agentStop' : 'agentRun');
      renderAgentContext();
      applyAgentVlmEndpoint();
    },
  };
}
