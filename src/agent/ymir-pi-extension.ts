/// <reference path="./md.d.ts" />
import {
  AuthStorage,
  createAgentSession,
  DefaultResourceLoader,
  getAgentDir,
  ModelRegistry,
  SessionManager,
  SettingsManager,
  type ExtensionAPI,
  type ToolDefinition,
} from '@mariozechner/pi-coding-agent';
import {
  agentReasoningLevels,
  agentServiceTiers,
  applyServiceTierToPayload,
  buildOpenAIProviderModel,
  isAgentReasoningLevel,
  isAgentServiceTier,
  type AgentReasoningLevel,
  type AgentServiceTier,
  type VlmModelEntry,
} from '../vlm/config';
import { runPrompt } from './skill';
import { receiptToContent, type TeleopBridgeStatus, type TeleopClient } from './teleop-client';
import { manipulationGuide, teleopTools } from './teleop-tools';
import manipulationSkill from './manipulation-skill.md' with { type: 'text' };
import type {
  CompileReply,
  CompileRequest,
  ControlRequest,
  DriftPolicy,
  ExecRequest,
  ObserveRequest,
  TeleopReceipt,
  TeleopSession,
  TeleopSessionMetrics,
} from '../host/teleop-daemon';

// HTTP client used when running `pi -e src/agent/ymir-pi-extension.ts` against a standalone Teleop server
// or the Workbench local PTY bridge (`YMIR_TELEOP_URL` + optional `YMIR_BRIDGE_TOKEN`).
export function createHttpTeleopClient(baseUrl: string, authToken?: string): TeleopClient {
  const url = baseUrl.replace(/\/$/, '');
  const headers = (withJson: boolean): Record<string, string> => ({
    ...(withJson && { 'Content-Type': 'application/json' }),
    ...(authToken && { Authorization: `Bearer ${authToken}` }),
  });
  const post = async <T>(path: string, body: unknown): Promise<T> => {
    const res = await fetch(`${url}${path}`, {
      method: 'POST',
      headers: headers(true),
      body: JSON.stringify(body),
    });
    const data = (await res.json()) as T & { error?: string };
    if (!res.ok) throw new Error(data.error ?? `Teleop server error ${res.status}`);
    return data;
  };
  return {
    observe: (req) => post('/observe', req),
    compile: (req) => post('/compile', req),
    exec: (req) => post('/exec', req),
    control: (req) => post('/control', req),
    async status() {
      try {
        const res = await fetch(`${url}/status`, { method: 'GET', headers: headers(false) });
        if (!res.ok) return undefined;
        return (await res.json()) as TeleopBridgeStatus;
      } catch {
        return undefined;
      }
    },
    action: (path, body = {}) => post(path, body),
    async emitEvent(event) {
      try {
        await fetch(`${url}/event`, {
          method: 'POST',
          headers: headers(true),
          body: JSON.stringify(event),
        });
      } catch {
        /* Standalone teleop serve does not implement /event; ignore. */
      }
    },
  };
}

function receiptToToolResult(receipt: TeleopReceipt) {
  const { frames: _, ...summary } = receipt;
  return { content: receiptToContent(receipt), details: summary };
}

const TOOL_SNIPPETS: Record<string, string> = {
  observe: 'Inspect the live Ymir simulation workspace with calibrated head/wrist camera frames and hand telemetry.',
  compile: 'Compile and validate a ymir-ir@1 program or JS builder snippet against the live robot without stepping physics.',
  exec: 'Execute a guarded ymir-ir@1 program or JS builder snippet on the 600Hz physics kernel and return keyframes + receipt.',
  control: 'Control the live simulation or robot safety actions (play, pause, reset, stop arms, home arms).',
};

const ANSI_RE = /\x1b\[[0-9;?]*[a-zA-Z]/g;

function charCols(ch: string): number {
  const code = ch.codePointAt(0) ?? 0;
  return code > 0x2e7f ? 2 : 1;
}

function visibleCols(text: string): number {
  let w = 0;
  for (const ch of text.replace(ANSI_RE, '')) w += charCols(ch);
  return w;
}

function truncateAnsi(line: string, maxWidth: number): string {
  if (maxWidth <= 0) return '';
  if (visibleCols(line) <= maxWidth) return line;
  const limit = Math.max(1, maxWidth - 1);
  let out = '';
  let w = 0;
  let i = 0;
  let hasAnsi = false;
  while (i < line.length) {
    if (line[i] === '\x1b' && line[i + 1] === '[') {
      let j = i + 2;
      while (j < line.length && !/[a-zA-Z]/.test(line[j])) j++;
      if (j < line.length) j++;
      out += line.slice(i, j);
      hasAnsi = true;
      i = j;
      continue;
    }
    const cp = line.codePointAt(i)!;
    const ch = String.fromCodePoint(cp);
    const cw = cp > 0x2e7f ? 2 : 1;
    if (w + cw > limit) break;
    out += ch;
    w += cw;
    i += ch.length;
  }
  return out + '…' + (hasAnsi ? '\x1b[0m' : '');
}

function wrapPlain(text: string, maxWidth: number): string[] {
  if (maxWidth <= 4) return [text.slice(0, Math.max(1, maxWidth))];
  const out: string[] = [];
  for (const raw of text.split('\n')) {
    if (!raw) {
      out.push('');
      continue;
    }
    let cur = '';
    let w = 0;
    for (const ch of raw) {
      const cw = charCols(ch);
      if (w + cw > maxWidth && cur) {
        out.push(cur);
        cur = ch;
        w = cw;
      } else {
        cur += ch;
        w += cw;
      }
    }
    if (cur) out.push(cur);
  }
  return out;
}

function makeLinesComponent(build: (width: number) => string[]) {
  return {
    render(width: number): string[] {
      const safeW = Math.max(10, width);
      return build(safeW).map((l) => truncateAnsi(l, safeW));
    },
    invalidate() {},
  };
}

function compactCallArgs(name: string, args: Record<string, unknown>): string {
  const parts: string[] = [];
  for (const [k, v] of Object.entries(args ?? {})) {
    if (v === undefined) continue;
    if (k === 'code' && typeof v === 'string') {
      const trimmed = v.trim();
      const lines = trimmed.split('\n').length;
      const progMatch = /program\(\s*['"]([^'"]+)['"]\s*\)/.exec(trimmed);
      const skillMatch = /skills\.([a-zA-Z0-9_]+)/.exec(trimmed);
      const label = progMatch?.[1] ?? skillMatch?.[1] ?? trimmed.split('\n')[0].slice(0, 26);
      parts.push(lines > 1 ? `${label} (${lines}L)` : label);
    } else if (k === 'program' && v && typeof v === 'object') {
      const p = v as { name?: string; entry?: string; modes?: Record<string, unknown> };
      const count = p.modes ? Object.keys(p.modes).length : 0;
      parts.push(`${p.name ?? p.entry ?? 'ir'}[${count}m]`);
    } else if (Array.isArray(v)) {
      parts.push(`${k}=[${v.map((n) => (typeof n === 'number' ? Number(n.toFixed(2)) : String(n))).join(',')}]`);
    } else if (typeof v === 'string') {
      parts.push(name === 'control' && k === 'action' ? v : `${k}=${v}`);
    } else {
      parts.push(`${k}=${String(v)}`);
    }
  }
  return parts.join(' · ');
}

function formatCompactHand(label: 'L' | 'R', hand?: Record<string, unknown>): string {
  if (!hand) return `${label}:—`;
  const stop = typeof hand.stopReason === 'string' ? hand.stopReason : 'idle';
  const state = hand.held ? '/held' : hand.contact ? '/touch' : '';
  const ap = typeof hand.apertureM === 'number' ? `/${Math.round(hand.apertureM * 1000)}mm` : '';
  return `${label}:${stop}${state}${ap}`;
}

function formatTokensCompact(count: number): string {
  if (count < 1000) return String(count);
  if (count < 10_000) return `${(count / 1000).toFixed(1)}k`;
  if (count < 1_000_000) return `${Math.round(count / 1000)}k`;
  return `${(count / 1_000_000).toFixed(1)}M`;
}

export function createYmirTeleopTools(client: TeleopClient): ToolDefinition[] {
  return teleopTools.map(({ name, label, description, parameters }) => ({
    name,
    label,
    description,
    promptSnippet: TOOL_SNIPPETS[name],
    parameters,
    async execute(_id, params) {
      if (name === 'observe') return receiptToToolResult(await client.observe(params as ObserveRequest));
      if (name === 'compile') {
        const res = await client.compile(params as CompileRequest);
        return { content: [{ type: 'text', text: JSON.stringify(res) }], details: res };
      }
      if (name === 'exec') return receiptToToolResult(await client.exec(params as ExecRequest));
      return receiptToToolResult(await client.control(params as ControlRequest));
    },
    renderCall(args, theme) {
      const summary = compactCallArgs(name, (args ?? {}) as Record<string, unknown>);
      return makeLinesComponent(() => [
        summary ? `${theme.bold(theme.fg('toolTitle', name))} ${theme.fg('muted', summary)}` : theme.bold(theme.fg('toolTitle', name)),
      ]);
    },
    renderResult(result, options, theme) {
      if (options.isPartial) {
        return makeLinesComponent(() => [theme.fg('muted', 'running…')]);
      }
      const details = result.details as Record<string, unknown> | undefined;
      if (!details) {
        const rawText = result.content.find((c) => c.type === 'text');
        const txt = rawText && rawText.type === 'text' ? rawText.text : '';
        return makeLinesComponent((w) => wrapPlain(txt, w).map((l) => theme.fg('toolOutput', l)));
      }

      if (name === 'compile') {
        const res = details as unknown as CompileReply;
        const badge = res.ok ? theme.fg('success', '✓ ok') : theme.fg('error', '✗ error');
        const diags = res.diagnostics ?? [];
        const dur = typeof res.estimatedDurationS === 'number' ? `~${res.estimatedDurationS.toFixed(2)}s` : '';
        const defined = res.definedSkills?.length ? ` · skills=[${res.definedSkills.join(',')}]` : '';
        const head = `${badge}  ${theme.fg('muted', `${diags.length} diag${dur ? ` · ${dur}` : ''}${defined}`)}`;
        const diagLines = (options.expanded ? diags : diags.slice(0, 3)).map((d) => {
          const c = d.severity === 'error' ? 'error' : 'warning';
          return `  ${theme.fg(c, d.code)} ${theme.fg('muted', d.message)}`;
        });
        return makeLinesComponent((w) => {
          const lines = [head, ...diagLines];
          if (options.expanded) {
            lines.push(...wrapPlain(JSON.stringify(res, null, 2), w).map((l) => theme.fg('dim', l)));
          }
          return lines;
        });
      }

      const r = details as unknown as Omit<TeleopReceipt, 'frames'>;
      const badges: string[] = [];
      const ex = r.execution;
      if (ex) {
        const chain = ex.modeHistory?.map((m) => m.mode).join('→') ?? '';
        if (ex.status === 'trapped' && ex.trap) {
          const det = ex.trap.detail ? ` (${ex.trap.detail})` : '';
          badges.push(theme.fg('error', `✗ TRAP ${ex.trap.code}@${ex.trap.mode}${det}`));
        } else if (ex.status === 'rejected') {
          badges.push(theme.fg('error', `✗ rejected:${ex.reason ?? 'invalid'}`));
        } else if (chain) {
          badges.push(theme.fg('success', `✓ ${chain}`));
        }
      } else {
        badges.push(theme.fg('success', '✓ ok'));
      }
      if (r.abortedByDrift) badges.push(theme.fg('warning', '⚠ drift-abort'));
      if (r.goalMet) badges.push(theme.bold(theme.fg('success', '★ goal-met')));

      const framesMeta = r.framesMeta ?? [];
      const camTags = [...new Set(framesMeta.map((f) => (f.camera === 'left_wrist' ? 'W-L' : f.camera === 'right_wrist' ? 'W-R' : 'H')))];
      const frameStr = framesMeta.length ? `${framesMeta.length}f${camTags.length ? `[${camTags.join(',')}]` : ''}` : '';
      const thinkStr = (r.thinkElapsedS ?? 0) >= 0.1 ? `think=${r.thinkElapsedS.toFixed(1)}s` : '';
      const timing = [`t=${(r.simTimeS ?? 0).toFixed(1)}s`, thinkStr, frameStr].filter(Boolean).join(' · ');

      const hands = `${formatCompactHand('L', r.left as Record<string, unknown> | undefined)}  ${formatCompactHand('R', r.right as Record<string, unknown> | undefined)}`;
      const evParts: string[] = [];
      if (r.eventsWhileThinking?.length) {
        evParts.push(theme.fg('warning', `think=[${r.eventsWhileThinking.map((e) => `${e.side}:${e.type}`).join(',')}]`));
      }
      if (r.eventsDuringAction?.length) {
        evParts.push(theme.fg('accent', `[${r.eventsDuringAction.map((e) => `${e.side}:${e.type}`).join(',')}]`));
      }

      const line1 = `${badges.join(' ')} ${theme.fg('muted', timing)}`;
      const line2 = `${theme.fg('toolOutput', hands)}${evParts.length ? '  ' + evParts.join(' ') : ''}`;

      return makeLinesComponent((w) => {
        const lines = [line1, line2];
        if (options.expanded) {
          lines.push(...wrapPlain(JSON.stringify(details, null, 2), w).map((l) => theme.fg('dim', l)));
        }
        return lines;
      });
    },
  }));
}

function buildYmirVlmModels(activeModel: string, listed?: VlmModelEntry[]) {
  const seen = new Set<string>();
  const out: ReturnType<typeof buildOpenAIProviderModel>[] = [];
  const add = (entry: VlmModelEntry) => {
    const clean = entry.id.trim();
    if (!clean || seen.has(clean)) return;
    seen.add(clean);
    out.push(buildOpenAIProviderModel({ ...entry, id: clean }));
  };
  const activeId = activeModel.trim();
  const activeMatch = activeId ? (listed ?? []).find((m) => m.id.trim() === activeId) : undefined;
  if (activeMatch) add(activeMatch);
  else if (activeId) add({ id: activeId });
  for (const m of listed ?? []) add(m);
  if (out.length === 0) add({ id: 'default', name: 'Ymir VLM' });
  return out;
}

// Standard Pi Coding Agent extension entry point: `pi -e src/agent/ymir-pi-extension.ts`
// Preserves Pi's native coding/file/bash/skill capabilities alongside Ymir's 4 orthogonal System-0 tools,
// dynamic task context injection, Workbench status events, and host-proxied `ymir-vlm` provider registration.
export default function ymirTeleopExtension(pi: ExtensionAPI) {
  const url = process.env.YMIR_TELEOP_URL ?? 'http://127.0.0.1:4318';
  const bridgeToken = process.env.YMIR_BRIDGE_TOKEN;
  const vlmProxyUrl = process.env.YMIR_VLM_PROXY_URL;
  const repoRoot = process.env.YMIR_REPO_ROOT;
  const workspaceDir = process.env.YMIR_WORKSPACE_DIR;
  const client = createHttpTeleopClient(url, bridgeToken);

  let latestStatus: TeleopBridgeStatus = {
    driftPolicy: 'abort',
    model: process.env.YMIR_VLM_MODEL,
  };
  let lastSyncedModel = process.env.YMIR_VLM_MODEL ?? '';
  let lastSyncedModelsKey = '';

  // Reports are posted without waiting, so the host orders them by this. Pi loads the extension again in
  // the same process on `/new`, `/reload`, `/resume` and `/fork`. Starting from a monotonic clock keeps
  // the later session ahead.
  let statusSeq = Number(process.hrtime.bigint() / 1000n);
  let running = false;
  let turns = 0;
  let toolCalls = 0;
  let driftAborts = 0;
  let goalMet = false;
  let serviceTier: AgentServiceTier = 'auto';
  const usage = { input: 0, output: 0, cacheRead: 0, totalTokens: 0 };

  const pushWorkbenchStatus = (modelId?: string) => {
    const totalInput = usage.input + usage.cacheRead;
    const cacheHitRate = totalInput > 0 ? Math.round((usage.cacheRead / totalInput) * 1000) / 1000 : 0;
    void client.emitEvent?.({
      type: 'status',
      seq: ++statusSeq,
      running,
      turns,
      toolCalls,
      driftAborts,
      goalMet,
      cacheHitRate,
      totalTokens: usage.totalTokens,
      ...(modelId ? { model: modelId } : {}),
    });
  };

  if (vlmProxyUrl) {
    const initialModel = process.env.YMIR_VLM_MODEL || 'default';
    pi.registerProvider('ymir-vlm', {
      name: 'Ymir VLM',
      baseUrl: vlmProxyUrl,
      apiKey: 'YMIR_BRIDGE_TOKEN',
      api: 'openai-completions',
      models: buildYmirVlmModels(initialModel),
    });
  }

  const syncFromBridge = async (ctx?: { modelRegistry?: { find(provider: string, id: string): any } }) => {
    const st = await client.status?.();
    if (!st) return;
    latestStatus = { ...latestStatus, ...st };
    if (typeof st.goalMet === 'boolean') goalMet = st.goalMet;

    if (vlmProxyUrl) {
      const desiredModel = st.model?.trim() || lastSyncedModel || 'default';
      const modelsKey = `${desiredModel}|${(st.models ?? []).map((m) => m.id).join(',')}`;
      if (modelsKey !== lastSyncedModelsKey) {
        lastSyncedModelsKey = modelsKey;
        pi.registerProvider('ymir-vlm', {
          name: 'Ymir VLM',
          baseUrl: vlmProxyUrl,
          apiKey: 'YMIR_BRIDGE_TOKEN',
          api: 'openai-completions',
          models: buildYmirVlmModels(desiredModel, st.models),
        });
      }
      if (st.model && st.model.trim() && st.model.trim() !== lastSyncedModel && ctx?.modelRegistry) {
        lastSyncedModel = st.model.trim();
        const found = ctx.modelRegistry.find('ymir-vlm', lastSyncedModel);
        if (found) await pi.setModel(found);
      }
    }
  };

  const wrappedClient: TeleopClient = {
    async observe(req) {
      toolCalls++;
      const r = await client.observe(req);
      if (r.goalMet) goalMet = true;
      pushWorkbenchStatus();
      return r;
    },
    async compile(req) {
      toolCalls++;
      const r = await client.compile(req);
      pushWorkbenchStatus();
      return r;
    },
    async exec(req) {
      toolCalls++;
      const r = await client.exec({
        ...req,
        driftPolicy: req.driftPolicy ?? latestStatus.driftPolicy,
      });
      if (r.abortedByDrift) driftAborts++;
      if (r.goalMet) goalMet = true;
      pushWorkbenchStatus();
      return r;
    },
    async control(req) {
      toolCalls++;
      const r = await client.control(req);
      if (r.goalMet) goalMet = true;
      pushWorkbenchStatus();
      return r;
    },
  };

  for (const tool of createYmirTeleopTools(wrappedClient)) {
    pi.registerTool(tool);
  }

  pi.on('before_provider_request', (event) => {
    if (serviceTier === 'auto') return undefined;
    const activeId = latestStatus.model?.trim();
    const advertised = activeId
      ? latestStatus.models?.find((m) => m.id === activeId)?.serviceTiers
      : undefined;
    return applyServiceTierToPayload(event.payload, serviceTier, advertised);
  });

  pi.on('session_start', async (_ev, ctx) => {
    await syncFromBridge(ctx);
    if (ctx.hasUI && workspaceDir) {
      ctx.ui.setHeader((_tui, theme) =>
        makeLinesComponent(() => [
          `${theme.bold(theme.fg('accent', 'ymir · pi'))}  ${theme.fg('muted', 'sandbox (repo ro)')}`,
          theme.fg('dim', '/run · /speed · shift+tab think · ctrl+o expand'),
        ]),
      );
      ctx.ui.setFooter((_tui, theme) =>
        makeLinesComponent((width) => {
          const cu = ctx.getContextUsage();
          const win = cu?.contextWindow ?? ctx.model?.contextWindow ?? 0;
          const pct = cu && cu.percent !== null ? `${cu.percent.toFixed(0)}%` : '0%';
          const ctxStr = win ? `${pct}/${formatTokensCompact(win)}` : '';
          const modelStr = ctx.model?.id ?? latestStatus.model ?? '';
          const think = pi.getThinkingLevel();
          const thinkTag = think && think !== 'off' ? think : '';
          const speedTag = serviceTier !== 'auto' ? serviceTier : '';
          const right = theme.fg('dim', [ctxStr, modelStr, thinkTag, speedTag].filter(Boolean).join(' · '));
          const rightW = visibleCols(right);
          const maxLeft = width - rightW - 2;
          if (maxLeft >= 8) {
            const task = latestStatus.taskName?.trim();
            const rawLeft = task ? `sandbox · ${task}` : 'sandbox';
            const left = theme.fg('muted', truncateAnsi(rawLeft, maxLeft));
            const gap = Math.max(1, width - visibleCols(left) - rightW);
            return [left + ' '.repeat(gap) + right];
          }
          return [right || theme.fg('muted', 'sandbox')];
        }),
      );
    }
    pushWorkbenchStatus(ctx.model?.id);
  });

  pi.on('before_agent_start', async (event, ctx) => {
    await syncFromBridge(ctx);
    const taskPrompt = latestStatus.prompt?.trim() || latestStatus.taskName?.trim() || 'Complete the manipulation task cleanly and safely.';
    const driftPolicy: DriftPolicy = latestStatus.driftPolicy === 'continue' ? 'continue' : 'abort';
    const ymirPrompt = buildTeleopSystemPrompt(taskPrompt, driftPolicy, true);
    const sandboxNotes: string[] = [];
    if (workspaceDir || repoRoot) {
      sandboxNotes.push(
        '## Sandbox Environment',
        workspaceDir ? `- Writable workspace: \`${workspaceDir}\` (your current working directory). Write scripts, IR programs, and notes here.` : '',
        repoRoot ? `- Repository (read-only): \`${repoRoot}\` (symlinked at \`./repo\`). You can inspect source files and run Ymir compilation/validation commands, but cannot modify repository files or access host files outside the sandbox.` : '',
      );
    }
    if (latestStatus.customInstructions?.trim()) {
      sandboxNotes.push('## Custom Instructions', latestStatus.customInstructions.trim());
    }
    const extra = sandboxNotes.filter(Boolean).join('\n');
    return {
      systemPrompt: [event.systemPrompt, ymirPrompt, extra].filter(Boolean).join('\n\n'),
    };
  });

  pi.on('agent_start', (_ev, ctx) => {
    running = true;
    pushWorkbenchStatus(ctx.model?.id);
  });

  pi.on('turn_start', (_ev, ctx) => {
    turns++;
    pushWorkbenchStatus(ctx.model?.id);
  });

  pi.on('message_end', (ev, ctx) => {
    const msg = ev.message as {
      role?: string;
      usage?: { input?: number; output?: number; cacheRead?: number; totalTokens?: number };
    };
    if (msg?.role === 'assistant' && msg.usage) {
      usage.input += msg.usage.input ?? 0;
      usage.output += msg.usage.output ?? 0;
      usage.cacheRead += msg.usage.cacheRead ?? 0;
      usage.totalTokens += msg.usage.totalTokens ?? 0;
      pushWorkbenchStatus(ctx.model?.id);
    }
  });

  pi.on('agent_end', (_ev, ctx) => {
    running = false;
    pushWorkbenchStatus(ctx.model?.id);
  });

  pi.on('model_select', (ev) => {
    lastSyncedModel = ev.model.id;
    void client.emitEvent?.({ type: 'model_select', model: ev.model.id });
    pushWorkbenchStatus(ev.model.id);
  });

  pi.registerCommand('run', {
    description: 'Start solving the active Ymir task step by step',
    async handler(_args, ctx) {
      await syncFromBridge(ctx);
      const goal = latestStatus.prompt?.trim() || latestStatus.taskName?.trim() || 'the active task';
      pi.sendUserMessage(runPrompt(goal));
    },
  });

  pi.registerCommand('speed', {
    description: `Set provider service_tier: /speed ${agentServiceTiers.join('|')}`,
    getArgumentCompletions(prefix) {
      const p = prefix.trim().toLowerCase();
      const activeId = latestStatus.model?.trim();
      const advertised = activeId
        ? (latestStatus.models?.find((m) => m.id === activeId)?.serviceTiers ?? [])
        : [];
      const ordered = [...new Set(['auto', ...advertised, ...agentServiceTiers])];
      return ordered
        .filter((t) => !p || t.startsWith(p))
        .map((t) => ({
          value: t,
          label: advertised.includes(t) ? `${t} (model)` : t,
        }));
    },
    async handler(args, ctx) {
      const arg = args.trim().toLowerCase();
      if (!arg) {
        ctx.ui.notify(`Current speed tier: ${serviceTier}`, 'info');
        return;
      }
      if (!isAgentServiceTier(arg)) {
        ctx.ui.notify(`Usage: /speed ${agentServiceTiers.join(' | ')}`, 'warning');
        return;
      }
      serviceTier = arg;
      ctx.ui.notify(`Speed tier set to ${serviceTier}`, 'info');
    },
  });

  pi.registerCommand('reasoning', {
    description: `Set thinking level: /reasoning ${agentReasoningLevels.join('|')}`,
    getArgumentCompletions(prefix) {
      const p = prefix.trim().toLowerCase();
      return agentReasoningLevels
        .filter((l) => !p || l.startsWith(p))
        .map((l) => ({ value: l, label: l }));
    },
    async handler(args, ctx) {
      const arg = args.trim().toLowerCase();
      if (!arg) {
        ctx.ui.notify(`Current thinking level: ${pi.getThinkingLevel()}`, 'info');
        return;
      }
      if (!isAgentReasoningLevel(arg)) {
        ctx.ui.notify(`Usage: /reasoning ${agentReasoningLevels.join(' | ')}`, 'warning');
        return;
      }
      pi.setThinkingLevel(arg === 'auto' ? 'off' : arg);
      ctx.ui.notify(`Thinking level set to ${pi.getThinkingLevel()}`, 'info');
    },
  });

  pi.registerCommand('policy', {
    description: 'Switch drift policy: /policy continue | abort',
    async handler(args, ctx) {
      const arg = args.trim();
      if (arg !== 'continue' && arg !== 'abort') {
        ctx.ui.notify('Usage: /policy continue | abort', 'warning');
        return;
      }
      latestStatus.driftPolicy = arg;
      await client.action?.('/set_policy', { driftPolicy: arg });
      ctx.ui.notify(`Drift policy set to ${arg}`, 'info');
    },
  });

  pi.registerCommand('pause', {
    description: 'Pause the live Ymir simulation',
    async handler(_args, ctx) {
      await client.action?.('/pause');
      ctx.ui.notify('Simulation paused', 'info');
    },
  });

  pi.registerCommand('play', {
    description: 'Resume the live Ymir simulation',
    async handler(_args, ctx) {
      await client.action?.('/resume');
      ctx.ui.notify('Simulation playing', 'info');
    },
  });

  pi.registerCommand('home', {
    description: 'Home both robot arms in joint space',
    async handler(_args, ctx) {
      await client.action?.('/home');
      ctx.ui.notify('Homing both arms', 'info');
    },
  });

  pi.registerCommand('reset-sim', {
    description: 'Reset the active Ymir simulation episode',
    async handler(_args, ctx) {
      goalMet = false;
      await client.action?.('/reset');
      pushWorkbenchStatus(ctx.model?.id);
      ctx.ui.notify('Episode reset', 'info');
    },
  });
}

export function buildTeleopSystemPrompt(taskPrompt: string, driftPolicy: DriftPolicy, includeSkill = true) {
  return [
    'You are an embodied humanoid robot manipulation engineer operating a dual-arm dexterous robot (Ymir: 2x7-DOF Rokae arms + 2x20-DOF Wuji hands) via Physical System 0 (`ymir-ir@1`).',
    '',
    '## Asynchronous Real-Time World',
    '- The 600Hz physics simulation runs CONTINUOUSLY in real time while you think. Control guards (self-collision CBF, support invariants, slip monitor) execute on the kernel.',
    '- Every `observe` / `exec` / `control` receipt includes `thinkElapsedS`, `eventsWhileThinking`, `eventsDuringAction`, `execution` (modeHistory + physical trap stack trace), and event-pinned keyframes.',
    '- YOU choose `frames` (1..8) per call: 1-2 for calm moves, 3-5 for contact probing, grasping, lifting, or dynamic motion.',
    driftPolicy === 'abort'
      ? '- Drift Policy = ABORT: if a critical event (`slipped`, `support_lost`, `timeout`, `collision`, `stall`, `unreachable`) happened while you were thinking, stale `exec` calls abort safely (`abortedByDrift: true`) with fresh frames.'
      : '- Drift Policy = CONTINUE: commands run immediately and `eventsWhileThinking` are highlighted alongside fresh frames.',
    '',
    '## Visual & Spatial Guide',
    '- Head camera images include a 0..1000 coordinate grid (`u` left->right, `v` top->bottom) and cyan `L` / orange `R` fingertip markers (red at limit).',
    '- Use `left` hand for `u <= 520`, `right` hand for `u >= 480`, or `side: "coop"` for rigid bimanual carry.',
    '- Check `goalMet` in every response. Stop immediately once `goalMet` is `true` and report concisely.',
    '',
    manipulationGuide,
    ...(includeSkill ? ['', manipulationSkill.trim()] : []),
    '',
    '## Current Task Goal',
    taskPrompt || 'Complete the manipulation task cleanly and safely.',
  ].join('\n');
}

export interface RunPiAgentOptions {
  session: TeleopSession;
  modelId?: string;
  baseUrl?: string;
  apiKey?: string;
  reasoning?: AgentReasoningLevel;
  serviceTier?: AgentServiceTier;
  maxTurns?: number;
  recordPath?: string;
  onEvent?: (event: { type: string; turn?: number; tool?: string; text?: string; goalMet?: boolean }) => void;
}

export interface PiAgentRunReport {
  model: string;
  reasoning: AgentReasoningLevel;
  serviceTier: AgentServiceTier;
  driftPolicy: DriftPolicy;
  taskName: string;
  prompt: string;
  seed: number;
  success: boolean;
  turns: number;
  toolCalls: number;
  avgFramesPerCall: number;
  wallSeconds: number;
  simSeconds: number;
  goalMetAtS?: number;
  driftAborts: number;
  eventsWhileThinkingCount: number;
  usage: {
    input: number;
    output: number;
    cacheRead: number;
    cacheWrite: number;
    totalTokens: number;
    cacheHitRate: number;
  };
  finalText: string;
  recordPath?: string;
  sessionMetrics: TeleopSessionMetrics;
  timeline: {
    turn: number;
    tool: string;
    compileOk?: boolean;
    diagnostics?: CompileReply['diagnostics'];
    execution?: TeleopReceipt['execution'];
    simTimeS: number;
    thinkElapsedS: number;
    frames: number;
    executed: boolean;
    abortedByDrift: boolean;
    eventsWhileThinking: string[];
    eventsDuringAction: string[];
    goalMet: boolean;
  }[];
}

// Headless Pi Coding Agent runner against a live TeleopSession with KV-cache preservation.
export async function runPiTeleopAgent(opts: RunPiAgentOptions): Promise<PiAgentRunReport> {
  const apiKey = opts.apiKey ?? process.env.YMIR_AGENT_API_KEY ?? process.env.OPENAI_API_KEY ?? process.env.DEEPSEEK_API_KEY;
  if (!apiKey) {
    throw new Error('Missing API key (set YMIR_AGENT_API_KEY, OPENAI_API_KEY, or DEEPSEEK_API_KEY).');
  }
  const modelId = opts.modelId ?? process.env.YMIR_AGENT_MODEL ?? 'gpt-4o';
  const baseUrl = opts.baseUrl ?? process.env.YMIR_AGENT_BASE_URL ?? 'https://api.openai.com/v1';
  const reasoning: AgentReasoningLevel = opts.reasoning ?? 'auto';
  const serviceTier: AgentServiceTier = opts.serviceTier ?? 'auto';
  const maxTurns = opts.maxTurns ?? 25;

  const authStorage = AuthStorage.inMemory();
  authStorage.setRuntimeApiKey('ymir-provider', apiKey);
  const modelRegistry = ModelRegistry.inMemory(authStorage);
  modelRegistry.registerProvider('ymir-provider', {
    baseUrl,
    api: 'openai-completions',
    apiKey: 'YMIR_AGENT_API_KEY',
    models: [
      buildOpenAIProviderModel(
        { id: modelId, name: modelId, reasoning: reasoning !== 'auto' },
        { omitOffEffort: reasoning === 'auto' },
      ),
    ],
  });
  const model = modelRegistry.find('ymir-provider', modelId);
  if (!model) throw new Error(`Failed to register model ${modelId}`);

  const settingsManager = SettingsManager.inMemory({
    compaction: { enabled: false },
  });
  const systemPrompt = buildTeleopSystemPrompt(opts.session.prompt, opts.session.driftPolicy);
  const loader = new DefaultResourceLoader({
    cwd: process.cwd(),
    agentDir: getAgentDir(),
    settingsManager,
    noExtensions: true,
    noSkills: true,
    noPromptTemplates: true,
    noThemes: true,
    systemPromptOverride: () => systemPrompt,
  });
  await loader.reload();

  const timeline: PiAgentRunReport['timeline'] = [];
  let turns = 0;
  let toolCalls = 0;
  let finalText = '';
  const usage = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0 };

  const recordReceipt = (tool: string, r: TeleopReceipt) => {
    timeline.push({
      turn: turns,
      tool,
      execution: r.execution,
      simTimeS: r.simTimeS,
      thinkElapsedS: r.thinkElapsedS,
      frames: r.frames.length,
      executed: r.executed,
      abortedByDrift: r.abortedByDrift,
      eventsWhileThinking: r.eventsWhileThinking.map((e) => `${e.side}:${e.type}`),
      eventsDuringAction: r.eventsDuringAction.map((e) => `${e.side}:${e.type}`),
      goalMet: r.goalMet,
    });
    opts.onEvent?.({ type: 'tool', turn: turns, tool, goalMet: r.goalMet });
  };

  const trackedClient: TeleopClient = {
    async observe(req) {
      toolCalls++;
      const r = await opts.session.observe(req);
      recordReceipt('observe', r);
      return r;
    },
    async compile(req) {
      toolCalls++;
      const res = await opts.session.compile(req);
      const m = opts.session.metrics();
      timeline.push({
        turn: turns,
        tool: 'compile',
        compileOk: res.ok,
        ...(res.diagnostics.length > 0 && { diagnostics: res.diagnostics }),
        simTimeS: m.simTimeS,
        thinkElapsedS: 0,
        frames: 0,
        executed: false,
        abortedByDrift: false,
        eventsWhileThinking: [],
        eventsDuringAction: [],
        goalMet: m.goalMet,
      });
      opts.onEvent?.({ type: 'tool', turn: turns, tool: res.ok ? 'compile' : 'compile(err)', goalMet: m.goalMet });
      return res;
    },
    async exec(req) {
      toolCalls++;
      const r = await opts.session.exec(req);
      recordReceipt('exec', r);
      return r;
    },
    async control(req) {
      toolCalls++;
      const r = await opts.session.control(req);
      recordReceipt('control', r);
      return r;
    },
  };

  const { session: piSession } = await createAgentSession({
    model,
    thinkingLevel: reasoning === 'auto' ? 'off' : reasoning,
    authStorage,
    modelRegistry,
    settingsManager,
    resourceLoader: loader,
    sessionManager: SessionManager.inMemory(),
    noTools: 'builtin',
    customTools: createYmirTeleopTools(trackedClient),
  });

  if (serviceTier !== 'auto') {
    const prevOnPayload = piSession.agent.onPayload;
    piSession.agent.onPayload = async (payload, m) => {
      const next = prevOnPayload ? await prevOnPayload(payload, m) : payload;
      return applyServiceTierToPayload(next ?? payload, serviceTier);
    };
  }

  const startedWall = performance.now();
  let abortedForLimit = false;
  let lastError: string | undefined;

  piSession.subscribe((ev) => {
    if (ev.type === 'turn_start') {
      turns++;
      opts.onEvent?.({ type: 'turn_start', turn: turns });
      if (turns > maxTurns && !abortedForLimit) {
        abortedForLimit = true;
        void piSession.abort();
      }
    } else if (ev.type === 'message_end' && ev.message.role === 'assistant') {
      if (ev.message.stopReason === 'error' && ev.message.errorMessage) {
        lastError = ev.message.errorMessage;
      }
      const u = ev.message.usage;
      if (u) {
        usage.input += u.input ?? 0;
        usage.output += u.output ?? 0;
        usage.cacheRead += u.cacheRead ?? 0;
        usage.cacheWrite += u.cacheWrite ?? 0;
        usage.totalTokens += u.totalTokens ?? 0;
      }
      for (const block of ev.message.content) {
        if (block.type === 'text' && block.text.trim()) {
          finalText = block.text.trim();
        }
      }
      opts.onEvent?.({ type: 'assistant', turn: turns, text: finalText });
    }
  });

  try {
    await piSession.prompt(runPrompt(opts.session.prompt || opts.session.taskName));
    if (lastError && !abortedForLimit) {
      throw new Error(`Model error: ${lastError}`);
    }
  } catch (err) {
    if (!abortedForLimit) throw err;
  } finally {
    piSession.dispose();
  }

  if (opts.recordPath) {
    const rec = opts.session.snapshotRecording();
    await Bun.write(opts.recordPath, JSON.stringify(rec));
  }

  const m = opts.session.metrics();
  const totalInput = usage.input + usage.cacheRead;
  const cacheHitRate = totalInput > 0 ? Math.round((usage.cacheRead / totalInput) * 1000) / 1000 : 0;
  const totalCalls = Math.max(1, m.observeCalls + m.actionCalls);

  return {
    model: modelId,
    reasoning,
    serviceTier,
    driftPolicy: m.driftPolicy,
    taskName: m.taskName,
    prompt: m.prompt,
    seed: m.seed,
    success: m.goalMet,
    turns,
    toolCalls,
    avgFramesPerCall: Math.round((m.framesReturned / totalCalls) * 100) / 100,
    wallSeconds: Math.round(((performance.now() - startedWall) / 1000) * 100) / 100,
    simSeconds: m.simTimeS,
    ...(m.goalMetAtS !== undefined && { goalMetAtS: m.goalMetAtS }),
    driftAborts: m.driftAborts,
    eventsWhileThinkingCount: m.eventsWhileThinkingCount,
    usage: { ...usage, cacheHitRate },
    finalText,
    ...(opts.recordPath && { recordPath: opts.recordPath }),
    sessionMetrics: m,
    timeline,
  };
}
