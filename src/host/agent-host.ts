import type { ServerWebSocket } from 'bun';
import { join } from 'node:path';
import packageJson from '../../package.json';
import { BackendRefusal, PI, type LeaseTool } from '../agent/lease';
import { createMcpHandler } from '../agent/mcp';
import { agentSkill } from '../agent/skill';
import { InputError, isObject } from '../sim/contract';
import {
  createSandboxSession,
  detectSandboxKind,
  type SandboxModelSpec,
  type SandboxSession,
} from './agent-sandbox';
import { root as ymirRoot } from './local';
import { remotePolicyOrchestratePaths } from '../policy/remote-policy/registry';
import { createRemotePolicyOrchestrateHub, type RemotePolicyOrchestrateWsData } from './remote-policy-orchestrator-ws';
import { listVlmModels, ProxyHttpError, resolveProxyTarget, savedVlmConfig, type ServerVlmConfig } from './vlm';
import { TabControl, workbenchBackend } from './workbench-backend';

export interface AgentBridgeWsData {
  kind: 'agent-bridge';
  bridgeId: string;
}

export interface AgentPtyWsData {
  kind: 'agent-pty';
  bridgeId: string;
  cols: number;
  rows: number;
  sessionId?: string;
}

export type AgentWsData = AgentBridgeWsData | AgentPtyWsData | RemotePolicyOrchestrateWsData;

interface PendingRpc {
  resolve(value: unknown): void;
  reject(error: Error): void;
  timer: ReturnType<typeof setTimeout>;
}

interface BridgeVlmState {
  model?: string;
  models?: SandboxModelSpec[];
}

interface BridgeTaskState {
  taskName: string;
  prompt: string;
  driftPolicy: 'continue' | 'abort';
  tableTopM: number;
  paused: boolean;
  goalMet: boolean;
  customInstructions?: string;
}

interface PtyRuntime {
  id: string;
  bridge: BridgeSession;
  ws: ServerWebSocket<AgentPtyWsData>;
  sandbox: SandboxSession;
  proc: ReturnType<typeof Bun.spawn>;
  closed: boolean;
}

interface BridgeSession {
  id: string;
  token: string;
  ws: ServerWebSocket<AgentBridgeWsData>;
  pending: Map<string, PendingRpc>;
  vlm: BridgeVlmState;
  task: BridgeTaskState;
  ptys: Set<PtyRuntime>;
  control: TabControl;
  // The highest `seq` of Pi's status reports.
  statusSeq: number;
  workspaceDir?: string;
}

const RPC_TIMEOUT_MS = 120_000;
const MAX_VLM_BODY_BYTES = 24 * 1024 * 1024;

/** The skill of the host that serves MCP at `mcpUrl`, as Markdown. */
export function skillResponse(request: Request, mcpUrl: string): Response {
  if (request.method !== 'GET') return new Response(null, { status: 405 });
  return new Response(agentSkill(mcpUrl), {
    headers: { 'Cache-Control': 'no-store', 'Content-Type': 'text/markdown; charset=utf-8' },
  });
}

export type AgentHttpResult = Response | 'upgraded' | undefined;

export interface AgentHost {
  handleHttp(
    request: Request,
    url: URL,
    host: string,
    upgrade: (request: Request, data: AgentWsData) => boolean,
  ): Promise<AgentHttpResult>;
  ws: {
    open(ws: ServerWebSocket<AgentWsData>): void;
    message(ws: ServerWebSocket<AgentWsData>, message: string | Buffer): void;
    close(ws: ServerWebSocket<AgentWsData>): void;
  };
  mcp: { fetch(request: Request): Promise<Response>; close(): void };
  closeAll(): void;
}

export function createAgentHost(
  getPort: () => number,
  options?: {
    cwd?: string;
    fetcher?: typeof fetch;
    vlm?: ServerVlmConfig;
    // What answers `/mcp` on this host.
    mcp?: 'workbench' | 'session' | 'none';
    // For tests. All have a default.
    leaseIdleMs?: number;
    rpcTimeoutMs?: number;
    bridgeToken?: () => string;
    sandbox?: typeof createSandboxSession;
  },
): AgentHost {
  const serverToken = `${crypto.randomUUID()}-${crypto.randomUUID()}`;
  const hostCwd = options?.cwd ?? process.cwd();
  const fetcher = options?.fetcher ?? fetch;
  const serverVlm = options?.vlm;
  const rpcTimeoutMs = options?.rpcTimeoutMs ?? RPC_TIMEOUT_MS;
  const nextBridgeToken = options?.bridgeToken ?? (() => `${crypto.randomUUID()}-${crypto.randomUUID()}`);
  const makeSandbox = options?.sandbox ?? createSandboxSession;
  const bridges = new Map<string, BridgeSession>();
  const ptyByWs = new Map<ServerWebSocket<AgentPtyWsData>, PtyRuntime>();
  const openPtyWs = new Set<ServerWebSocket<AgentPtyWsData>>();
  const ptyStartSeq = new Map<ServerWebSocket<AgentPtyWsData>, number>();

  const piCliPath = join(ymirRoot, 'node_modules/@mariozechner/pi-coding-agent/dist/cli.js');
  const extensionPath = join(ymirRoot, 'src/agent/ymir-pi-extension.ts');

  const noStore = { 'Cache-Control': 'no-store' };

  const mcpUrl = () => `http://127.0.0.1:${getPort()}/mcp`;
  // The MCP sessions that lost control, on whichever tab. A reload makes a new tab, and the mark holds there too.
  const lapsed = new Set<string>();
  const mcp = createMcpHandler(
    workbenchBackend(() => [...bridges.values()].map((bridge) => bridge.control), lapsed, getPort),
    { version: packageJson.version, mcpUrl },
  );
  const orchestrateHub = createRemotePolicyOrchestrateHub({ serverVlm, fetcher });

  const callBrowser = (bridge: BridgeSession, method: string, params: unknown): Promise<unknown> => {
    const id = crypto.randomUUID();
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        bridge.pending.delete(id);
        reject(new Error(`Browser teleop RPC "${method}" timed out`));
      }, rpcTimeoutMs);
      bridge.pending.set(id, { resolve, reject, timer });
      try {
        bridge.ws.send(JSON.stringify({ type: 'rpc_req', id, method, params }));
      } catch (err) {
        clearTimeout(timer);
        bridge.pending.delete(id);
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  };

  const stopPty = (pty: PtyRuntime) => {
    if (pty.closed) return;
    pty.closed = true;
    const { bridge } = pty;
    bridge.ptys.delete(pty);
    // A Pi that is stopped in a turn does not report the turn's end.
    if (bridge.ptys.size === 0) bridge.control.setPiRunning(false);
    ptyByWs.delete(pty.ws);
    try {
      pty.proc.terminal?.close();
    } catch {}
    try {
      pty.proc.kill();
    } catch {}
    pty.sandbox.cleanup();
  };

  const startPtyForWs = async (ws: ServerWebSocket<AgentPtyWsData>, bridge: BridgeSession) => {
    const startSeq = (ptyStartSeq.get(ws) ?? 0) + 1;
    ptyStartSeq.set(ws, startSeq);
    const existing = ptyByWs.get(ws);
    if (existing) stopPty(existing);

    const saved = serverVlm ? undefined : await savedVlmConfig().catch(() => undefined);
    const activeModel =
      bridge.vlm.model || serverVlm?.roles?.agent || serverVlm?.model || saved?.roles?.agent || saved?.model || 'default';
    let models = bridge.vlm.models;
    if ((!models || models.length === 0) && serverVlm) {
      models = await listVlmModels(serverVlm.baseUrl, serverVlm.apiKey, undefined, fetcher).catch(() => undefined);
      if (models?.length) bridge.vlm.models = models;
    }
    if (!openPtyWs.has(ws) || ptyStartSeq.get(ws) !== startSeq || bridges.get(bridge.id) !== bridge) return;
    const sessionId = `${Date.now().toString(36)}-${crypto.randomUUID().slice(0, 6)}`;

    let sandbox: SandboxSession;
    try {
      sandbox = makeSandbox({
        sessionId,
        serverPort: getPort(),
        bridgeId: bridge.id,
        bridgeToken: bridge.token,
        repoRoots: [hostCwd, ymirRoot],
        modelId: activeModel,
        models,
        extensionPath,
        piCliPath,
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      ws.send(JSON.stringify({ type: 'error', message }));
      ws.close(1011, message.slice(0, 100));
      return;
    }

    bridge.workspaceDir = sandbox.workspaceDir;

    const proc = Bun.spawn(sandbox.command, {
      cwd: sandbox.cwd,
      env: sandbox.env,
      terminal: {
        cols: Math.max(20, Math.min(300, ws.data.cols || 80)),
        rows: Math.max(5, Math.min(120, ws.data.rows || 24)),
        data(_term, chunk) {
          if (pty.closed) return;
          try {
            ws.sendBinary(chunk);
          } catch {}
        },
      },
    });

    const pty: PtyRuntime = {
      id: sessionId,
      bridge,
      ws,
      sandbox,
      proc,
      closed: false,
    };
    ptyByWs.set(ws, pty);
    bridge.ptys.add(pty);
    bridge.statusSeq = 0;

    try {
      ws.send(
        JSON.stringify({
          type: 'ready',
          sessionId,
          sandbox: sandbox.kind,
          workspaceDir: sandbox.workspaceDir,
          repoRoot: sandbox.repoRoot,
        }),
      );
    } catch {}

    void proc.exited.then((code) => {
      if (pty.closed) return;
      stopPty(pty);
      try {
        ws.send(JSON.stringify({ type: 'exit', code }));
      } catch {}
    });
  };

  const authorizeBridgeHttp = (request: Request, bridgeId: string): BridgeSession | Response => {
    const bridge = bridges.get(bridgeId);
    if (!bridge) return Response.json({ error: 'Unknown or disconnected browser bridge' }, { status: 404, headers: noStore });
    const auth = request.headers.get('authorization');
    if (auth !== `Bearer ${bridge.token}`) {
      return Response.json({ error: 'Unauthorized bridge request' }, { status: 401, headers: noStore });
    }
    return bridge;
  };

  const handleTeleopHttp = async (request: Request, bridgeId: string, subPath: string): Promise<Response> => {
    const auth = authorizeBridgeHttp(request, bridgeId);
    if (auth instanceof Response) return auth;
    const bridge = auth;

    if (request.method === 'GET' && subPath === '/status') {
      return Response.json(
        {
          ...bridge.task,
          model: bridge.vlm.model,
          models: bridge.vlm.models ?? [],
          workspaceDir: bridge.workspaceDir,
          repoRoot: hostCwd,
        },
        { headers: noStore },
      );
    }

    if (request.method === 'GET' && subPath === '/vlm-models') {
      const saved = serverVlm ? undefined : await savedVlmConfig().catch(() => undefined);
      const activeModel =
        bridge.vlm.model || serverVlm?.roles?.agent || serverVlm?.model || saved?.roles?.agent || saved?.model || 'default';
      return Response.json(
        {
          model: activeModel,
          models: bridge.vlm.models ?? [],
        },
        { headers: noStore },
      );
    }

    if (request.method === 'POST' && subPath === '/event') {
      const ev = await request.json().catch(() => undefined);
      if (isObject(ev)) {
        if (ev.type === 'status') {
          if (bridge.ptys.size === 0) return Response.json({ ok: true }, { headers: noStore });
          if (typeof ev.seq === 'number') {
            // A later report has overtaken this one.
            if (ev.seq < bridge.statusSeq) return Response.json({ ok: true }, { headers: noStore });
            bridge.statusSeq = ev.seq;
          }
          bridge.control.setPiRunning(Boolean(ev.running));
        }
        // While an MCP session holds, the panel shows that session's status.
        if (ev.type !== 'status' || bridge.control.snapshot().holder?.kind !== 'mcp') {
          try {
            bridge.ws.send(JSON.stringify({ type: 'agent_event', event: ev }));
          } catch {}
        }
      }
      return Response.json({ ok: true }, { headers: noStore });
    }

    if (request.method !== 'POST') return new Response(null, { status: 405 });
    const toolMap: Record<string, LeaseTool> = {
      '/observe': 'observe',
      '/compile': 'compile',
      '/exec': 'exec',
      '/control': 'control',
    };
    // The commands the operator types in Pi's terminal. They take no lease.
    const operatorMap: Record<string, string> = {
      '/pause': 'pause',
      '/resume': 'play',
      '/reset': 'reset',
      '/home': 'home_both',
      '/stop_arms': 'stop_arms',
      '/set_policy': 'set_policy',
    };
    const tool = toolMap[subPath];
    const method = operatorMap[subPath];
    if (!tool && !method) return Response.json({ error: `Unknown teleop route ${subPath}` }, { status: 404, headers: noStore });

    const params = await request.json().catch(() => ({}));
    try {
      if (!tool) bridge.control.requireOperatorRoute();
      const result = await (tool ? bridge.control.call(PI, tool, params) : callBrowser(bridge, method, params));
      return Response.json(result ?? { ok: true }, { headers: noStore });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      const status = err instanceof BackendRefusal ? 409 : 500;
      return Response.json({ error: message }, { status, headers: noStore });
    }
  };

  const handleVlmProxyHttp = async (request: Request, bridgeId: string, subPath: string): Promise<Response> => {
    const auth = authorizeBridgeHttp(request, bridgeId);
    if (auth instanceof Response) return auth;
    const bridge = auth;

    if (request.method === 'GET' && subPath === '/models') {
      try {
        const { baseUrl, apiKey } = await resolveProxyTarget(getPort(), serverVlm);
        const models = await listVlmModels(baseUrl, apiKey, request.signal, fetcher);
        return Response.json(
          {
            object: 'list',
            data: models.map((m) => ({ id: m.id, object: 'model' })),
          },
          { headers: noStore },
        );
      } catch (err) {
        const fallback = bridge.vlm.models ?? (bridge.vlm.model ? [{ id: bridge.vlm.model }] : []);
        if (fallback.length > 0) {
          return Response.json(
            { object: 'list', data: fallback.map((m) => ({ id: m.id, object: 'model' })) },
            { headers: noStore },
          );
        }
        const message = err instanceof Error ? err.message : String(err);
        return Response.json({ error: { message, type: 'proxy_error' } }, { status: 502, headers: noStore });
      }
    }

    if (request.method === 'POST' && subPath === '/chat/completions') {
      const bytes = new Uint8Array(await request.arrayBuffer());
      if (bytes.byteLength > MAX_VLM_BODY_BYTES) {
        return Response.json(
          { error: { message: 'Request body too large', type: 'invalid_request_error' } },
          { status: 413, headers: noStore },
        );
      }
      try {
        const { baseUrl, apiKey } = await resolveProxyTarget(getPort(), serverVlm);
        const headers: Record<string, string> = { 'Content-Type': 'application/json' };
        if (apiKey) headers.Authorization = `Bearer ${apiKey}`;
        const upstream = await fetcher(`${baseUrl}/chat/completions`, {
          method: 'POST',
          headers,
          body: bytes,
          signal: request.signal,
        });
        const resHeaders = new Headers();
        const ct = upstream.headers.get('content-type');
        if (ct) resHeaders.set('content-type', ct);
        resHeaders.set('cache-control', 'no-store');
        return new Response(upstream.body, { status: upstream.status, headers: resHeaders });
      } catch (err) {
        if (err instanceof ProxyHttpError || err instanceof InputError) {
          return Response.json(
            {
              error: {
                message:
                  'VLM endpoint not configured. Open Ymir Settings or run `sim configure vlm` on the host. (' +
                  err.message +
                  ')',
                type: 'configuration_error',
              },
            },
            { status: err instanceof ProxyHttpError ? err.status : 400, headers: noStore },
          );
        }
        const message = err instanceof Error ? err.message : String(err);
        return Response.json({ error: { message, type: 'proxy_error' } }, { status: 502, headers: noStore });
      }
    }

    return Response.json({ error: { message: `Unknown VLM proxy route ${subPath}` } }, { status: 404, headers: noStore });
  };

  return {
    async handleHttp(request, url, host, upgrade) {
      if (!url.pathname.startsWith('/agent/')) return undefined;

      if (url.pathname === '/agent/config') {
        if (request.method !== 'GET') return new Response(null, { status: 405 });
        const origin = request.headers.get('origin');
        if (origin && origin !== 'http://' + host) return new Response(null, { status: 403 });
        const sandbox = detectSandboxKind();
        return Response.json(
          {
            available: sandbox !== 'unsupported',
            sandbox,
            cwd: hostCwd,
            token: serverToken,
            mcp: options?.mcp ?? 'none',
          },
          { headers: noStore },
        );
      }

      if (url.pathname === '/agent/skill.md') {
        if ((options?.mcp ?? 'none') === 'none') return new Response(null, { status: 404 });
        return skillResponse(request, mcpUrl());
      }

      if (url.pathname === '/agent/bridge') {
        if (request.method !== 'GET') return new Response(null, { status: 405 });
        if (request.headers.get('origin') !== 'http://' + host) return new Response(null, { status: 403 });
        if (url.searchParams.get('token') !== serverToken) return new Response(null, { status: 401 });
        const bridgeId = crypto.randomUUID();
        if (!upgrade(request, { kind: 'agent-bridge', bridgeId })) {
          return new Response(null, { status: 426 });
        }
        return 'upgraded';
      }

      if (url.pathname === '/agent/pty') {
        if (request.method !== 'GET') return new Response(null, { status: 405 });
        if (request.headers.get('origin') !== 'http://' + host) return new Response(null, { status: 403 });
        if (url.searchParams.get('token') !== serverToken) return new Response(null, { status: 401 });
        const bridgeId = url.searchParams.get('bridge') ?? '';
        if (!bridgeId || !bridges.has(bridgeId)) return new Response('Missing or unknown bridge', { status: 400 });
        const cols = Number(url.searchParams.get('cols') ?? 80) || 80;
        const rows = Number(url.searchParams.get('rows') ?? 24) || 24;
        if (!upgrade(request, { kind: 'agent-pty', bridgeId, cols, rows })) {
          return new Response(null, { status: 426 });
        }
        return 'upgraded';
      }

      if (remotePolicyOrchestratePaths().includes(url.pathname)) {
        if (request.method !== 'GET') return new Response(null, { status: 405 });
        if (request.headers.get('origin') !== 'http://' + host) return new Response(null, { status: 403 });
        if (!upgrade(request, { kind: 'remote-policy-orchestrate', sessionId: crypto.randomUUID() })) {
          return new Response(null, { status: 426 });
        }
        return 'upgraded';
      }

      const teleopMatch = /^\/agent\/teleop\/([^/]+)(\/.*)$/.exec(url.pathname);
      if (teleopMatch) {
        return await handleTeleopHttp(request, teleopMatch[1], teleopMatch[2]);
      }

      const vlmMatch = /^\/agent\/vlm\/([^/]+)\/v1(\/.*)$/.exec(url.pathname);
      if (vlmMatch) {
        return await handleVlmProxyHttp(request, vlmMatch[1], vlmMatch[2]);
      }

      return new Response(null, { status: 404 });
    },

    ws: {
      open(ws) {
        if (ws.data.kind === 'remote-policy-orchestrate') {
          orchestrateHub.open(ws as ServerWebSocket<RemotePolicyOrchestrateWsData>);
          return;
        }
        if (ws.data.kind === 'agent-bridge') {
          const bridge: BridgeSession = {
            id: ws.data.bridgeId,
            token: nextBridgeToken(),
            ws: ws as ServerWebSocket<AgentBridgeWsData>,
            pending: new Map(),
            vlm: {},
            task: {
              taskName: '',
              prompt: '',
              driftPolicy: 'abort',
              tableTopM: 0.5,
              paused: true,
              goalMet: false,
            },
            ptys: new Set(),
            statusSeq: 0,
            control: new TabControl(
              {
                send(message) {
                  try {
                    ws.send(JSON.stringify(message));
                  } catch {}
                },
                call: (method, params) => callBrowser(bridge, method, params),
              },
              { lapsed, idleMs: options?.leaseIdleMs },
            ),
          };
          bridges.set(bridge.id, bridge);
          ws.send(JSON.stringify({ type: 'hello', bridgeId: bridge.id }));
          return;
        }
        if (ws.data.kind === 'agent-pty') {
          const bridge = bridges.get(ws.data.bridgeId);
          if (!bridge) {
            ws.close(1008, 'Unknown bridge');
            return;
          }
          const ptyWs = ws as ServerWebSocket<AgentPtyWsData>;
          openPtyWs.add(ptyWs);
          void startPtyForWs(ptyWs, bridge);
        }
      },

      message(ws, message) {
        if (ws.data.kind === 'remote-policy-orchestrate') {
          orchestrateHub.message(ws as ServerWebSocket<RemotePolicyOrchestrateWsData>, message);
          return;
        }
        if (ws.data.kind === 'agent-bridge') {
          const bridge = bridges.get(ws.data.bridgeId);
          if (!bridge || typeof message !== 'string') return;
          let msg: Record<string, unknown>;
          try {
            msg = JSON.parse(message) as Record<string, unknown>;
          } catch {
            return;
          }
          if (msg.type === 'vlm_config') {
            bridge.vlm = {
              model: typeof msg.model === 'string' && msg.model.trim() ? msg.model.trim() : undefined,
              models: Array.isArray(msg.models)
                ? (msg.models as SandboxModelSpec[]).filter((m) => m && typeof m.id === 'string')
                : bridge.vlm.models,
            };
            const activeModel = bridge.vlm.model ?? 'default';
            for (const pty of bridge.ptys) {
              try {
                pty.sandbox.writeModelsConfig(activeModel, bridge.vlm.models);
              } catch {}
            }
            return;
          }
          if (msg.type === 'task_state') {
            bridge.task = {
              taskName: typeof msg.taskName === 'string' ? msg.taskName : bridge.task.taskName,
              prompt: typeof msg.prompt === 'string' ? msg.prompt : bridge.task.prompt,
              driftPolicy: msg.driftPolicy === 'continue' ? 'continue' : 'abort',
              tableTopM: typeof msg.tableTopM === 'number' ? msg.tableTopM : bridge.task.tableTopM,
              paused: typeof msg.paused === 'boolean' ? msg.paused : bridge.task.paused,
              goalMet: typeof msg.goalMet === 'boolean' ? msg.goalMet : bridge.task.goalMet,
              customInstructions:
                typeof msg.customInstructions === 'string' ? msg.customInstructions : bridge.task.customInstructions,
            };
            return;
          }
          if (msg.type === 'rpc_res' && typeof msg.id === 'string') {
            const pending = bridge.pending.get(msg.id);
            if (!pending) return;
            clearTimeout(pending.timer);
            bridge.pending.delete(msg.id);
            if (msg.ok) pending.resolve(msg.result);
            else pending.reject(new Error(typeof msg.error === 'string' ? msg.error : 'Browser RPC failed'));
            return;
          }
          bridge.control.pageMessage(msg.type);
          return;
        }

        if (ws.data.kind === 'agent-pty') {
          const pty = ptyByWs.get(ws as ServerWebSocket<AgentPtyWsData>);
          if (typeof message !== 'string') {
            pty?.proc.terminal?.write(message);
            return;
          }
          let msg: Record<string, unknown>;
          try {
            msg = JSON.parse(message) as Record<string, unknown>;
          } catch {
            pty?.proc.terminal?.write(message);
            return;
          }
          if (msg.type === 'input' && typeof msg.data === 'string') {
            pty?.proc.terminal?.write(msg.data);
          } else if (msg.type === 'resize' && typeof msg.cols === 'number' && typeof msg.rows === 'number') {
            const cols = Math.max(20, Math.min(300, Math.floor(msg.cols)));
            const rows = Math.max(5, Math.min(120, Math.floor(msg.rows)));
            ws.data.cols = cols;
            ws.data.rows = rows;
            pty?.proc.terminal?.resize(cols, rows);
          } else if (msg.type === 'restart') {
            const bridge = bridges.get(ws.data.bridgeId);
            if (bridge) void startPtyForWs(ws as ServerWebSocket<AgentPtyWsData>, bridge);
          } else if (msg.type === 'signal' && msg.signal === 'SIGINT') {
            // Pi interrupts its turn on Escape. Ctrl+C only clears its editor.
            pty?.proc.terminal?.write('\x1b');
          }
        }
      },

      close(ws) {
        if (ws.data.kind === 'remote-policy-orchestrate') {
          orchestrateHub.close(ws as ServerWebSocket<RemotePolicyOrchestrateWsData>);
          return;
        }
        if (ws.data.kind === 'agent-pty') {
          const ptyWs = ws as ServerWebSocket<AgentPtyWsData>;
          openPtyWs.delete(ptyWs);
          ptyStartSeq.delete(ptyWs);
          const pty = ptyByWs.get(ptyWs);
          if (pty) stopPty(pty);
          return;
        }
        if (ws.data.kind === 'agent-bridge') {
          const bridge = bridges.get(ws.data.bridgeId);
          if (!bridge) return;
          bridges.delete(bridge.id);
          for (const p of bridge.pending.values()) {
            clearTimeout(p.timer);
            p.reject(new Error('Browser bridge disconnected'));
          }
          bridge.pending.clear();
          bridge.control.close();
          for (const pty of bridge.ptys) {
            stopPty(pty);
            try {
              pty.ws.close(1000, 'Bridge closed');
            } catch {}
          }
        }
      },
    },

    mcp,

    closeAll() {
      mcp.close();
      orchestrateHub.closeAll();
      for (const bridge of bridges.values()) {
        for (const p of bridge.pending.values()) {
          clearTimeout(p.timer);
          p.reject(new Error('Server shutting down'));
        }
        bridge.pending.clear();
        bridge.control.close();
        for (const pty of bridge.ptys) stopPty(pty);
      }
      bridges.clear();
      ptyByWs.clear();
      openPtyWs.clear();
      ptyStartSeq.clear();
    },
  };
}
