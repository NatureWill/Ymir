import { afterAll, describe, expect, test } from 'bun:test';
import { existsSync, mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAgentHost, type AgentWsData } from '../src/host/agent-host';
import { createSandboxSession, detectSandboxKind } from '../src/host/agent-sandbox';
import { root } from '../src/host/local';

const cleanups: (() => void)[] = [];
afterAll(() => {
  for (const fn of cleanups) {
    try {
      fn();
    } catch {}
  }
});

const sandboxKind = detectSandboxKind();

describe.if(sandboxKind !== 'unsupported')('agent-sandbox OS isolation', () => {
  test('allows workspace writes and read-only repo access, blocks repo writes, host reads, secret env, and external network', async () => {
    const tmpBase = realpathSync(mkdtempSync(join(tmpdir(), 'ymir-sb-unit-')));
    cleanups.push(() => rmSync(tmpBase, { recursive: true, force: true }));
    const workspaceDir = join(tmpBase, 'workspace');

    const localServer = Bun.serve({
      port: 0,
      hostname: '127.0.0.1',
      fetch: () => new Response('ymir-loopback-ok'),
    });
    cleanups.push(() => localServer.stop(true));

    // Create a secret file outside both the repo and workspace to verify host read blocking.
    const hostSecretDir = join(homedir(), '.ymir-sandbox-test-secret-' + crypto.randomUUID().slice(0, 8));
    mkdirSync(hostSecretDir, { recursive: true });
    const hostSecretFile = join(hostSecretDir, 'secret.txt');
    writeFileSync(hostSecretFile, 'TOP_SECRET_HOST_DATA', 'utf8');
    cleanups.push(() => rmSync(hostSecretDir, { recursive: true, force: true }));

    // Temporarily put fake secrets in parent process.env to ensure they never leak into sandbox.env.
    const prevKey = process.env.OPENAI_API_KEY;
    process.env.OPENAI_API_KEY = 'sk-host-secret-must-not-leak';
    let session;
    try {
      session = createSandboxSession({
        sessionId: 'unit-iso',
        serverPort: localServer.port!,
        bridgeId: 'bridge-1',
        bridgeToken: 'bridge-token-1',
        repoRoots: [root],
        workspaceDir,
        modelId: 'test-vlm',
        extensionPath: join(root, 'src/agent/ymir-pi-extension.ts'),
        piCliPath: join(root, 'node_modules/@mariozechner/pi-coding-agent/dist/cli.js'),
      });
    } finally {
      if (prevKey === undefined) delete process.env.OPENAI_API_KEY;
      else process.env.OPENAI_API_KEY = prevKey;
    }
    cleanups.push(() => session.cleanup());

    // 0. Host API keys must never enter sandbox.env.
    expect(session.env.OPENAI_API_KEY).toBeUndefined();
    expect(session.env.DEEPSEEK_API_KEY).toBeUndefined();
    expect(session.env.ANTHROPIC_API_KEY).toBeUndefined();
    expect(session.env.YMIR_BRIDGE_TOKEN).toBe('bridge-token-1');

    // Helper: run an arbitrary command under the exact same sandbox wrapper as Pi.
    const sandboxPrefix =
      session.kind === 'seatbelt'
        ? session.command.slice(0, 3) // ['/usr/bin/sandbox-exec', '-f', profilePath]
        : session.command.slice(0, session.command.indexOf('--') + 1);

    const runInSandbox = async (cmd: string[]) => {
      const proc = Bun.spawn([...sandboxPrefix, ...cmd], {
        cwd: session.cwd,
        env: session.env,
        stdout: 'pipe',
        stderr: 'pipe',
      });
      const [out, err, code] = await Promise.all([
        new Response(proc.stdout).text(),
        new Response(proc.stderr).text(),
        proc.exited,
      ]);
      return { code, out: out.trim(), err: err.trim() };
    };

    // 1. Writing inside workspace succeeds.
    const writeWs = await runInSandbox(['/bin/sh', '-c', 'echo hello > note.txt && cat note.txt']);
    expect(writeWs.code).toBe(0);
    expect(writeWs.out).toBe('hello');

    // 2. Reading repository via ./repo symlink succeeds.
    const readRepo = await runInSandbox(['/bin/sh', '-c', 'head -n 2 repo/package.json']);
    expect(readRepo.code).toBe(0);
    expect(readRepo.out).toContain('ymir-workcell');

    // 3. Writing to repository directly OR through ./repo symlink is blocked by the OS kernel.
    const badRepoFile = join(root, `.sandbox-write-blocked-${crypto.randomUUID().slice(0, 6)}.tmp`);
    const writeRepoDirect = await runInSandbox(['/bin/sh', '-c', `touch "${badRepoFile}"`]);
    expect(writeRepoDirect.code).not.toBe(0);
    expect(existsSync(badRepoFile)).toBe(false);

    const writeRepoSymlink = await runInSandbox(['/bin/sh', '-c', 'touch repo/.sandbox-symlink-blocked.tmp']);
    expect(writeRepoSymlink.code).not.toBe(0);

    // 4. Reading personal files in real $HOME is blocked.
    const readHostSecret = await runInSandbox(['/bin/sh', '-c', `cat "${hostSecretFile}"`]);
    expect(readHostSecret.code).not.toBe(0);
    expect(readHostSecret.out).not.toContain('TOP_SECRET_HOST_DATA');

    // 5. Running Bun compiler/script inside workspace against read-only repo succeeds.
    const bunCompile = await runInSandbox([
      process.execPath,
      '-e',
      'import pkg from "./repo/package.json"; console.log(pkg.name);',
    ]);
    expect(bunCompile.code).toBe(0);
    expect(bunCompile.out).toBe('ymir-workcell');

    // 6. Loopback to the allowed Ymir host port succeeds.
    const netAllowed = await runInSandbox([
      process.execPath,
      '-e',
      `console.log(await (await fetch("http://127.0.0.1:${localServer.port}/")).text())`,
    ]);
    expect(netAllowed.code).toBe(0);
    expect(netAllowed.out).toBe('ymir-loopback-ok');

    if (session.kind === 'seatbelt') {
      // 7. Other localhost ports and external hosts are blocked by Seatbelt.
      const netOtherPort = await runInSandbox([
        process.execPath,
        '-e',
        `await fetch("http://127.0.0.1:${localServer.port! + 1}/")`,
      ]);
      expect(netOtherPort.code).not.toBe(0);

      const netExternal = await runInSandbox([
        process.execPath,
        '-e',
        'await fetch("https://example.com/")',
      ]);
      expect(netExternal.code).not.toBe(0);
    }
  }, 20_000);
});

describe.if(sandboxKind !== 'unsupported')('agent-host PTY + VLM proxy + reverse-RPC bridge', () => {
  test('boots real sandboxed Pi, proxies VLM with host-only key, and round-trips tool calls through bridge WS', async () => {
    // 1. Start a mock OpenAI-compatible SSE upstream VLM server.
    const seenAuths: string[] = [];
    const seenModels: string[] = [];
    const seenPayloads: Record<string, unknown>[] = [];
    let turn = 0;
    const mockVlm = Bun.serve({
      port: 0,
      hostname: '127.0.0.1',
      async fetch(req) {
        const url = new URL(req.url);
        if (url.pathname.endsWith('/models')) {
          return Response.json({ object: 'list', data: [{ id: 'mock-vlm-1', object: 'model' }] });
        }
        if (url.pathname.endsWith('/chat/completions')) {
          seenAuths.push(req.headers.get('authorization') ?? '');
          const body = (await req.json()) as Record<string, unknown>;
          seenPayloads.push(body);
          seenModels.push(typeof body.model === 'string' ? body.model : '');
          const step = turn++;
          const chunks =
            step === 0
              ? [
                  {
                    choices: [
                      {
                        index: 0,
                        delta: {
                          role: 'assistant',
                          tool_calls: [
                            {
                              index: 0,
                              id: 'call_obs_1',
                              type: 'function',
                              function: { name: 'observe', arguments: '{"frames":1}' },
                            },
                          ],
                        },
                        finish_reason: null,
                      },
                    ],
                  },
                  {
                    choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }],
                    usage: { prompt_tokens: 100, completion_tokens: 20, total_tokens: 120 },
                  },
                ]
              : [
                  {
                    choices: [
                      {
                        index: 0,
                        delta: { role: 'assistant', content: 'Observed workspace successfully.' },
                        finish_reason: null,
                      },
                    ],
                  },
                  {
                    choices: [{ index: 0, delta: {}, finish_reason: 'stop' }],
                    usage: { prompt_tokens: 140, completion_tokens: 12, total_tokens: 152 },
                  },
                ];
          const sse = chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join('') + 'data: [DONE]\n\n';
          return new Response(sse, {
            status: 200,
            headers: { 'Content-Type': 'text/event-stream' },
          });
        }
        return new Response('not found', { status: 404 });
      },
    });
    cleanups.push(() => mockVlm.stop(true));

    // 2. Start a minimal host server wired with createAgentHost + host-only VLM startup config.
    let boundPort = 0;
    const agentHost = createAgentHost(() => boundPort, {
      vlm: {
        baseUrl: `http://127.0.0.1:${mockVlm.port}`,
        model: 'mock-vlm-1',
        apiKey: 'sk-real-host-only-key',
        startup: true,
      },
    });
    const server = Bun.serve<AgentWsData>({
      port: 0,
      hostname: '127.0.0.1',
      websocket: {
        open: (ws) => agentHost.ws.open(ws),
        message: (ws, msg) => agentHost.ws.message(ws, msg),
        close: (ws) => agentHost.ws.close(ws),
      },
      async fetch(req, srv) {
        boundPort = srv.port!;
        const host = req.headers.get('host') ?? `127.0.0.1:${boundPort}`;
        const reply = await agentHost.handleHttp(req, new URL(req.url), host, (r, data) => srv.upgrade(r, { data }));
        if (reply === 'upgraded') return;
        return reply ?? new Response('Not found', { status: 404 });
      },
    });
    boundPort = server.port!;
    cleanups.push(() => {
      agentHost.closeAll();
      server.stop(true);
    });

    const origin = `http://127.0.0.1:${boundPort}`;
    const cfg = (await (await fetch(`${origin}/agent/config`)).json()) as {
      available: boolean;
      sandbox: string;
      token: string;
    };
    expect(cfg.available).toBe(true);

    // 3. Connect mock browser bridge WS and handle reverse-RPC `observe`.
    const BunWS = WebSocket as unknown as new (url: string, opts: { headers: Record<string, string> }) => WebSocket;
    const bridgeWs = new BunWS(`ws://127.0.0.1:${boundPort}/agent/bridge?token=${encodeURIComponent(cfg.token)}`, {
      headers: { Origin: origin },
    });
    cleanups.push(() => bridgeWs.close());

    const rpcMethods: string[] = [];
    const agentEvents: Record<string, unknown>[] = [];
    const bridgeId = await new Promise<string>((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('Timed out waiting for bridge hello')), 5000);
      bridgeWs.onmessage = (ev) => {
        const msg = JSON.parse(String(ev.data)) as Record<string, unknown>;
        if (msg.type === 'hello' && typeof msg.bridgeId === 'string') {
          clearTimeout(timer);
          resolve(msg.bridgeId);
          return;
        }
        if (msg.type === 'agent_event' && msg.event && typeof msg.event === 'object') {
          agentEvents.push(msg.event as Record<string, unknown>);
          return;
        }
        if (msg.type === 'rpc_req' && typeof msg.id === 'string' && typeof msg.method === 'string') {
          rpcMethods.push(msg.method);
          bridgeWs.send(
            JSON.stringify({
              type: 'rpc_res',
              id: msg.id,
              ok: true,
              result: {
                simTimeS: 1.5,
                wallElapsedS: 0.1,
                thinkElapsedS: 0.2,
                executed: true,
                abortedByDrift: false,
                driftPolicy: 'abort',
                goalMet: false,
                paused: false,
                eventsWhileThinking: [],
                eventsDuringAction: [],
                left: { stopReason: 'idle', held: false, contact: false },
                right: { stopReason: 'idle', held: false, contact: false },
                framesMeta: [],
                frames: [],
              },
            }),
          );
        }
      };
      bridgeWs.onerror = () => reject(new Error('Bridge WS error'));
    });

    // Send model choice (no URL or API key from browser) and task state over bridge.
    bridgeWs.send(
      JSON.stringify({
        type: 'vlm_config',
        model: 'mock-vlm-1',
        models: [{ id: 'mock-vlm-1', name: 'Mock VLM 1', vision: true }],
      }),
    );
    bridgeWs.send(
      JSON.stringify({
        type: 'task_state',
        taskName: 'push',
        prompt: 'Push the red block across the table.',
        driftPolicy: 'abort',
        tableTopM: 0.5,
        paused: false,
        goalMet: false,
      }),
    );

    // 4. Connect PTY WS to spawn real sandboxed Pi TUI.
    const ptyWs = new BunWS(
      `ws://127.0.0.1:${boundPort}/agent/pty?token=${encodeURIComponent(cfg.token)}&bridge=${encodeURIComponent(bridgeId)}&cols=100&rows=30`,
      { headers: { Origin: origin } },
    );
    ptyWs.binaryType = 'arraybuffer';
    cleanups.push(() => ptyWs.close());

    let ptyText = '';
    const decoder = new TextDecoder();
    await new Promise<void>((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('Timed out waiting for PTY ready')), 10000);
      ptyWs.onmessage = (ev) => {
        if (typeof ev.data === 'string') {
          const msg = JSON.parse(ev.data) as { type?: string };
          if (msg.type === 'ready') {
            clearTimeout(timer);
            resolve();
          }
        } else if (ev.data instanceof ArrayBuffer) {
          ptyText += decoder.decode(new Uint8Array(ev.data), { stream: true });
        }
      };
    });

    // Wait for Pi TUI to finish initializing and draw its Ymir header, then send `/run\r`.
    const bootDeadline = Date.now() + 8000;
    while (Date.now() < bootDeadline && !/ymir · pi|pi v/i.test(ptyText)) {
      await new Promise((r) => setTimeout(r, 100));
    }
    expect(ptyText.length).toBeGreaterThan(80);
    expect(ptyText).not.toContain('Extension issues');
    expect(ptyText).not.toContain('conflicts with built-in');

    // Wait briefly for session_start event to settle, set /reasoning low + /speed priority, then trigger /run!
    await new Promise((r) => setTimeout(r, 400));
    ptyWs.send(JSON.stringify({ type: 'input', data: '/reasoning low\r' }));
    await new Promise((r) => setTimeout(r, 200));
    ptyWs.send(JSON.stringify({ type: 'input', data: '/speed priority\r' }));
    await new Promise((r) => setTimeout(r, 200));
    ptyWs.send(JSON.stringify({ type: 'input', data: '/run\r' }));

    const runDeadline = Date.now() + 15000;
    while (Date.now() < runDeadline && turn < 2) {
      await new Promise((r) => setTimeout(r, 100));
    }

    // Verify full round-trip: real sandboxed Pi -> host VLM proxy (with real key!) -> observe RPC -> final turn!
    expect(turn).toBe(2);
    expect(seenAuths[0]).toBe('Bearer sk-real-host-only-key');
    expect(seenModels[0]).toBe('mock-vlm-1');
    expect(seenPayloads[0].reasoning_effort).toBe('low');
    expect(seenPayloads[0].service_tier).toBe('priority');
    expect(rpcMethods).toContain('observe');
    expect(agentEvents.some((e) => e.type === 'status' && e.running === true)).toBe(true);
  }, 30_000);
});
