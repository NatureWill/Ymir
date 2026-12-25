import { afterAll, beforeAll, describe, expect, test } from 'bun:test';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  applyServiceTierToPayload,
  buildOpenAIProviderModel,
  inferThinkingLevelMap,
  mergeVlmSettings,
  normalizeModelList,
  normalizeVlmBaseUrl,
  resolveEffectiveRole,
  validateVlmConfig,
  type PublicVlmConfig,
} from '../src/vlm/config';
import {
  assignVlmRoleModel,
  clearVlmConfig,
  configureVlm,
  listVlmModels,
  publicVlmConfig,
  resolveHostVlmEndpoint,
  resolveServerVlmConfig,
  savedVlmConfig,
  vlmConfigFile,
} from '../src/host/vlm';
import { serve } from '../src/host/serve';
import { loadBrowserVlmState, VlmSettingsStore } from '../src/web/vlm-settings';

function makeMemoryStorage(initial: Record<string, string> = {}) {
  const map = new Map(Object.entries(initial));
  return {
    getItem: (k: string) => map.get(k) ?? null,
    setItem: (k: string, v: string) => void map.set(k, v),
    removeItem: (k: string) => void map.delete(k),
  };
}

describe('VLM config validation & browser merge', () => {
  test('validates base URLs and single-endpoint VlmConfig', () => {
    expect(normalizeVlmBaseUrl('https://gateway.example.com/v1/')).toBe('https://gateway.example.com/v1');
    expect(normalizeVlmBaseUrl('https://gateway.example.com/v1/chat/completions')).toBe('https://gateway.example.com/v1');
    expect(() => normalizeVlmBaseUrl('ftp://gateway.example.com/v1')).toThrow();
    expect(() => normalizeVlmBaseUrl('https://user:pass@gateway.example.com/v1')).toThrow();

    const cfg = validateVlmConfig({
      baseUrl: 'https://gateway.example.com/v1/',
      model: 'gpt-5.4',
      keyEnv: 'MY_VLM_KEY',
      roles: { rewrite: 'gpt-4.1-mini' },
    });
    expect(cfg.baseUrl).toBe('https://gateway.example.com/v1');
    expect(cfg.model).toBe('gpt-5.4');
    expect(cfg.roles?.rewrite).toBe('gpt-4.1-mini');

    expect(() =>
      validateVlmConfig({
        baseUrl: 'https://gateway.example.com/v1',
        model: 'gpt-5.4',
        keyFile: '/tmp/a.key',
        keyEnv: 'MY_VLM_KEY',
      }),
    ).toThrow();
  });

  test('merges read-only server endpoint with browser model-only overrides', () => {
    const server: PublicVlmConfig = {
      configured: true,
      baseUrl: 'https://gateway.example.com/v1',
      model: 'gpt-5.4',
      hasServerKey: true,
      roles: { rewrite: 'gpt-4.1-mini' },
    };

    const merged = mergeVlmSettings(server, {
      version: 1,
      model: 'gpt-5',
      roles: { agent: 'claude-opus' },
    });
    expect(merged.configured).toBe(true);
    expect(merged.hasServerKey).toBe(true);
    expect(merged.baseUrl).toBe('https://gateway.example.com/v1');
    expect(resolveEffectiveRole(merged, 'agent')).toEqual({
      configured: true,
      baseUrl: 'https://gateway.example.com/v1',
      model: 'claude-opus',
    });
    expect(resolveEffectiveRole(merged, 'scene')).toEqual({
      configured: true,
      baseUrl: 'https://gateway.example.com/v1',
      model: 'gpt-5',
    });
    expect(resolveEffectiveRole(merged, 'rewrite').model).toBe('gpt-4.1-mini');

    const unconfigured = mergeVlmSettings(undefined, { version: 1, model: 'gpt-5' });
    expect(unconfigured.configured).toBe(false);
    expect(unconfigured.baseUrl).toBeNull();
    expect(unconfigured.hasServerKey).toBe(false);
  });

  test('loads and updates model-only overrides in browser storage while ignoring unrelated keys', () => {
    const storage = makeMemoryStorage({
      'ymir-vlm-settings@1': JSON.stringify({ version: 1, model: 'deepseek-chat' }),
    });
    const state = loadBrowserVlmState(storage);
    expect(state).toEqual({
      version: 1,
      model: 'deepseek-chat',
    });
    const store = new VlmSettingsStore(storage);
    expect(store.resolve('agent')).toEqual({
      configured: false,
      baseUrl: null,
      model: 'deepseek-chat',
    });
    store.patchRoleEndpoint('agent', { model: 'deepseek-reasoner' });
    expect(store.resolve('agent').model).toBe('deepseek-reasoner');
  });
});

describe('Host VLM config, CLI, and /vlm/* proxy security', () => {
  let tmpDir: string;
  let prevXdg: string | undefined;
  let mockUpstream: ReturnType<typeof Bun.serve>;
  let ymirServer: ReturnType<typeof serve>;
  let lastAuthHeader: string | null = null;
  const authSeen = () => lastAuthHeader;
  let keyFile: string;

  beforeAll(() => {
    tmpDir = mkdtempSync(join(tmpdir(), 'ymir-vlm-test-'));
    prevXdg = Bun.env.XDG_CONFIG_HOME;
    Bun.env.XDG_CONFIG_HOME = tmpDir;
    keyFile = join(tmpDir, 'server.key');
    writeFileSync(keyFile, 'sk-server-secret-token\n', { mode: 0o600 });

    mockUpstream = Bun.serve({
      port: 0,
      hostname: '127.0.0.1',
      async fetch(req) {
        lastAuthHeader = req.headers.get('authorization');
        const url = new URL(req.url);
        if (url.pathname === '/v1/models') {
          return Response.json({
            data: [
              { id: 'mock-vl-max', display_name: 'Mock VL Max', input_modalities: ['text', 'image'] },
              { id: 'mock-fast' },
            ],
          });
        }
        if (url.pathname === '/v1/chat/completions') {
          const body = (await req.json()) as { stream?: boolean; model?: string };
          if (body.stream) {
            const sse = [
              `data: ${JSON.stringify({ choices: [{ delta: { content: 'hello ' } }] })}\n\n`,
              `data: ${JSON.stringify({ choices: [{ delta: { content: 'world' } }] })}\n\n`,
              'data: [DONE]\n\n',
            ].join('');
            return new Response(sse, { headers: { 'Content-Type': 'text/event-stream' } });
          }
          return Response.json({ model: body.model, choices: [{ message: { content: 'ok' } }] });
        }
        return new Response('not found', { status: 404 });
      },
    });

    ymirServer = serve(0, tmpDir);
  });

  afterAll(() => {
    ymirServer.stop(true);
    mockUpstream.stop(true);
    if (prevXdg === undefined) delete Bun.env.XDG_CONFIG_HOME;
    else Bun.env.XDG_CONFIG_HOME = prevXdg;
    rmSync(tmpDir, { recursive: true, force: true });
  });

  test('saves endpoint, hides secrets in public config, assigns role models, and clears cleanly', async () => {
    const baseUrl = `http://127.0.0.1:${mockUpstream.port}/v1`;
    const added = await configureVlm({ baseUrl, model: 'mock-vl-max', keyFile });
    expect(added.configFile).toBe(vlmConfigFile());
    expect(added.checkedModels).toBe(2);
    expect(authSeen()).toBe('Bearer sk-server-secret-token');

    await assignVlmRoleModel('rewrite', 'mock-fast');
    const pub = await publicVlmConfig(await savedVlmConfig());
    expect(pub).toEqual({
      configured: true,
      baseUrl,
      model: 'mock-vl-max',
      hasServerKey: true,
      roles: { rewrite: 'mock-fast' },
    });
    expect(JSON.stringify(pub)).not.toContain('sk-server-secret-token');
    expect(JSON.stringify(pub)).not.toContain(keyFile);

    expect(await resolveHostVlmEndpoint('rewrite')).toEqual({
      baseUrl,
      model: 'mock-fast',
      apiKey: 'sk-server-secret-token',
    });
    expect(await resolveHostVlmEndpoint('agent')).toEqual({
      baseUrl,
      model: 'mock-vl-max',
      apiKey: 'sk-server-secret-token',
    });

    await assignVlmRoleModel('rewrite', undefined);
    expect((await resolveHostVlmEndpoint('rewrite'))?.model).toBe('mock-vl-max');
  });

  test('serves /vlm/config, proxies /vlm/models and streaming /vlm/chat strictly via host config', async () => {
    const origin = `http://127.0.0.1:${ymirServer.port}`;
    const cfgRes = await fetch(`${origin}/vlm/config`);
    expect(cfgRes.status).toBe(200);
    const cfg = (await cfgRes.json()) as PublicVlmConfig;
    expect(cfg.configured).toBe(true);
    expect(cfg.hasServerKey).toBe(true);
    expect(JSON.stringify(cfg)).not.toContain('sk-server-secret-token');

    // Uses stored host server key and ignores any client-supplied baseUrl/apiKey.
    lastAuthHeader = null;
    const modelsRes = await fetch(`${origin}/vlm/models`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Origin: origin },
      body: JSON.stringify({ baseUrl: 'https://attacker.example.com/v1', apiKey: 'sk-ignored' }),
    });
    expect(modelsRes.status).toBe(200);
    const modelsJson = (await modelsRes.json()) as { models: { id: string; vision?: boolean }[] };
    expect(modelsJson.models[0]).toMatchObject({ id: 'mock-vl-max', vision: true });
    expect(authSeen()).toBe('Bearer sk-server-secret-token');

    // Streams SSE chat completions using the host key.
    lastAuthHeader = null;
    const chatRes = await fetch(`${origin}/vlm/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Origin: origin },
      body: JSON.stringify({
        body: { model: 'mock-vl-max', stream: true, messages: [{ role: 'user', content: 'hi' }] },
      }),
    });
    expect(chatRes.status).toBe(200);
    expect(authSeen()).toBe('Bearer sk-server-secret-token');
    const sseText = await chatRes.text();
    expect(sseText).toContain('hello ');
    expect(sseText).toContain('[DONE]');
  });

  test('CLI `sim configure vlm` supports set, role, show, test, and clear', async () => {
    const env = { ...process.env, XDG_CONFIG_HOME: tmpDir };
    const runCli = async (args: string[]) => {
      const proc = Bun.spawn(['bun', 'src/host/cli.ts', ...args], { env, stdout: 'pipe', stderr: 'pipe' });
      const [stdout, stderr, code] = await Promise.all([
        new Response(proc.stdout).text(),
        new Response(proc.stderr).text(),
        proc.exited,
      ]);
      return { code, stdout, stderr };
    };

    const baseUrl = `http://127.0.0.1:${mockUpstream.port}/v1`;
    const set = await runCli(['configure', 'vlm', '--base-url', baseUrl, '--model', 'mock-vl-max', '--key-file', keyFile]);
    expect(set.code).toBe(0);
    expect(JSON.parse(set.stdout)).toMatchObject({ configured: true, model: 'mock-vl-max', checkedModels: 2 });

    const role = await runCli(['configure', 'vlm', 'role', '--role', 'agent', '--model', 'mock-fast']);
    expect(role.code).toBe(0);

    const shown = await runCli(['configure', 'vlm', 'show']);
    expect(shown.code).toBe(0);
    expect(shown.stdout).not.toContain('sk-server-secret-token');
    expect(JSON.parse(shown.stdout).roles.agent).toBe('mock-fast');

    const tested = await runCli(['configure', 'vlm', 'test']);
    expect(tested.code).toBe(0);
    expect(JSON.parse(tested.stdout).models.length).toBe(2);

    const cleared = await runCli(['configure', 'vlm', 'clear']);
    expect(cleared.code).toBe(0);
    expect(await savedVlmConfig()).toBeUndefined();
    await clearVlmConfig();
  });

  test('normalizes gateway reasoning/service_tier metadata, infers thinkingLevelMap, applies service_tier, and falls back on HTML /models', async () => {
    const models = normalizeModelList({
      data: [
        {
          id: 'deepseek/deepseek-flash',
          display_name: 'DeepSeek Flash',
          modalities: { input: ['text', 'image'] },
          reasoning: true,
          reasoning_levels: ['none', 'low', 'high', 'max'],
          context_window: 1048576,
          max_output_tokens: 393216,
        },
        {
          id: 'codex/gpt-5.4',
          name: 'GPT-6.3 Astra',
          modalities: { input: ['text', 'image'] },
          reasoning: true,
          reasoning_levels: ['low', 'medium', 'high', 'xhigh', 'max'],
          service_tiers: [{ id: 'priority', name: 'Fast' }, { id: 'ultrafast' }],
          context_window: 272000,
          max_output_tokens: 128000,
        },
      ],
    });
    expect(models[0]).toMatchObject({
      id: 'deepseek/deepseek-flash',
      name: 'DeepSeek Flash',
      vision: true,
      reasoning: true,
      reasoningLevels: ['none', 'low', 'high', 'max'],
      contextWindow: 1048576,
      maxTokens: 393216,
    });
    expect(models[1]).toMatchObject({
      id: 'codex/gpt-5.4',
      serviceTiers: ['priority', 'ultrafast'],
      contextWindow: 272000,
    });

    const dsMap = inferThinkingLevelMap(models[0].id, models[0].reasoningLevels);
    expect(dsMap).toMatchObject({ off: 'none', minimal: 'low', low: 'low', high: 'high', xhigh: 'max' });

    const astraMap = inferThinkingLevelMap(models[1].id, models[1].reasoningLevels);
    expect(astraMap).toMatchObject({ off: null, minimal: 'low', low: 'low', medium: 'medium', high: 'high', xhigh: 'xhigh' });

    // Without advertised levels, prefix-stripped model-family heuristics apply.
    expect(inferThinkingLevelMap('openai/gpt-5.3-codex')).toEqual({ off: null, minimal: 'low', xhigh: 'xhigh' });
    expect(inferThinkingLevelMap('anthropic/claude-opus-4-6')).toEqual({ xhigh: 'max' });

    const built = buildOpenAIProviderModel(models[1]);
    expect(built.reasoning).toBe(true);
    expect(built.compat.supportsReasoningEffort).toBe(true);
    expect(built.contextWindow).toBe(272000);

    expect(applyServiceTierToPayload({ model: 'm' }, 'auto')).toEqual({ model: 'm' });
    expect(applyServiceTierToPayload({ model: 'm' }, 'priority')).toEqual({ model: 'm', service_tier: 'priority' });

    // HTML 200 on `/models` falls back to `/v1/models`.
    const htmlRelay = Bun.serve({
      port: 0,
      hostname: '127.0.0.1',
      fetch(req) {
        const path = new URL(req.url).pathname;
        if (path === '/models') {
          return new Response('<html>not api</html>', { headers: { 'Content-Type': 'text/html' } });
        }
        if (path === '/v1/models') {
          return Response.json({ data: [{ id: 'relay-model' }] });
        }
        return new Response('not found', { status: 404 });
      },
    });
    try {
      const listed = await listVlmModels(`http://127.0.0.1:${htmlRelay.port}`);
      expect(listed.map((m) => m.id)).toEqual(['relay-model']);
    } finally {
      htmlRelay.stop(true);
    }

    // CLI rejects invalid --reasoning and --service-tier values at boundary.
    const badReason = Bun.spawn(['bun', 'src/host/cli.ts', 'teleop', 'agent', 'examples/push.json', '--reasoning', 'turbo'], {
      stdout: 'pipe',
      stderr: 'pipe',
    });
    expect(await badReason.exited).not.toBe(0);
    const badTier = Bun.spawn(['bun', 'src/host/cli.ts', 'teleop', 'agent', 'examples/push.json', '--service-tier', 'warp'], {
      stdout: 'pipe',
      stderr: 'pipe',
    });
    expect(await badTier.exited).not.toBe(0);
  });

  test('startup ServerVlmConfig wires into serve() without browser configuration and overrides stale localStorage', async () => {
    const baseUrl = `http://127.0.0.1:${mockUpstream.port}/v1`;
    // Auto-discovers first model when --vlm-model is omitted.
    const resolved = await resolveServerVlmConfig({ baseUrl, keyFile });
    expect(resolved).toMatchObject({
      baseUrl,
      model: 'mock-vl-max',
      apiKey: 'sk-server-secret-token',
      startup: true,
    });

    // Rejects specifying both keyFile and keyEnv.
    await expect(resolveServerVlmConfig({ baseUrl, keyFile, keyEnv: 'SOME_VAR' })).rejects.toThrow(/either/i);

    // Works via YMIR_VLM_* env vars too.
    const prevBase = Bun.env.YMIR_VLM_BASE_URL;
    const prevKey = Bun.env.YMIR_VLM_API_KEY;
    const prevModel = Bun.env.YMIR_VLM_MODEL;
    Bun.env.YMIR_VLM_BASE_URL = baseUrl;
    Bun.env.YMIR_VLM_API_KEY = 'sk-env-startup';
    Bun.env.YMIR_VLM_MODEL = 'mock-fast';
    try {
      const fromEnv = await resolveServerVlmConfig();
      expect(fromEnv).toMatchObject({ baseUrl, model: 'mock-fast', apiKey: 'sk-env-startup', startup: true });
    } finally {
      if (prevBase === undefined) delete Bun.env.YMIR_VLM_BASE_URL;
      else Bun.env.YMIR_VLM_BASE_URL = prevBase;
      if (prevKey === undefined) delete Bun.env.YMIR_VLM_API_KEY;
      else Bun.env.YMIR_VLM_API_KEY = prevKey;
      if (prevModel === undefined) delete Bun.env.YMIR_VLM_MODEL;
      else Bun.env.YMIR_VLM_MODEL = prevModel;
    }

    // Dedicated server started with startup VLM config serves /vlm/config and proxies /vlm/chat without saved vlm.json.
    const startupServer = serve(0, tmpDir, undefined, undefined, resolved);
    try {
      const origin = `http://127.0.0.1:${startupServer.port}`;
      const pub = (await (await fetch(`${origin}/vlm/config`)).json()) as PublicVlmConfig;
      expect(pub).toMatchObject({
        configured: true,
        baseUrl,
        model: 'mock-vl-max',
        hasServerKey: true,
        startup: true,
      });
      expect(JSON.stringify(pub)).not.toContain('sk-server-secret-token');

      lastAuthHeader = null;
      const chatRes = await fetch(`${origin}/vlm/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Origin: origin },
        body: JSON.stringify({
          body: { model: 'mock-vl-max', stream: true, messages: [{ role: 'user', content: 'hi' }] },
        }),
      });
      expect(chatRes.status).toBe(200);
      expect(authSeen()).toBe('Bearer sk-server-secret-token');

      // Ignores client-supplied baseUrl/apiKey and always routes strictly to the host startup endpoint.
      lastAuthHeader = null;
      const modelsRes = await fetch(`${origin}/vlm/models`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Origin: origin },
        body: JSON.stringify({ baseUrl: 'https://evil.example.com/v1', apiKey: 'sk-evil' }),
      });
      expect(modelsRes.status).toBe(200);
      expect(authSeen()).toBe('Bearer sk-server-secret-token');
    } finally {
      startupServer.stop(true);
    }
  });
});
