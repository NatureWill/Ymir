import { chmod, mkdir, rename, rm } from 'node:fs/promises';
import { homedir } from 'node:os';
import { dirname, isAbsolute, join, resolve } from 'node:path';
import { InputError, isObject } from '../sim/contract';
import {
  agentReasoningLevels,
  agentServiceTiers,
  isAgentReasoningLevel,
  isAgentServiceTier,
  isLoopbackUrl,
  isVlmRole,
  normalizeModelList,
  normalizeVlmBaseUrl,
  validateEnvName,
  validateModelName,
  validateVlmConfig,
  vlmRoles,
  type AgentReasoningLevel,
  type AgentServiceTier,
  type PublicVlmConfig,
  type VlmConfig,
  type VlmModelEntry,
  type VlmRole,
} from '../vlm/config';
import { readKey } from './gateway';

const MAX_PROXY_BODY_BYTES = 24 * 1024 * 1024;
const MODEL_LIST_TIMEOUT_MS = 15_000;

export function vlmConfigFile() {
  return resolve(Bun.env.XDG_CONFIG_HOME || join(homedir(), '.config'), 'ymir', 'vlm.json');
}

export async function savedVlmConfig(): Promise<VlmConfig | undefined> {
  const path = vlmConfigFile();
  const file = Bun.file(path);
  if (!(await file.exists())) return undefined;
  const raw: unknown = await file.json().catch(() => {
    throw new InputError('/vlm', `Invalid JSON in ${path}`);
  });
  return validateVlmConfig(raw);
}

export async function saveVlmConfig(config: VlmConfig): Promise<string> {
  const validated = validateVlmConfig(config);
  const path = vlmConfigFile();
  const temp = `${path}.${crypto.randomUUID()}.tmp`;
  await mkdir(dirname(path), { recursive: true, mode: 0o700 });
  await Bun.write(temp, JSON.stringify(validated, null, 2) + '\n');
  await chmod(temp, 0o600).catch(() => {});
  await rename(temp, path);
  return path;
}

export async function clearVlmConfig(): Promise<{ configFile: string; cleared: boolean }> {
  const path = vlmConfigFile();
  const existed = await Bun.file(path).exists();
  await rm(path, { force: true });
  return { configFile: path, cleared: existed };
}

export async function resolveConfigSecret(config: VlmConfig): Promise<string | undefined> {
  if (config.keyFile) {
    if (!isAbsolute(config.keyFile)) throw new InputError('/keyFile', 'keyFile must be an absolute path');
    return await readKey(config.keyFile);
  }
  if (config.keyEnv) {
    const val = Bun.env[config.keyEnv]?.trim();
    return val ? val : undefined;
  }
  return undefined;
}

async function hasConfigSecret(config: VlmConfig): Promise<boolean> {
  try {
    return Boolean(await resolveConfigSecret(config));
  } catch {
    return false;
  }
}

export async function publicVlmConfig(config?: VlmConfig): Promise<PublicVlmConfig> {
  if (!config) {
    return { configured: false, baseUrl: null, model: null, hasServerKey: false, roles: {} };
  }
  return {
    configured: true,
    baseUrl: config.baseUrl,
    model: config.model,
    hasServerKey: await hasConfigSecret(config),
    ...(config.reasoning && { reasoning: config.reasoning }),
    ...(config.serviceTier && { serviceTier: config.serviceTier }),
    roles: { ...(config.roles ?? {}) },
  };
}

export async function callVlmTurn(
  endpoint: HostVlmResolution,
  messages: unknown[],
  options: {
    tools?: unknown[];
    stream?: boolean;
    temperature?: number;
    maxTokens?: number;
    signal?: AbortSignal;
  } = {},
  fetcher: typeof fetch = fetch,
): Promise<Response> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
  if (endpoint.apiKey) headers.Authorization = `Bearer ${endpoint.apiKey}`;
  const response = await fetcher(`${endpoint.baseUrl}/chat/completions`, {
    method: 'POST',
    headers,
    body: JSON.stringify({
      model: endpoint.model,
      messages,
      ...(options.tools && { tools: options.tools }),
      ...(options.stream && { stream: true }),
      temperature: options.temperature ?? 0.2,
      ...(options.maxTokens !== undefined && { max_tokens: options.maxTokens }),
    }),
    signal: options.signal ?? AbortSignal.timeout(90_000),
  });
  if (!response.ok) {
    const text = await response.text().catch(() => '');
    throw new Error(`VLM request failed (HTTP ${response.status})${text ? `: ${text.slice(0, 240)}` : ''}`);
  }
  return response;
}

export async function callVlmChat(
  endpoint: HostVlmResolution,
  messages: unknown[],
  options: { temperature?: number; maxTokens?: number; signal?: AbortSignal } = {},
  fetcher: typeof fetch = fetch,
): Promise<string> {
  const response = await callVlmTurn(endpoint, messages, options, fetcher);
  const data = (await response.json()) as {
    choices?: { message?: { content?: string | { type?: string; text?: string }[] } }[];
  };
  const content = data.choices?.[0]?.message?.content;
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    return content
      .map((part) => (typeof part?.text === 'string' ? part.text : ''))
      .join('')
      .trim();
  }
  throw new Error('VLM response contained no text content');
}

export async function listVlmModels(
  baseUrl: string,
  apiKey?: string,
  signal?: AbortSignal,
  fetcher: typeof fetch = fetch,
): Promise<VlmModelEntry[]> {
  const base = normalizeVlmBaseUrl(baseUrl);
  const urls = [`${base}/models`];
  if (!base.endsWith('/v1')) urls.push(`${base}/v1/models`);
  const headers: Record<string, string> = {};
  if (apiKey) headers.Authorization = `Bearer ${apiKey}`;
  let lastError: Error | undefined;
  for (let i = 0; i < urls.length; i++) {
    const response = await fetcher(urls[i], {
      method: 'GET',
      headers,
      signal: signal ?? AbortSignal.timeout(MODEL_LIST_TIMEOUT_MS),
    });
    if (response.status === 404 && i < urls.length - 1) continue;
    if (!response.ok) {
      const text = await response.text().catch(() => '');
      lastError = new Error(`HTTP ${response.status}${text ? `: ${text.slice(0, 180)}` : ''}`);
      break;
    }
    const contentType = response.headers.get('content-type') ?? '';
    if (contentType.includes('text/html') && i < urls.length - 1) {
      await response.body?.cancel().catch(() => {});
      continue;
    }
    return normalizeModelList(await response.json());
  }
  throw lastError ?? new Error('Failed to list VLM models');
}

export interface HostVlmResolution {
  baseUrl: string;
  model: string;
  apiKey?: string;
  reasoning?: AgentReasoningLevel;
  serviceTier?: AgentServiceTier;
}

export interface ServerVlmConfig {
  baseUrl: string;
  model: string;
  apiKey?: string;
  reasoning?: AgentReasoningLevel;
  serviceTier?: AgentServiceTier;
  roles?: Partial<Record<VlmRole, string>>;
  startup?: boolean;
}

export interface ServerVlmOverrides {
  baseUrl?: string;
  model?: string;
  keyFile?: string;
  keyEnv?: string;
  apiKey?: string;
  reasoning?: AgentReasoningLevel;
  serviceTier?: AgentServiceTier;
}

export function publicServerVlmConfig(config?: ServerVlmConfig): PublicVlmConfig {
  if (!config) {
    return { configured: false, baseUrl: null, model: null, hasServerKey: false, roles: {} };
  }
  return {
    configured: true,
    baseUrl: config.baseUrl,
    model: config.model,
    hasServerKey: Boolean(config.apiKey),
    ...(config.reasoning && { reasoning: config.reasoning }),
    ...(config.serviceTier && { serviceTier: config.serviceTier }),
    roles: { ...(config.roles ?? {}) },
    ...(config.startup ? { startup: true } : {}),
  };
}

// Resolve startup VLM config for `sim serve` / `bun run dev`:
// explicit CLI flags -> `YMIR_VLM_*` environment variables -> saved `~/.config/ymir/vlm.json`.
export async function resolveServerVlmConfig(
  overrides: ServerVlmOverrides = {},
  fetcher: typeof fetch = fetch,
): Promise<ServerVlmConfig | undefined> {
  const saved = await savedVlmConfig();

  const envBase = Bun.env.YMIR_VLM_BASE_URL?.trim() || undefined;
  const envModel = Bun.env.YMIR_VLM_MODEL?.trim() || undefined;
  const envKeyFile = Bun.env.YMIR_VLM_KEY_FILE?.trim() || undefined;
  const envKeyEnv = Bun.env.YMIR_VLM_KEY_ENV?.trim() || undefined;
  const envApiKey = Bun.env.YMIR_VLM_API_KEY?.trim() || undefined;

  const explicitBaseRaw = overrides.baseUrl ?? envBase;
  const explicitModelRaw = overrides.model ?? envModel;
  const explicitKeyFile = overrides.keyFile ?? envKeyFile;
  const explicitKeyEnv = overrides.keyEnv ?? envKeyEnv;
  const explicitApiKey = overrides.apiKey ?? envApiKey;

  if (overrides.keyFile && overrides.keyEnv) {
    throw new InputError('/serve', 'Use either --vlm-key-file or --vlm-key-env, not both');
  }
  if (!overrides.keyFile && !overrides.keyEnv && envKeyFile && envKeyEnv) {
    throw new InputError('/vlm', 'Specify either YMIR_VLM_KEY_FILE or YMIR_VLM_KEY_ENV, not both');
  }

  const hasStartupOverride = Boolean(
    explicitBaseRaw ||
      explicitModelRaw ||
      explicitKeyFile ||
      explicitKeyEnv ||
      explicitApiKey ||
      overrides.reasoning ||
      overrides.serviceTier,
  );
  if (!hasStartupOverride) {
    if (!saved) return undefined;
    const apiKey = await resolveConfigSecret(saved);
    return {
      baseUrl: saved.baseUrl,
      model: saved.model,
      ...(apiKey && { apiKey }),
      ...(saved.reasoning && { reasoning: saved.reasoning }),
      ...(saved.serviceTier && { serviceTier: saved.serviceTier }),
      ...(saved.roles && { roles: saved.roles }),
    };
  }

  const baseUrl = explicitBaseRaw ? normalizeVlmBaseUrl(explicitBaseRaw, '/vlm-base-url') : saved?.baseUrl;
  if (!baseUrl) {
    throw new InputError('/vlm-base-url', 'Supply --vlm-base-url (or YMIR_VLM_BASE_URL) when passing VLM startup options');
  }

  let apiKey: string | undefined;
  if (explicitKeyFile) {
    apiKey = await readKey(resolve(explicitKeyFile));
  } else if (explicitKeyEnv) {
    const envName = validateEnvName(explicitKeyEnv, '/vlm-key-env');
    apiKey = Bun.env[envName]?.trim() || undefined;
    if (!apiKey) throw new InputError('/vlm-key-env', `Environment variable ${envName} is empty or unset`);
  } else if (explicitApiKey) {
    apiKey = explicitApiKey;
  } else if (saved && baseUrl === saved.baseUrl) {
    apiKey = await resolveConfigSecret(saved);
  }

  let model = explicitModelRaw
    ? validateModelName(explicitModelRaw, '/vlm-model')
    : saved && baseUrl === saved.baseUrl
      ? saved.model
      : undefined;
  if (!model) {
    const listed = await listVlmModels(baseUrl, apiKey, undefined, fetcher);
    if (!listed.length) {
      throw new InputError('/vlm-model', `No models returned by ${baseUrl}; supply --vlm-model explicitly`);
    }
    model = validateModelName(listed[0].id, '/vlm-model');
  }

  const roles = saved && baseUrl === saved.baseUrl ? saved.roles : undefined;
  const reasoning = overrides.reasoning ?? (saved && baseUrl === saved.baseUrl ? saved.reasoning : undefined);
  const serviceTier =
    overrides.serviceTier ?? (saved && baseUrl === saved.baseUrl ? saved.serviceTier : undefined);
  return {
    baseUrl,
    model,
    ...(apiKey && { apiKey }),
    ...(reasoning && { reasoning }),
    ...(serviceTier && { serviceTier }),
    ...(roles && Object.keys(roles).length > 0 && { roles }),
    startup: true,
  };
}

// Resolve a VLM endpoint for CLI commands, combining saved `~/.config/ymir/vlm.json` with explicit overrides.
export async function resolveHostVlmEndpoint(
  role: VlmRole,
  overrides: {
    baseUrl?: string;
    model?: string;
    apiKey?: string;
    reasoning?: AgentReasoningLevel;
    serviceTier?: AgentServiceTier;
  } = {},
): Promise<HostVlmResolution | undefined> {
  const saved = await savedVlmConfig();
  if (!saved && !overrides.baseUrl && !overrides.model) return undefined;

  const baseUrl = overrides.baseUrl ? normalizeVlmBaseUrl(overrides.baseUrl, '/base-url') : saved?.baseUrl;
  const model = overrides.model
    ? validateModelName(overrides.model, '/model')
    : (saved?.roles?.[role] ?? saved?.model);
  if (!baseUrl || !model) return undefined;

  let apiKey = overrides.apiKey;
  const sameSavedBase = Boolean(
    saved && (!overrides.baseUrl || normalizeVlmBaseUrl(overrides.baseUrl) === saved.baseUrl),
  );
  if (!apiKey && saved && sameSavedBase) {
    apiKey = await resolveConfigSecret(saved);
  }
  const reasoning = overrides.reasoning ?? (sameSavedBase ? saved?.reasoning : undefined);
  const serviceTier = overrides.serviceTier ?? (sameSavedBase ? saved?.serviceTier : undefined);
  return {
    baseUrl,
    model,
    ...(apiKey && { apiKey }),
    ...(reasoning && { reasoning }),
    ...(serviceTier && { serviceTier }),
  };
}

export interface ConfigureVlmOptions {
  baseUrl: string;
  model: string;
  keyFile?: string;
  keyEnv?: string;
  reasoning?: string;
  serviceTier?: string;
  check?: boolean;
}

export async function configureVlm(options: ConfigureVlmOptions, fetcher: typeof fetch = fetch) {
  const baseUrl = normalizeVlmBaseUrl(options.baseUrl, '/base-url');
  const model = validateModelName(options.model, '/model');
  if (options.keyFile && options.keyEnv) {
    throw new InputError('/configure', 'Use either --key-file or --key-env, not both');
  }
  const keyFile = options.keyFile ? resolve(options.keyFile) : undefined;
  const keyEnv = options.keyEnv ? validateEnvName(options.keyEnv, '/key-env') : undefined;
  if (options.reasoning !== undefined && !isAgentReasoningLevel(options.reasoning)) {
    throw new InputError('/reasoning', `Expected one of ${agentReasoningLevels.join(', ')}`);
  }
  if (options.serviceTier !== undefined && !isAgentServiceTier(options.serviceTier)) {
    throw new InputError('/service-tier', `Expected one of ${agentServiceTiers.join(', ')}`);
  }

  const existing = await savedVlmConfig();
  const reasoning = (options.reasoning as AgentReasoningLevel | undefined) ?? existing?.reasoning;
  const serviceTier = (options.serviceTier as AgentServiceTier | undefined) ?? existing?.serviceTier;
  const next: VlmConfig = {
    baseUrl,
    model,
    ...(keyFile && { keyFile }),
    ...(keyEnv && { keyEnv }),
    ...(reasoning && { reasoning }),
    ...(serviceTier && { serviceTier }),
    ...(existing?.roles && Object.keys(existing.roles).length > 0 && { roles: existing.roles }),
  };

  const apiKey = await resolveConfigSecret(next);
  if (keyEnv && !apiKey) {
    throw new InputError('/key-env', `Environment variable ${keyEnv} is empty or unset`);
  }
  let models: VlmModelEntry[] | undefined;
  if (options.check !== false) {
    models = await listVlmModels(baseUrl, apiKey, undefined, fetcher);
  }
  const configFile = await saveVlmConfig(next);
  return {
    configFile,
    ...(await publicVlmConfig(next)),
    ...(models && { checkedModels: models.length }),
  };
}

export async function assignVlmRoleModel(roleRaw: string, modelRaw?: string) {
  if (!isVlmRole(roleRaw)) throw new InputError('/role', `Choose one of: ${vlmRoles.join(', ')}`);
  const existing = await savedVlmConfig();
  if (!existing) {
    throw new InputError('/configure', 'Configure VLM first with configure vlm --base-url URL --model MODEL');
  }
  const roles: Partial<Record<VlmRole, string>> = { ...(existing.roles ?? {}) };
  if (!modelRaw) {
    delete roles[roleRaw];
  } else {
    roles[roleRaw] = validateModelName(modelRaw, '/model');
  }
  const next: VlmConfig = {
    baseUrl: existing.baseUrl,
    model: existing.model,
    ...(existing.keyFile && { keyFile: existing.keyFile }),
    ...(existing.keyEnv && { keyEnv: existing.keyEnv }),
    ...(Object.keys(roles).length > 0 && { roles }),
  };
  const configFile = await saveVlmConfig(next);
  return { configFile, ...(await publicVlmConfig(next)) };
}

export class ProxyHttpError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

export async function resolveProxyTarget(
  serverPort: number,
  serverVlm?: ServerVlmConfig,
): Promise<{ baseUrl: string; apiKey?: string }> {
  const saved = serverVlm ? undefined : await savedVlmConfig();
  const baseUrl = serverVlm?.baseUrl ?? saved?.baseUrl;
  if (!baseUrl) {
    throw new ProxyHttpError(
      400,
      'Host VLM endpoint is not configured. Start with `sim serve --vlm-base-url ...` or run `sim configure vlm`.',
    );
  }

  let apiKey: string | undefined;
  if (serverVlm) {
    apiKey = serverVlm.apiKey;
  } else if (saved) {
    try {
      apiKey = await resolveConfigSecret(saved);
    } catch (err) {
      throw new ProxyHttpError(500, err instanceof Error ? err.message : String(err));
    }
  }

  const parsed = new URL(baseUrl);
  if (isLoopbackUrl(baseUrl) && (parsed.port || (parsed.protocol === 'https:' ? '443' : '80')) === String(serverPort)) {
    throw new ProxyHttpError(403, 'Refusing to proxy back to the Ymir server port');
  }
  return { baseUrl, apiKey };
}

async function readJsonBody(request: Request): Promise<Record<string, unknown>> {
  const contentLength = Number(request.headers.get('content-length') ?? 0);
  if (contentLength > MAX_PROXY_BODY_BYTES) throw new ProxyHttpError(413, 'Request body too large');
  const bytes = new Uint8Array(await request.arrayBuffer());
  if (bytes.byteLength > MAX_PROXY_BODY_BYTES) throw new ProxyHttpError(413, 'Request body too large');
  let parsed: unknown;
  try {
    parsed = JSON.parse(new TextDecoder().decode(bytes));
  } catch {
    throw new ProxyHttpError(400, 'Request body must be valid JSON');
  }
  if (!isObject(parsed)) throw new ProxyHttpError(400, 'Request body must be a JSON object');
  return parsed;
}

export async function handleVlmRoute(
  request: Request,
  url: URL,
  host: string,
  serverPort: number,
  fetcher: typeof fetch = fetch,
  serverVlm?: ServerVlmConfig,
): Promise<Response | undefined> {
  if (!url.pathname.startsWith('/vlm/')) return undefined;
  const noStore = { 'Cache-Control': 'no-store' };

  if (url.pathname === '/vlm/config') {
    if (request.method !== 'GET') return new Response(null, { status: 405 });
    try {
      const pub = serverVlm ? publicServerVlmConfig(serverVlm) : await publicVlmConfig(await savedVlmConfig());
      return Response.json(pub, { headers: noStore });
    } catch (err) {
      return Response.json(
        { error: err instanceof Error ? err.message : String(err) },
        { status: 500, headers: noStore },
      );
    }
  }

  const origin = request.headers.get('origin');
  if (origin && origin !== 'http://' + host) return new Response(null, { status: 403 });
  if (request.method !== 'POST') return new Response(null, { status: 405 });

  try {
    const { baseUrl, apiKey } = await resolveProxyTarget(serverPort, serverVlm);

    if (url.pathname === '/vlm/models') {
      const started = performance.now();
      const models = await listVlmModels(baseUrl, apiKey, request.signal, fetcher);
      return Response.json(
        { models, elapsedMs: Math.round(performance.now() - started) },
        { headers: noStore },
      );
    }

    if (url.pathname === '/vlm/chat') {
      const payload = await readJsonBody(request);
      if (!isObject(payload.body)) {
        throw new ProxyHttpError(400, 'Missing chat completion body');
      }
      const upstreamHeaders: Record<string, string> = { 'Content-Type': 'application/json' };
      if (apiKey) upstreamHeaders.Authorization = `Bearer ${apiKey}`;
      const upstream = await fetcher(`${baseUrl}/chat/completions`, {
        method: 'POST',
        headers: upstreamHeaders,
        body: JSON.stringify(payload.body),
        signal: request.signal,
      });
      const resHeaders = new Headers();
      const ct = upstream.headers.get('content-type');
      if (ct) resHeaders.set('content-type', ct);
      resHeaders.set('cache-control', 'no-store');
      return new Response(upstream.body, { status: upstream.status, headers: resHeaders });
    }

    return new Response(null, { status: 404 });
  } catch (err) {
    if (err instanceof ProxyHttpError) {
      return Response.json({ error: err.message }, { status: err.status, headers: noStore });
    }
    if (err instanceof InputError) {
      return Response.json({ error: err.message }, { status: 400, headers: noStore });
    }
    return Response.json(
      { error: err instanceof Error ? err.message : String(err) },
      { status: 502, headers: noStore },
    );
  }
}
