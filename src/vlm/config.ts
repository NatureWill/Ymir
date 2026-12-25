import { InputError, isObject } from '../sim/contract';

export const vlmRoles = ['agent', 'scene', 'rewrite'] as const;
export type VlmRole = (typeof vlmRoles)[number];

export const agentReasoningLevels = ['auto', 'off', 'minimal', 'low', 'medium', 'high', 'xhigh'] as const;
export type AgentReasoningLevel = (typeof agentReasoningLevels)[number];

export const agentServiceTiers = ['auto', 'default', 'flex', 'priority', 'fast', 'ultrafast'] as const;
export type AgentServiceTier = (typeof agentServiceTiers)[number];

export type AgentThinkingLevelMap = Partial<Record<'off' | 'minimal' | 'low' | 'medium' | 'high' | 'xhigh', string | null>>;

// Single OpenAI-compatible gateway/endpoint configuration stored by the CLI in `~/.config/ymir/vlm.json`.
export interface VlmConfig {
  baseUrl: string;
  model: string;
  keyFile?: string;
  keyEnv?: string;
  reasoning?: AgentReasoningLevel;
  serviceTier?: AgentServiceTier;
  // Optional per-feature model ID overrides on the same endpoint.
  roles?: Partial<Record<VlmRole, string>>;
}

// Sanitized read-only snapshot served by `/vlm/config` (never exposes keyFile, keyEnv, or key text).
export interface PublicVlmConfig {
  configured: boolean;
  baseUrl: string | null;
  model: string | null;
  hasServerKey: boolean;
  reasoning?: AgentReasoningLevel;
  serviceTier?: AgentServiceTier;
  roles: Partial<Record<VlmRole, string>>;
  startup?: boolean;
}

export interface VlmModelEntry {
  id: string;
  name?: string;
  vision?: boolean;
  reasoning?: boolean;
  reasoningLevels?: string[];
  serviceTiers?: string[];
  contextWindow?: number;
  maxTokens?: number;
}

// Browser-only localStorage overrides (`ymir-vlm-settings@1`): model choices only (no endpoint URL or API key).
export interface BrowserVlmState {
  version: 1;
  model?: string;
  // Explicit null clears a server-provided role override so the role follows the default model.
  roles?: Partial<Record<VlmRole, string | null>>;
}

export interface EffectiveVlmSettings {
  configured: boolean;
  baseUrl: string | null;
  model: string;
  hasServerKey: boolean;
  hasBrowserOverride: boolean;
  roles: Partial<Record<VlmRole, string>>;
}

export interface ResolvedVlmEndpoint {
  configured: boolean;
  baseUrl: string | null;
  model: string;
}

const ENV_NAME_RE = /^[A-Z_][A-Z0-9_]{0,127}$/;

export function isVlmRole(value: unknown): value is VlmRole {
  return typeof value === 'string' && (vlmRoles as readonly string[]).includes(value);
}

export function isAgentReasoningLevel(value: unknown): value is AgentReasoningLevel {
  return typeof value === 'string' && (agentReasoningLevels as readonly string[]).includes(value);
}

export function isAgentServiceTier(value: unknown): value is AgentServiceTier {
  return typeof value === 'string' && (agentServiceTiers as readonly string[]).includes(value);
}

// Strip optional gateway provider namespaces (e.g. "codex/gpt-5.4" -> "gpt-5.4").
export function stripModelPrefix(modelId: string): string {
  const m = modelId.trim().toLowerCase();
  const slash = m.lastIndexOf('/');
  return slash >= 0 ? m.slice(slash + 1) : m;
}

// Derive Pi's thinkingLevelMap from gateway-advertised `reasoning_levels` or known model families.
export function inferThinkingLevelMap(
  modelId: string,
  advertisedLevels?: readonly string[],
): AgentThinkingLevelMap | undefined {
  if (advertisedLevels && advertisedLevels.length > 0) {
    const set = new Set(advertisedLevels.map((s) => s.trim().toLowerCase()).filter(Boolean));
    const pick = (...candidates: string[]) => candidates.find((c) => set.has(c));
    const map: AgentThinkingLevelMap = {};
    map.off = pick('none', 'off') ?? null;
    const min = pick('minimal', 'low', 'medium');
    if (min) map.minimal = min;
    const low = pick('low', 'minimal', 'medium');
    if (low) map.low = low;
    const med = pick('medium', 'low', 'high');
    if (med) map.medium = med;
    const high = pick('high', 'medium', 'max');
    if (high) map.high = high;
    const xhigh = pick('xhigh', 'max', 'high');
    if (xhigh) map.xhigh = xhigh;
    return map;
  }

  const raw = modelId.trim().toLowerCase();
  const m = stripModelPrefix(raw);
  if (/^gpt-5\.[6-9]/.test(m) || /^gpt-[6-9]/.test(m) || /\bcodex\b/.test(raw)) {
    return { off: null, minimal: 'low', xhigh: 'xhigh' };
  }
  if (/^o[134](?:$|[-._])/.test(m)) {
    return { off: null, minimal: 'low', xhigh: 'high' };
  }
  if (/^gpt-5\.[2-5]/.test(m)) {
    return { xhigh: 'xhigh' };
  }
  if (/claude-(opus|sonnet)-(4-[6-9]|[5-9])/.test(m)) {
    return { xhigh: 'max' };
  }
  return undefined;
}

export function resolveWireServiceTier(
  serviceTier?: AgentServiceTier,
  advertisedTiers?: readonly string[],
): string | undefined {
  if (!serviceTier || serviceTier === 'auto') return undefined;
  if (serviceTier === 'fast' && advertisedTiers?.includes('priority') && !advertisedTiers.includes('fast')) {
    return 'priority';
  }
  return serviceTier;
}

export function applyServiceTierToPayload(
  payload: unknown,
  serviceTier?: AgentServiceTier,
  advertisedTiers?: readonly string[],
): unknown {
  const wireTier = resolveWireServiceTier(serviceTier, advertisedTiers);
  if (!wireTier || !isObject(payload)) return payload;
  return { ...payload, service_tier: wireTier };
}

export function buildOpenAIProviderModel(
  entry: VlmModelEntry,
  options?: { omitOffEffort?: boolean },
) {
  const id = entry.id.trim() || 'default';
  const baseMap = inferThinkingLevelMap(id, entry.reasoningLevels);
  const thinkingLevelMap =
    options?.omitOffEffort
      ? { ...(baseMap ?? {}), off: null }
      : baseMap;
  const contextWindow =
    typeof entry.contextWindow === 'number' && entry.contextWindow > 0 ? entry.contextWindow : 200_000;
  const maxTokens =
    typeof entry.maxTokens === 'number' && entry.maxTokens > 0
      ? Math.min(entry.maxTokens, contextWindow)
      : 16_384;
  return {
    id,
    name: entry.name?.trim() || id,
    reasoning: entry.reasoning ?? true,
    ...(thinkingLevelMap && { thinkingLevelMap }),
    input: ['text', 'image'] as ('text' | 'image')[],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow,
    maxTokens,
    compat: {
      supportsDeveloperRole: false,
      supportsStore: false,
      supportsStrictMode: false,
      supportsReasoningEffort: true,
    },
  };
}

export function normalizeVlmBaseUrl(raw: unknown, path = '/baseUrl'): string {
  if (typeof raw !== 'string') throw new InputError(path, 'Base URL must be a string');
  const trimmed = raw.trim();
  if (!trimmed) throw new InputError(path, 'Base URL is required');
  let url: URL;
  try {
    url = new URL(trimmed);
  } catch {
    throw new InputError(path, 'Base URL must be a valid http:// or https:// URL');
  }
  if (url.protocol !== 'https:' && url.protocol !== 'http:') {
    throw new InputError(path, 'Base URL must use http:// or https://');
  }
  if (url.username || url.password || url.search || url.hash) {
    throw new InputError(path, 'Base URL must not include credentials, query parameters, or fragments');
  }
  return url.toString().replace(/\/+$/, '').replace(/\/chat\/completions$/, '');
}

export function validateModelName(raw: unknown, path = '/model'): string {
  if (typeof raw !== 'string') throw new InputError(path, 'Model name must be a string');
  const model = raw.trim();
  if (!model || model.length > 200 || /[\r\n\0]/.test(model)) {
    throw new InputError(path, 'Model name must be a non-empty single-line string');
  }
  return model;
}

export function validateEnvName(raw: unknown, path = '/keyEnv'): string {
  if (typeof raw !== 'string') throw new InputError(path, 'Environment variable name must be a string');
  const name = raw.trim();
  if (!ENV_NAME_RE.test(name)) {
    throw new InputError(path, 'Environment variable name must match [A-Z_][A-Z0-9_]*');
  }
  return name;
}

export function isLoopbackUrl(raw: string): boolean {
  try {
    const url = new URL(raw);
    return url.hostname === '127.0.0.1' || url.hostname === 'localhost' || url.hostname === '[::1]';
  } catch {
    return false;
  }
}

export function validateVlmConfig(value: unknown): VlmConfig {
  if (!isObject(value)) throw new InputError('/vlm', 'VLM configuration must be a JSON object');
  const baseUrl = normalizeVlmBaseUrl(value.baseUrl, '/vlm/baseUrl');
  const model = validateModelName(value.model, '/vlm/model');
  const keyFile =
    value.keyFile === undefined
      ? undefined
      : typeof value.keyFile === 'string' && value.keyFile.trim()
        ? value.keyFile.trim()
        : (() => {
            throw new InputError('/vlm/keyFile', 'keyFile must be a non-empty path');
          })();
  const keyEnv = value.keyEnv === undefined ? undefined : validateEnvName(value.keyEnv, '/vlm/keyEnv');
  if (keyFile && keyEnv) {
    throw new InputError('/vlm', 'Specify either keyFile or keyEnv, not both');
  }
  let reasoning: AgentReasoningLevel | undefined;
  if (value.reasoning !== undefined) {
    if (!isAgentReasoningLevel(value.reasoning)) {
      throw new InputError('/vlm/reasoning', `Expected one of ${agentReasoningLevels.join(', ')}`);
    }
    reasoning = value.reasoning;
  }
  let serviceTier: AgentServiceTier | undefined;
  if (value.serviceTier !== undefined) {
    if (!isAgentServiceTier(value.serviceTier)) {
      throw new InputError('/vlm/serviceTier', `Expected one of ${agentServiceTiers.join(', ')}`);
    }
    serviceTier = value.serviceTier;
  }
  const roles: Partial<Record<VlmRole, string>> = {};
  if (value.roles !== undefined) {
    if (!isObject(value.roles)) throw new InputError('/vlm/roles', 'roles must be an object');
    for (const [role, target] of Object.entries(value.roles)) {
      if (!isVlmRole(role)) throw new InputError(`/vlm/roles/${role}`, `Unknown VLM role "${role}"`);
      roles[role] = validateModelName(target, `/vlm/roles/${role}`);
    }
  }
  return {
    baseUrl,
    model,
    ...(keyFile && { keyFile }),
    ...(keyEnv && { keyEnv }),
    ...(reasoning && { reasoning }),
    ...(serviceTier && { serviceTier }),
    ...(Object.keys(roles).length > 0 && { roles }),
  };
}

export function normalizeModelList(json: unknown): VlmModelEntry[] {
  const raw = Array.isArray(json)
    ? json
    : isObject(json) && Array.isArray(json.data)
      ? json.data
      : isObject(json) && Array.isArray(json.models)
        ? json.models
        : [];
  const seen = new Set<string>();
  const out: VlmModelEntry[] = [];
  for (const item of raw) {
    if (!isObject(item)) continue;
    const id = typeof item.id === 'string' ? item.id.trim() : '';
    if (!id || seen.has(id)) continue;
    seen.add(id);
    const rawName = typeof item.display_name === 'string' ? item.display_name : item.name;
    const name = typeof rawName === 'string' && rawName.trim() ? rawName.trim() : undefined;
    const inputs = Array.isArray(item.input_modalities)
      ? item.input_modalities
      : isObject(item.modalities) && Array.isArray(item.modalities.input)
        ? item.modalities.input
        : undefined;
    const vision = inputs ? inputs.includes('image') : undefined;
    const reasoning = typeof item.reasoning === 'boolean' ? item.reasoning : undefined;
    const reasoningLevels = Array.isArray(item.reasoning_levels)
      ? item.reasoning_levels.filter((s): s is string => typeof s === 'string' && s.trim().length > 0)
      : undefined;
    const serviceTiers = Array.isArray(item.service_tiers)
      ? item.service_tiers
          .map((t) => (typeof t === 'string' ? t.trim() : isObject(t) && typeof t.id === 'string' ? t.id.trim() : ''))
          .filter(Boolean)
      : undefined;
    const rawCtx = typeof item.context_window === 'number' ? item.context_window : item.context_length;
    const contextWindow = typeof rawCtx === 'number' && rawCtx > 0 ? Math.floor(rawCtx) : undefined;
    const maxTokens =
      typeof item.max_output_tokens === 'number' && item.max_output_tokens > 0
        ? Math.floor(item.max_output_tokens)
        : undefined;
    out.push({
      id,
      ...(name && { name }),
      ...(vision !== undefined && { vision }),
      ...(reasoning !== undefined && { reasoning }),
      ...(reasoningLevels && reasoningLevels.length > 0 && { reasoningLevels }),
      ...(serviceTiers && serviceTiers.length > 0 && { serviceTiers }),
      ...(contextWindow !== undefined && { contextWindow }),
      ...(maxTokens !== undefined && { maxTokens }),
    });
  }
  return out;
}

export function mergeVlmSettings(
  server: PublicVlmConfig | null | undefined,
  browser: BrowserVlmState | null | undefined,
): EffectiveVlmSettings {
  const configured = Boolean(server?.configured && server.baseUrl);
  const baseUrl = configured ? (server?.baseUrl ?? null) : null;
  const serverModel = configured && server?.model ? server.model : '';
  const model = browser?.model ?? serverModel;
  const hasServerKey = Boolean(configured && server?.hasServerKey);

  const roles: Partial<Record<VlmRole, string>> = {};
  for (const role of vlmRoles) {
    const bVal = browser?.roles?.[role];
    if (bVal === null) continue;
    const chosen = bVal ?? server?.roles?.[role];
    if (chosen) roles[role] = chosen;
  }

  const hasBrowserOverride = Boolean(
    browser && (browser.model !== undefined || (browser.roles && Object.keys(browser.roles).length > 0)),
  );

  return { configured, baseUrl, model, hasServerKey, hasBrowserOverride, roles };
}

export function resolveEffectiveRole(settings: EffectiveVlmSettings, role: VlmRole): ResolvedVlmEndpoint {
  return {
    configured: settings.configured,
    baseUrl: settings.baseUrl,
    model: settings.roles[role] ?? settings.model,
  };
}
