import {
  mergeVlmSettings,
  resolveEffectiveRole,
  validateModelName,
  vlmRoles,
  type BrowserVlmState,
  type EffectiveVlmSettings,
  type PublicVlmConfig,
  type ResolvedVlmEndpoint,
  type VlmModelEntry,
  type VlmRole,
} from '../vlm/config';

const STORAGE_KEY = 'ymir-vlm-settings@1';

function isLocalServeOrigin(): boolean {
  if (typeof location === 'undefined') return false;
  return (
    location.protocol === 'http:' &&
    (location.hostname === '127.0.0.1' || location.hostname === 'localhost' || location.hostname === '[::1]')
  );
}

export function loadBrowserVlmState(storage: Pick<Storage, 'getItem' | 'setItem'> = localStorage): BrowserVlmState {
  const raw = storage.getItem(STORAGE_KEY);
  if (raw) {
    try {
      const parsed = JSON.parse(raw) as Partial<BrowserVlmState>;
      if (parsed && parsed.version === 1) {
        const out: BrowserVlmState = { version: 1 };
        if (typeof parsed.model === 'string' && parsed.model.trim()) {
          try {
            out.model = validateModelName(parsed.model);
          } catch {}
        }
        if (parsed.roles && typeof parsed.roles === 'object') {
          const roles: Partial<Record<VlmRole, string | null>> = {};
          for (const role of vlmRoles) {
            const val = (parsed.roles as Record<string, unknown>)[role];
            if (val === null) roles[role] = null;
            else if (typeof val === 'string' && val.trim()) {
              try {
                roles[role] = validateModelName(val);
              } catch {}
            }
          }
          if (Object.keys(roles).length > 0) out.roles = roles;
        }
        return out;
      }
    } catch {}
  }

  return { version: 1 };
}

export class VlmSettingsStore {
  private serverConfig: PublicVlmConfig = {
    configured: false,
    baseUrl: null,
    model: null,
    hasServerKey: false,
    roles: {},
  };
  private browserState: BrowserVlmState;
  private sessionOverride = false;
  private cachedModels: VlmModelEntry[] = [];
  private cachedModelsKey = '';
  private modelListeners = new Set<(models: VlmModelEntry[]) => void>();
  private ensureInFlight?: Promise<VlmModelEntry[]>;
  private listeners = new Set<(settings: EffectiveVlmSettings) => void>();

  constructor(private readonly storage: Pick<Storage, 'getItem' | 'setItem' | 'removeItem'> = localStorage) {
    this.browserState = loadBrowserVlmState(storage);
  }

  private persist() {
    this.storage.setItem(STORAGE_KEY, JSON.stringify(this.browserState));
    const snap = this.effective();
    for (const fn of this.listeners) fn(snap);
  }

  subscribe(fn: (settings: EffectiveVlmSettings) => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  subscribeModels(fn: (models: VlmModelEntry[]) => void): () => void {
    this.modelListeners.add(fn);
    return () => this.modelListeners.delete(fn);
  }

  getModels(): VlmModelEntry[] {
    return this.cachedModels;
  }

  setCachedModels(models: VlmModelEntry[]) {
    this.cachedModels = models;
    if (this.serverConfig.baseUrl) this.cachedModelsKey = this.serverConfig.baseUrl;
    for (const fn of this.modelListeners) fn(this.cachedModels);
  }

  ensureModels(force = false): Promise<VlmModelEntry[]> {
    if (!this.serverConfig.configured || !this.serverConfig.baseUrl || !isLocalServeOrigin()) {
      return Promise.resolve(this.cachedModels);
    }
    const key = this.serverConfig.baseUrl;
    if (!force && this.cachedModelsKey === key && this.cachedModels.length > 0) {
      return Promise.resolve(this.cachedModels);
    }
    if (this.ensureInFlight) return this.ensureInFlight;
    this.ensureInFlight = this.listModels()
      .then(({ models }) => {
        this.cachedModelsKey = key;
        this.cachedModels = models;
        for (const fn of this.modelListeners) fn(this.cachedModels);
        return models;
      })
      .catch(() => this.cachedModels)
      .finally(() => {
        this.ensureInFlight = undefined;
      });
    return this.ensureInFlight;
  }

  get hasServerConfig() {
    return this.serverConfig.configured;
  }

  async loadServerConfig(): Promise<EffectiveVlmSettings> {
    if (isLocalServeOrigin()) {
      try {
        const res = await fetch('/vlm/config', { cache: 'no-store' });
        if (res.ok) {
          const data = (await res.json()) as PublicVlmConfig;
          if (data && typeof data.configured === 'boolean') {
            this.serverConfig = {
              configured: data.configured,
              baseUrl: data.baseUrl ?? null,
              model: data.model ?? null,
              hasServerKey: Boolean(data.hasServerKey),
              roles: data.roles ?? {},
              ...(data.startup ? { startup: true } : {}),
            };
          }
        }
      } catch {
        /* Offline or static build. */
      }
    }
    const snap = this.effective();
    for (const fn of this.listeners) fn(snap);
    return snap;
  }

  effective(): EffectiveVlmSettings {
    const activeBrowser = this.serverConfig.startup && !this.sessionOverride ? { version: 1 as const } : this.browserState;
    return mergeVlmSettings(this.serverConfig, activeBrowser);
  }

  resolve(role: VlmRole): ResolvedVlmEndpoint {
    return resolveEffectiveRole(this.effective(), role);
  }

  save(input: { model?: string; roles?: Partial<Record<VlmRole, string>> }) {
    const model = input.model?.trim() ? validateModelName(input.model) : undefined;
    const roles: Partial<Record<VlmRole, string | null>> = {};
    for (const role of vlmRoles) {
      const val = input.roles?.[role]?.trim() ?? '';
      if (val) {
        roles[role] = validateModelName(val);
      } else if (this.serverConfig.roles?.[role]) {
        roles[role] = null;
      }
    }
    this.sessionOverride = true;
    this.browserState = {
      version: 1,
      ...(model ? { model } : {}),
      ...(Object.keys(roles).length > 0 ? { roles } : {}),
    };
    this.persist();
  }

  resetToServer() {
    this.sessionOverride = false;
    this.browserState = { version: 1 };
    this.storage.removeItem(STORAGE_KEY);
    const snap = this.effective();
    for (const fn of this.listeners) fn(snap);
  }

  patchRoleEndpoint(role: VlmRole, patch: { model?: string }) {
    if (!patch.model?.trim()) return;
    const cur = this.effective();
    const nextRoles: Partial<Record<VlmRole, string>> = { ...cur.roles };
    let nextModel = cur.model;
    const clean = validateModelName(patch.model);
    if (cur.roles[role]) nextRoles[role] = clean;
    else nextModel = clean;
    this.save({
      model: nextModel,
      roles: nextRoles,
    });
  }

  async listModels(signal?: AbortSignal): Promise<{ models: VlmModelEntry[]; elapsedMs: number }> {
    const started = performance.now();
    if (!isLocalServeOrigin() || !this.serverConfig.configured) {
      throw new Error('Host VLM endpoint is not configured');
    }
    const res = await fetch('/vlm/models', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: '{}',
      signal,
    });
    const data = (await res.json().catch(() => ({}))) as { models?: VlmModelEntry[]; elapsedMs?: number; error?: string };
    if (!res.ok) throw new Error(data.error ?? `HTTP ${res.status}`);
    return {
      models: Array.isArray(data.models) ? data.models : [],
      elapsedMs: typeof data.elapsedMs === 'number' ? data.elapsedMs : Math.round(performance.now() - started),
    };
  }
}
