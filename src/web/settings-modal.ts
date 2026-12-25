import { validateModelName, vlmRoles, type VlmRole } from '../vlm/config';
import type { Key } from './locale';
import { ModelPicker } from './model-picker';
import type { VlmSettingsStore } from './vlm-settings';

export interface SettingsModalHooks {
  store: VlmSettingsStore;
  t: (key: Key) => string;
  getNatura1Origin: () => string | null;
}

const byId = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

export class SettingsModal {
  private openState = false;
  private probeAbort?: AbortController;
  private readonly defaultPicker: ModelPicker;
  private readonly rolePickers: Record<VlmRole, ModelPicker>;

  constructor(private readonly hooks: SettingsModalHooks) {
    const emptyText = () => this.hooks.t('vlmNoModels');
    const getModels = () => this.hooks.store.getModels();
    const onEnsureModels = () => void this.hooks.store.ensureModels();

    this.defaultPicker = new ModelPicker(
      byId('vlm-model-slot'),
      {
        placeholder: hooks.t('vlmModelPlaceholder'),
        getModels,
        onEnsureModels,
        emptyText,
      },
      'vlm-model',
    );
    this.rolePickers = {
      agent: this.makeRolePicker('agent', getModels, onEnsureModels, emptyText),
      scene: this.makeRolePicker('scene', getModels, onEnsureModels, emptyText),
      rewrite: this.makeRolePicker('rewrite', getModels, onEnsureModels, emptyText),
    };

    this.bind();
    this.hooks.store.subscribe(() => {
      if (this.openState) this.render();
    });
    this.hooks.store.subscribeModels(() => {
      this.defaultPicker.refresh();
      for (const role of vlmRoles) this.rolePickers[role].refresh();
    });
  }

  private makeRolePicker(
    role: VlmRole,
    getModels: () => ReturnType<VlmSettingsStore['getModels']>,
    onEnsureModels: () => void,
    emptyText: () => string,
  ) {
    return new ModelPicker(
      byId(`vlm-role-${role}-slot`),
      {
        allowClear: true,
        clearLabel: () =>
          this.hooks.t('vlmFollowDefault').replace('{name}', this.defaultPicker.value || this.hooks.store.effective().model || '—'),
        getModels,
        onEnsureModels,
        emptyText,
      },
      `vlm-role-${role}`,
    );
  }

  get isOpen() {
    return this.openState;
  }

  open() {
    this.openState = true;
    byId('settings-backdrop').hidden = false;
    byId('settings-modal').hidden = false;
    byId('settings-open').setAttribute('aria-expanded', 'true');
    this.setStatus();
    this.render();
    void this.hooks.store.ensureModels();
    if (!byId('settings-modal').contains(document.activeElement)) {
      byId<HTMLInputElement>('vlm-model').focus();
    }
  }

  close() {
    if (!this.openState) return;
    this.probeAbort?.abort();
    this.defaultPicker.close(false);
    for (const role of vlmRoles) this.rolePickers[role].close(false);
    this.openState = false;
    byId('settings-backdrop').hidden = true;
    byId('settings-modal').hidden = true;
    byId('settings-open').setAttribute('aria-expanded', 'false');
    this.setStatus();
  }

  localize() {
    const { t } = this.hooks;
    this.defaultPicker.setPlaceholder(t('vlmModelPlaceholder'));
    if (this.openState) this.render();
  }

  private setStatus(text?: string, tone: 'neutral' | 'ok' | 'error' = 'neutral') {
    const el = byId('vlm-form-status');
    if (!text) {
      el.hidden = true;
      el.textContent = '';
      el.dataset.tone = '';
      return;
    }
    el.hidden = false;
    el.textContent = text;
    el.dataset.tone = tone;
  }

  private bind() {
    byId('settings-open').addEventListener('click', () => (this.openState ? this.close() : this.open()));
    byId('settings-close').addEventListener('click', () => this.close());
    byId('settings-backdrop').addEventListener('click', () => this.close());
    window.addEventListener('keydown', (e: KeyboardEvent) => {
      if (e.key === 'Escape' && this.openState) {
        e.preventDefault();
        this.close();
      }
    });

    byId<HTMLFormElement>('vlm-form').addEventListener('submit', (e) => {
      e.preventDefault();
      this.saveForm();
    });

    byId('vlm-fetch-models').addEventListener('click', () => void this.probeModels());

    byId('vlm-reset').addEventListener('click', () => {
      this.hooks.store.resetToServer();
      this.setStatus(this.hooks.t('vlmSaved'), 'ok');
    });
  }

  private saveForm() {
    try {
      const rawDefault = this.defaultPicker.value.trim();
      const model = rawDefault ? validateModelName(rawDefault) : undefined;
      const roles: Partial<Record<VlmRole, string>> = {};
      for (const role of vlmRoles) {
        const val = this.rolePickers[role].value.trim();
        if (val) roles[role] = validateModelName(val);
      }
      this.hooks.store.save({ model, roles });
      this.setStatus(this.hooks.t('vlmSaved'), 'ok');
    } catch (err) {
      this.setStatus(err instanceof Error ? err.message : String(err), 'error');
    }
  }

  private async probeModels() {
    const { t } = this.hooks;
    if (!this.hooks.store.hasServerConfig) {
      this.setStatus(t('sbNeedVlm'), 'error');
      return;
    }
    this.probeAbort?.abort();
    const ac = new AbortController();
    this.probeAbort = ac;
    const btn = byId<HTMLButtonElement>('vlm-fetch-models');
    btn.disabled = true;
    btn.classList.add('loading');
    this.setStatus(t('vlmTesting'), 'neutral');

    try {
      const { models, elapsedMs } = await this.hooks.store.listModels(ac.signal);
      if (ac.signal.aborted) return;
      this.hooks.store.setCachedModels(models);
      if (!this.defaultPicker.value && models.length > 0) {
        this.defaultPicker.value = (models.find((m) => m.vision) ?? models[0]).id;
      }
      const msg =
        models.length > 0
          ? t('vlmTestOk').replace('{n}', String(models.length)).replace('{ms}', String(elapsedMs))
          : t('vlmTestOkEmpty').replace('{ms}', String(elapsedMs));
      this.setStatus(msg, 'ok');
    } catch (err) {
      if (ac.signal.aborted) return;
      this.setStatus(err instanceof Error ? err.message : String(err), 'error');
    } finally {
      if (this.probeAbort === ac) {
        btn.disabled = false;
        btn.classList.remove('loading');
      }
    }
  }

  render() {
    const { t } = this.hooks;
    const eff = this.hooks.store.effective();

    byId('settings-vlm-origin').textContent = eff.baseUrl ?? t('settingsNotConfigured');
    byId('vlm-unconfigured-hint').hidden = eff.configured;
    byId<HTMLButtonElement>('vlm-fetch-models').disabled = !eff.configured;

    this.defaultPicker.value = eff.model;

    const followPlaceholder = t('vlmFollowDefault').replace('{name}', eff.model || '—');
    for (const role of vlmRoles) {
      this.rolePickers[role].value = eff.roles[role] ?? '';
      this.rolePickers[role].setPlaceholder(followPlaceholder);
    }

    byId<HTMLButtonElement>('vlm-reset').hidden = !(this.hooks.store.hasServerConfig && eff.hasBrowserOverride);
    const origin = this.hooks.getNatura1Origin();
    byId('settings-natura-1-origin').textContent = origin ?? t('settingsNotConfigured');
  }
}
