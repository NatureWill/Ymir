import {
  runPromptRewriteAgent,
  type PromptRewriteEvent,
  type RewriteSceneObject,
  type RewriteStyle,
} from '../vlm/prompt-rewrite';
import { readOpenAiChatStream } from '../vlm/stream';
import type { Key } from './locale';
import type { VlmSettingsStore } from './vlm-settings';

export interface PromptRewriterHost {
  getVlmStore: () => VlmSettingsStore;
  getPrompt: () => string;
  setPrompt: (text: string) => void;
  captureHeadJpeg: () => string;
  getSceneObjects: () => RewriteSceneObject[];
  isLocked: () => boolean;
  t: (key: Key) => string;
  openSettings: () => void;
}

const el = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

export class PromptRewriterUI {
  private style: RewriteStyle = 'concise';
  private running = false;
  private abort?: AbortController;
  private timer?: ReturnType<typeof setInterval>;
  private undoPrompt?: string;

  constructor(private readonly host: PromptRewriterHost) {
    this.bindEvents();
  }

  setDisabled(disabled: boolean) {
    el<HTMLButtonElement>('prompt-rewrite-btn').disabled = disabled && !this.running;
    const sbBtn = document.getElementById('sb-rewrite-btn') as HTMLButtonElement | null;
    if (sbBtn) sbBtn.disabled = disabled && !this.running;
  }

  localize() {
    el('prompt-rewrite-btn').textContent = this.host.t(this.running ? 'sbAiStop' : 'rwButton');
    const sbBtn = document.getElementById('sb-rewrite-btn');
    if (sbBtn) sbBtn.textContent = this.host.t(this.running ? 'sbAiStop' : 'rwButton');
  }

  reset() {
    this.abort?.abort();
    this.abort = undefined;
    if (this.timer) clearInterval(this.timer);
    this.timer = undefined;
    this.running = false;
    this.undoPrompt = undefined;
    el('prompt-rewrite-box').hidden = true;
    el('rw-undo').hidden = true;
    this.localize();
  }

  private toolLabel(name: string): string {
    if (name === 'inspect_scene_objects') return this.host.t('rwLogInspect');
    if (name === 'submit_rewrite') return this.host.t('rwLogSubmit');
    return name;
  }

  private appendStep(tag: string, detail: string, ok = true) {
    const steps = el('rw-steps');
    const row = document.createElement('div');
    row.className = 'sb-log-step';
    row.dataset.ok = String(ok);
    const tEl = document.createElement('span');
    tEl.className = 'sb-log-step-tag';
    tEl.textContent = tag;
    const dEl = document.createElement('span');
    dEl.className = 'sb-log-step-detail';
    dEl.textContent = detail;
    row.append(tEl, dEl);
    steps.append(row);
    steps.scrollTop = steps.scrollHeight;
  }

  async trigger(onExtraStatus?: (text: string, tone: 'neutral' | 'ok' | 'error') => void) {
    if (this.running) {
      this.abort?.abort();
      return;
    }
    if (this.host.isLocked()) return;

    const endpoint = this.host.getVlmStore().resolve('rewrite');
    if (!endpoint.configured || !endpoint.model) {
      onExtraStatus?.(this.host.t('sbNeedVlm'), 'error');
      this.host.openSettings();
      return;
    }

    let jpeg = '';
    try {
      jpeg = this.host.captureHeadJpeg();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      onExtraStatus?.(msg, 'error');
      return;
    }

    const originalPrompt = this.host.getPrompt();
    const ac = new AbortController();
    this.abort = ac;
    this.running = true;
    this.localize();

    const box = el('prompt-rewrite-box');
    const dot = el('rw-dot');
    const modelEl = el('rw-model');
    const elapsedEl = el('rw-elapsed');
    const thumb = el<HTMLImageElement>('rw-thumb');
    const steps = el('rw-steps');
    const streamEl = el('rw-stream');
    const noteEl = el('rw-note');
    const undoBtn = el('rw-undo');

    box.hidden = false;
    dot.dataset.state = 'running';
    modelEl.textContent = endpoint.model;
    elapsedEl.textContent = '0.0s';
    thumb.src = `data:image/jpeg;base64,${jpeg}`;
    steps.replaceChildren();
    streamEl.textContent = '';
    streamEl.hidden = true;
    noteEl.textContent = '';
    noteEl.hidden = true;
    noteEl.dataset.tone = 'neutral';
    undoBtn.hidden = true;
    onExtraStatus?.(this.host.t('rwRunning'), 'neutral');

    const startedAt = performance.now();
    this.timer = setInterval(() => {
      elapsedEl.textContent = `${((performance.now() - startedAt) / 1000).toFixed(1)}s`;
    }, 100);

    let streamBuf = '';
    const onEvent = (ev: PromptRewriteEvent) => {
      if (ev.type === 'reasoning' || ev.type === 'text') {
        streamBuf += ev.delta;
        const preview = streamBuf.trim().slice(-220);
        streamEl.textContent = preview;
        streamEl.hidden = !preview;
        streamEl.scrollTop = streamEl.scrollHeight;
      } else if (ev.type === 'tool_call') {
        this.appendStep(this.toolLabel(ev.name), ev.summary);
      } else if (ev.type === 'tool_result') {
        const last = steps.lastElementChild;
        const dEl = last?.querySelector<HTMLElement>('.sb-log-step-detail');
        if (last && dEl) {
          (last as HTMLElement).dataset.ok = String(ev.ok);
          dEl.textContent = dEl.textContent ? `${dEl.textContent} → ${ev.summary}` : ev.summary;
        }
      }
    };

    try {
      const result = await runPromptRewriteAgent(
        {
          prompt: originalPrompt,
          imageBase64: jpeg,
          mimeType: 'image/jpeg',
          style: this.style,
          sceneObjects: this.host.getSceneObjects(),
          model: endpoint.model,
        },
        async (messages, tools, callbacks) => {
          const response = await fetch('/vlm/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            signal: ac.signal,
            body: JSON.stringify({
              body: {
                model: endpoint.model,
                messages,
                tools,
                stream: true,
                temperature: 0.2,
              },
            }),
          });
          if (!response.ok) {
            const detail = await response.text().catch(() => '');
            throw new Error(`HTTP ${response.status}${detail ? `: ${detail.slice(0, 140)}` : ''}`);
          }
          return await readOpenAiChatStream(response, callbacks);
        },
        { signal: ac.signal, onEvent },
      );

      elapsedEl.textContent = `${((performance.now() - startedAt) / 1000).toFixed(1)}s`;
      if (result.status === 'ready' && result.prompt) {
        dot.dataset.state = 'ok';
        this.undoPrompt = originalPrompt;
        this.host.setPrompt(result.prompt);
        undoBtn.hidden = false;
        const summary = result.fields.initial_scene_description || this.host.t('rwDone');
        noteEl.textContent = summary;
        noteEl.dataset.tone = 'ok';
        noteEl.hidden = false;
        onExtraStatus?.(this.host.t('rwDone'), 'ok');
      } else {
        dot.dataset.state = 'error';
        const reason = result.reason || this.host.t('rwNeedsClarification');
        noteEl.textContent = reason;
        noteEl.dataset.tone = 'error';
        noteEl.hidden = false;
        onExtraStatus?.(reason, 'error');
      }
    } catch (err) {
      elapsedEl.textContent = `${((performance.now() - startedAt) / 1000).toFixed(1)}s`;
      dot.dataset.state = 'error';
      const msg = ac.signal.aborted
        ? this.host.t('sbAiStopped')
        : err instanceof Error
          ? err.message
          : String(err);
      noteEl.textContent = msg;
      noteEl.dataset.tone = ac.signal.aborted ? 'neutral' : 'error';
      noteEl.hidden = false;
      onExtraStatus?.(msg, ac.signal.aborted ? 'neutral' : 'error');
    } finally {
      if (this.timer) clearInterval(this.timer);
      this.timer = undefined;
      this.abort = undefined;
      this.running = false;
      this.localize();
    }
  }

  private bindEvents() {
    el('prompt-rewrite-btn').addEventListener('click', () => void this.trigger());
    el('rw-close').addEventListener('click', () => {
      if (this.running) this.abort?.abort();
      el('prompt-rewrite-box').hidden = true;
    });
    el('rw-undo').addEventListener('click', () => {
      if (this.undoPrompt === undefined) return;
      this.host.setPrompt(this.undoPrompt);
      this.undoPrompt = undefined;
      el('rw-undo').hidden = true;
    });
    el('rw-style').addEventListener('click', (e) => {
      const val = (e.target as Element).closest<HTMLElement>('[data-rw-style]')?.dataset.rwStyle as
        | RewriteStyle
        | undefined;
      if (val !== 'concise' && val !== 'dense') return;
      this.style = val;
      for (const btn of el('rw-style').querySelectorAll('button')) {
        btn.setAttribute('aria-pressed', String(btn.dataset.rwStyle === val));
      }
    });
  }
}
