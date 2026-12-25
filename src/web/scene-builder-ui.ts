import type { Vec3, Workcell } from '../sim/contract';
import { sceneGround, tableOf, type SceneGround } from '../sim/scene';
import type { Task } from '../task/task';
import {
  buildSandboxTask,
  clampXYToTable,
  extractSandboxObjects,
  findContainerUnder,
  findFreeSpot,
  listCatalogObjects,
  objectFootprintOffsets,
  placeInsideContainer,
  restingZ,
  validateSandboxObjects,
  type ObjectCategory,
  type SandboxObject,
} from '../scene/builder';
import { readOpenAiChatStream, runSceneAgent, type SceneAgentEvent } from '../scene/compose';
import type { Key } from './locale';
import type { ObjectThumbnailRenderer } from './thumbnails';
import type { WorkcellView } from './view';
import type { VlmSettingsStore } from './vlm-settings';

export interface SceneBuilderHost {
  getSpec: () => Workcell;
  getView: () => WorkcellView;
  getVlmStore: () => VlmSettingsStore;
  getTaskPrompt: () => string;
  setTaskPrompt: (prompt: string) => void;
  t: (key: Key) => string;
  objectLabel: (name: string) => string;
  openSettings: () => void;
  thumbnails: ObjectThumbnailRenderer;
  onApplyLiveScene: (task: Task) => Promise<void>;
  onSaveTask: (task: Task) => Promise<void>;
  onRewritePrompt: (onStatus: (text: string, tone: 'neutral' | 'ok' | 'error') => void) => Promise<void>;
  onClose: () => void;
  isLocked: () => boolean;
}

type DragSession =
  | {
      kind: 'move';
      name: string;
      pointerId: number;
      originPos: Vec3;
      grabOffset: [number, number];
      currentPos: Vec3;
      originYaw: number;
      currentYaw: number;
      moved: boolean;
      containerTarget?: string;
      valid: boolean;
    }
  | {
      kind: 'yaw';
      name: string;
      pointerId: number;
      originPos: Vec3;
      originYaw: number;
      currentYaw: number;
      valid: boolean;
    };

const el = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

export class SceneBuilderUI {
  active = false;
  private ground!: SceneGround;
  private objects: SandboxObject[] = [];
  private selectedName?: string;
  private pickedAssets = new Set<string>();
  private category: ObjectCategory = 'all';
  private search = '';
  private sceneId = 'custom-scene';
  private composing = false;
  private composeAbort?: AbortController;
  private composeTimer?: ReturnType<typeof setInterval>;
  private draggingCatalogName?: string;
  private drag?: DragSession;
  private commitChain: Promise<void> = Promise.resolve();
  private thumbObserver?: IntersectionObserver;

  constructor(private readonly host: SceneBuilderHost) {
    this.bindEvents();
  }

  open(baseTask: Task, seed: number) {
    if (this.active) return;
    this.active = true;
    this.ground = sceneGround(baseTask.scene);
    this.objects = extractSandboxObjects(baseTask, seed);
    this.selectedName = undefined;
    this.pickedAssets.clear();
    this.search = '';
    this.category = 'all';
    this.sceneId = baseTask.id?.startsWith('custom-') ? baseTask.id : 'custom-scene';
    el<HTMLInputElement>('sb-search').value = '';
    el<HTMLInputElement>('sb-ai-prompt').value = '';
    el<HTMLInputElement>('sb-task-id').value = this.sceneId;
    el<HTMLTextAreaElement>('sb-task-prompt').value = this.host.getTaskPrompt();
    el('sb-agent-log').hidden = true;
    this.setStatus('');
    el('task-pane').hidden = true;
    el('scene-builder-pane').hidden = false;
    el('sb-stage-bar').hidden = false;
    el('stage').classList.add('sb-active');
    this.renderFilters();
    this.renderCatalog();
    this.renderPickedBar();
    this.renderPlacedList();
    this.renderStageBar();
    this.syncOverlay();
  }

  close(notify = true) {
    if (!this.active) return;
    this.active = false;
    this.composeAbort?.abort();
    this.composeAbort = undefined;
    if (this.composeTimer) clearInterval(this.composeTimer);
    this.composeTimer = undefined;
    this.drag = undefined;
    this.draggingCatalogName = undefined;
    const view = this.host.getView();
    view.endObjectDrag();
    view.setOrbitEnabled(true);
    view.setSceneOverlay(undefined);
    el('scene-builder-pane').hidden = true;
    el('task-pane').hidden = false;
    el('sb-stage-bar').hidden = true;
    el('stage').classList.remove('sb-active', 'sb-hover-obj', 'sb-hover-yaw', 'sb-dragging');
    this.thumbObserver?.disconnect();
    this.thumbObserver = undefined;
    if (notify) this.host.onClose();
  }

  localize() {
    el<HTMLInputElement>('sb-search').placeholder = this.host.t('sbSearchPlaceholder');
    el<HTMLInputElement>('sb-ai-prompt').placeholder = this.host.t('sbAiPlaceholder');
    el<HTMLInputElement>('sb-task-id').placeholder = this.host.t('sbTaskIdPlaceholder');
    el<HTMLTextAreaElement>('sb-task-prompt').placeholder = this.host.t('promptPlaceholder');
    el('sb-ai-go').textContent = this.host.t(this.composing ? 'sbAiStop' : 'sbAiGenerate');
    if (!this.active) return;
    this.renderFilters();
    this.renderCatalog();
    this.renderPickedBar();
    this.renderPlacedList();
    this.renderStageBar();
  }

  private radiusOf(name: string, yawRad = 0): number {
    const entry = this.host.getSpec().objects.find((o) => o.name === name);
    if (!entry) return 0.05;
    const fp = objectFootprintOffsets(entry, yawRad);
    return Math.hypot(fp.maxX - fp.minX, fp.maxY - fp.minY) * 0.5 + 0.014;
  }

  private currentTask(idOverride?: string): Task {
    const typedId = el<HTMLInputElement>('sb-task-id').value.trim();
    const typedPrompt = el<HTMLTextAreaElement>('sb-task-prompt').value;
    return buildSandboxTask(this.ground, this.objects, this.host.getSpec(), {
      id: idOverride ?? (typedId || this.sceneId),
      prompt: typedPrompt || this.host.getTaskPrompt(),
    });
  }

  private commitLive() {
    const task = this.currentTask();
    this.renderCatalogStates();
    this.renderPlacedList();
    this.renderStageBar();
    this.syncOverlay();
    this.commitChain = this.commitChain
      .then(() => this.host.onApplyLiveScene(task))
      .catch((err) => this.setStatus(err instanceof Error ? err.message : String(err), 'error'));
    return this.commitChain;
  }

  private setStatus(text: string, tone: 'neutral' | 'ok' | 'error' = 'neutral') {
    const node = el('sb-status');
    node.textContent = text;
    node.dataset.tone = tone;
    node.hidden = !text;
  }

  private syncOverlay() {
    if (!this.active) return;
    const view = this.host.getView();
    if (!this.selectedName) {
      view.setSceneOverlay(undefined);
      return;
    }
    const obj = this.objects.find((o) => o.name === this.selectedName);
    if (!obj) {
      this.selectedName = undefined;
      view.setSceneOverlay(undefined);
      return;
    }
    view.setSceneOverlay({
      name: obj.name,
      positionM: obj.positionM,
      radiusM: this.radiusOf(obj.name, obj.yawRad),
      yawRad: obj.yawRad,
      valid: true,
    });
  }

  private selectObject(name?: string) {
    this.selectedName = name && this.objects.some((o) => o.name === name) ? name : undefined;
    this.renderPlacedList();
    this.renderStageBar();
    this.syncOverlay();
  }

  private addObjectAt(name: string, preferredXY?: [number, number]) {
    const spec = this.host.getSpec();
    const entry = spec.objects.find((o) => o.name === name);
    if (!entry) return;

    // If already on the table, move it if dropped at a specific spot, otherwise just select it.
    if (this.objects.some((o) => o.name === name)) {
      if (!preferredXY) {
        this.selectObject(name);
        return;
      }
      const container = findContainerUnder(name, preferredXY[0], preferredXY[1], this.objects, spec);
      if (container) {
        const res = placeInsideContainer(name, container, this.objects, spec, this.ground);
        if (res.ok) {
          this.objects = res.objects;
          this.selectedName = name;
          this.setStatus('');
          void this.commitLive();
          return;
        }
      }
      const others = this.objects.filter((o) => o.name !== name);
      const prev = this.objects.find((o) => o.name === name)!;
      const spot = findFreeSpot(entry, others, spec, this.ground, preferredXY, prev.yawRad);
      if (!spot) {
        this.setStatus(this.host.t('sbNoSpace'), 'error');
        return;
      }
      this.objects = [...others, { ...prev, positionM: spot.positionM, jitterWith: undefined }];
      this.selectedName = name;
      this.setStatus('');
      void this.commitLive();
      return;
    }

    // Check if dropped straight onto an existing container on the table.
    if (preferredXY) {
      const container = findContainerUnder(name, preferredXY[0], preferredXY[1], this.objects, spec);
      if (container) {
        const res = placeInsideContainer(name, container, this.objects, spec, this.ground);
        if (res.ok) {
          this.objects = res.objects;
          this.selectedName = name;
          this.setStatus('');
          void this.commitLive();
          return;
        }
      }
    }

    const spot = findFreeSpot(entry, this.objects, spec, this.ground, preferredXY);
    if (!spot) {
      this.setStatus(this.host.t('sbNoSpace'), 'error');
      return;
    }
    this.objects = [...this.objects, spot];
    this.selectedName = name;
    this.setStatus('');
    void this.commitLive();
  }

  private removeObject(name: string) {
    this.objects = this.objects
      .filter((o) => o.name !== name)
      .map((o) => (o.jitterWith === name ? { ...o, jitterWith: undefined } : o));
    if (this.selectedName === name) this.selectedName = undefined;
    this.setStatus('');
    void this.commitLive();
  }

  private rotateSelected(deltaDeg: number) {
    if (!this.selectedName) return;
    const spec = this.host.getSpec();
    const obj = this.objects.find((o) => o.name === this.selectedName);
    const entry = spec.objects.find((o) => o.name === this.selectedName);
    if (!obj || !entry) return;
    const nextYaw = obj.yawRad + (deltaDeg * Math.PI) / 180;
    const [cx, cy] = clampXYToTable(entry, obj.positionM[0], obj.positionM[1], this.ground, nextYaw);
    const next = this.objects.map((o) =>
      o.name === obj.name ? { ...o, positionM: [cx, cy, o.positionM[2]] as Vec3, yawRad: Math.round(nextYaw * 1e4) / 1e4 } : o,
    );
    const check = validateSandboxObjects(next, spec, this.ground);
    if (!check.ok) {
      this.setStatus(check.error, 'error');
      return;
    }
    this.objects = next;
    this.setStatus('');
    void this.commitLive();
  }

  private nudgeSelected(dx: number, dy: number) {
    if (!this.selectedName) return;
    const spec = this.host.getSpec();
    const obj = this.objects.find((o) => o.name === this.selectedName);
    const entry = spec.objects.find((o) => o.name === this.selectedName);
    if (!obj || !entry) return;
    const { tableTopM } = tableOf(this.ground);
    const [cx, cy] = clampXYToTable(entry, obj.positionM[0] + dx, obj.positionM[1] + dy, this.ground, obj.yawRad);
    const z = restingZ(entry, tableTopM, obj.yawRad, obj.rollRad, obj.pitchRad);
    const next = this.objects.map((o) =>
      o.name === obj.name ? { ...o, positionM: [cx, cy, z] as Vec3, jitterWith: undefined } : o,
    );
    const check = validateSandboxObjects(next, spec, this.ground);
    if (!check.ok) {
      this.setStatus(check.error, 'error');
      return;
    }
    this.objects = next;
    this.setStatus('');
    void this.commitLive();
  }

  private placeSelectedInside(containerName: string) {
    if (!this.selectedName) return;
    const res = placeInsideContainer(this.selectedName, containerName, this.objects, this.host.getSpec(), this.ground);
    if (!res.ok) {
      this.setStatus(res.error, 'error');
      return;
    }
    this.objects = res.objects;
    this.setStatus('');
    void this.commitLive();
  }

  private placePickedDeterministically() {
    if (!this.pickedAssets.size) return;
    const spec = this.host.getSpec();
    let placedCount = 0;
    for (const name of this.pickedAssets) {
      if (this.objects.some((o) => o.name === name)) continue;
      const entry = spec.objects.find((o) => o.name === name);
      if (!entry) continue;
      const spot = findFreeSpot(entry, this.objects, spec, this.ground);
      if (spot) {
        this.objects = [...this.objects, spot];
        placedCount++;
      }
    }
    this.pickedAssets.clear();
    this.renderPickedBar();
    if (placedCount > 0) {
      this.setStatus('');
      void this.commitLive();
    } else {
      this.renderCatalogStates();
    }
  }

  private toolLabel(name: string): string {
    const map: Record<string, Key> = {
      search_catalog: 'sbLogSearch',
      get_scene: 'sbLogInspect',
      set_scene: 'sbLogSetScene',
      place_object: 'sbLogPlace',
      remove_object: 'sbLogRemove',
    };
    return map[name] ? this.host.t(map[name]) : name;
  }

  private appendLogStep(tag: string, detail: string, ok = true) {
    const steps = el('sb-log-steps');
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

  private async runAiCompose(usePickedOnly = false) {
    if (this.composing) {
      this.composeAbort?.abort();
      return;
    }
    const instruction = el<HTMLInputElement>('sb-ai-prompt').value.trim();
    const selectedAssets = [...this.pickedAssets];
    if (!instruction && !selectedAssets.length) {
      el<HTMLInputElement>('sb-ai-prompt').focus();
      return;
    }
    const endpoint = this.host.getVlmStore().resolve('scene');
    if (!endpoint.configured || !endpoint.model) {
      this.setStatus(this.host.t('sbNeedVlm'), 'error');
      this.host.openSettings();
      return;
    }

    const ac = new AbortController();
    this.composeAbort = ac;
    this.composing = true;
    const startedAt = performance.now();
    const goBtn = el<HTMLButtonElement>('sb-ai-go');
    goBtn.textContent = this.host.t('sbAiStop');
    goBtn.className = 'outline sb-ai-btn';
    el<HTMLButtonElement>('sb-ai-compose').disabled = true;

    const logBox = el('sb-agent-log');
    const logDot = el('sb-log-dot');
    const logModel = el('sb-log-model');
    const logElapsed = el('sb-log-elapsed');
    const logSteps = el('sb-log-steps');
    const logStream = el('sb-log-stream');
    logBox.hidden = false;
    logDot.dataset.state = 'running';
    logModel.textContent = endpoint.model;
    logElapsed.textContent = '0.0s';
    logSteps.replaceChildren();
    logStream.textContent = '';
    logStream.hidden = true;
    this.setStatus('');

    this.composeTimer = setInterval(() => {
      logElapsed.textContent = `${((performance.now() - startedAt) / 1000).toFixed(1)}s`;
    }, 100);

    let streamText = '';
    const onEvent = (ev: SceneAgentEvent) => {
      if (ev.type === 'turn' && ev.turn > 1) {
        this.appendLogStep(this.host.t('sbLogTurn').replace('{n}', String(ev.turn)), '…');
      } else if (ev.type === 'reasoning' || ev.type === 'text') {
        streamText += ev.delta;
        // Keep the live preview compact so the asset thumbnails stay in view.
        const preview = streamText.trim().slice(-240);
        logStream.textContent = preview;
        logStream.hidden = !preview;
        logStream.scrollTop = logStream.scrollHeight;
      } else if (ev.type === 'tool_call') {
        this.appendLogStep(this.toolLabel(ev.name), ev.summary);
      } else if (ev.type === 'tool_result') {
        const last = logSteps.lastElementChild;
        const detailEl = last?.querySelector<HTMLElement>('.sb-log-step-detail');
        if (last && detailEl) {
          (last as HTMLElement).dataset.ok = String(ev.ok);
          detailEl.textContent = detailEl.textContent ? `${detailEl.textContent} → ${ev.summary}` : ev.summary;
        }
      }
    };

    try {
      const result = await runSceneAgent(
        {
          instruction: instruction || this.host.t('sbAiDefaultArrange'),
          selectedAssets: selectedAssets.length ? selectedAssets : undefined,
          currentObjects: !usePickedOnly && this.objects.length ? this.objects : undefined,
          spec: this.host.getSpec(),
          ground: this.ground,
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
        {
          signal: ac.signal,
          onEvent,
          onSceneUpdate: async (nextObjects, meta) => {
            this.objects = nextObjects;
            this.sceneId = meta.id;
            el<HTMLInputElement>('sb-task-id').value = meta.id;
            if (meta.prompt) {
              el<HTMLTextAreaElement>('sb-task-prompt').value = meta.prompt;
              this.host.setTaskPrompt(meta.prompt);
            }
            this.selectedName = nextObjects[0]?.name;
            await this.commitLive();
          },
        },
      );

      logElapsed.textContent = `${((performance.now() - startedAt) / 1000).toFixed(1)}s`;
      if (!result.objects.length) {
        logDot.dataset.state = 'error';
        this.setStatus(this.host.t('sbAiEmpty'), 'error');
        return;
      }
      logDot.dataset.state = 'ok';
      this.objects = result.objects;
      this.sceneId = result.task.id;
      el<HTMLInputElement>('sb-task-id').value = result.task.id;
      if (result.prompt) {
        el<HTMLTextAreaElement>('sb-task-prompt').value = result.prompt;
        this.host.setTaskPrompt(result.prompt);
      }
      this.selectedName = result.objects[0]?.name;
      this.pickedAssets.clear();
      this.renderPickedBar();
      const summary = this.host.t('sbAiPlaced').replace('{n}', String(result.objects.length));
      this.setStatus(result.notes ? `${summary} · ${result.notes}` : summary, 'ok');
    } catch (err) {
      logElapsed.textContent = `${((performance.now() - startedAt) / 1000).toFixed(1)}s`;
      if (ac.signal.aborted) {
        logDot.dataset.state = 'error';
        this.setStatus(this.host.t('sbAiStopped'));
      } else {
        logDot.dataset.state = 'error';
        this.setStatus(err instanceof Error ? err.message : String(err), 'error');
      }
    } finally {
      if (this.composeTimer) clearInterval(this.composeTimer);
      this.composeTimer = undefined;
      this.composeAbort = undefined;
      this.composing = false;
      goBtn.textContent = this.host.t('sbAiGenerate');
      goBtn.className = 'primary sb-ai-btn';
      el<HTMLButtonElement>('sb-ai-compose').disabled = false;
    }
  }

  private renderFilters() {
    const spec = this.host.getSpec();
    const all = listCatalogObjects(spec);
    const counts = new Map<ObjectCategory, number>([['all', all.length]]);
    for (const item of all) counts.set(item.category, (counts.get(item.category) ?? 0) + 1);

    const defs: [ObjectCategory, Key][] = [
      ['all', 'filterAll'],
      ['container', 'sbCatContainer'],
      ['articulated', 'sbCatArticulated'],
      ['props', 'sbCatProps'],
      ['fixed', 'sbCatFixed'],
    ];
    const activeDefs = defs.filter(([cat]) => cat === 'all' || (counts.get(cat) ?? 0) > 0);
    const bar = el('sb-filters');
    // Hide the filter row completely when everything belongs to a single category (e.g. bare Ymir's 3 blocks).
    bar.hidden = activeDefs.length <= 2;
    bar.replaceChildren(
      ...activeDefs.map(([cat, key]) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'tpk-filter';
        btn.dataset.cat = cat;
        btn.setAttribute('aria-pressed', String(this.category === cat));
        btn.textContent = `${this.host.t(key)} ${counts.get(cat) ?? 0}`;
        return btn;
      }),
    );
  }

  private renderCatalog() {
    const spec = this.host.getSpec();
    const query = this.search.trim().toLowerCase();
    const items = listCatalogObjects(spec, { category: this.category }).filter((item) => {
      if (!query) return true;
      const label = this.host.objectLabel(item.name).toLowerCase();
      return item.name.toLowerCase().includes(query) || label.includes(query);
    });

    const grid = el('sb-grid');
    this.thumbObserver?.disconnect();
    const loadThumb = (img: HTMLImageElement, name: string) => {
      if (img.dataset.loaded === '1') return;
      img.dataset.loaded = '1';
      const cached = this.host.thumbnails.get(name);
      if (cached) {
        img.src = cached;
        img.hidden = false;
        return;
      }
      void this.host.thumbnails.request(name).then((url) => {
        if (!url || !img.isConnected) return;
        img.src = url;
        img.hidden = false;
      });
    };

    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          const card = entry.target as HTMLElement;
          const img = card.querySelector<HTMLImageElement>('img.sb-thumb-img');
          const name = card.dataset.object;
          if (img && name) loadThumb(img, name);
          observer.unobserve(card);
        }
      },
      { root: el('sb-catalog-scroll'), rootMargin: '120px 0px' },
    );
    this.thumbObserver = observer;

    const placedSet = new Set(this.objects.map((o) => o.name));
    grid.replaceChildren(
      ...items.map((item, idx) => {
        const card = document.createElement('div');
        card.className = 'sb-card';
        card.dataset.object = item.name;
        card.dataset.placed = String(placedSet.has(item.name));
        card.dataset.picked = String(this.pickedAssets.has(item.name));
        card.draggable = true;
        card.tabIndex = 0;
        card.setAttribute('role', 'button');
        const label = this.host.objectLabel(item.name);
        card.title = `${label} (${item.sizeM.map((v) => Math.round(v * 100)).join('×')} cm)`;

        const thumb = document.createElement('div');
        thumb.className = 'sb-thumb';
        const swatch = document.createElement('span');
        swatch.className = 'sb-thumb-swatch';
        swatch.style.background = item.color;
        const img = document.createElement('img');
        img.className = 'sb-thumb-img';
        img.alt = label;
        img.draggable = false;
        img.hidden = true;
        thumb.append(swatch, img);

        const pickBtn = document.createElement('button');
        pickBtn.type = 'button';
        pickBtn.className = 'sb-pick-btn';
        pickBtn.dataset.pick = item.name;
        pickBtn.setAttribute('aria-pressed', String(this.pickedAssets.has(item.name)));
        pickBtn.title = this.host.t('sbPickForAgent');
        pickBtn.innerHTML = '<svg aria-hidden="true"><use href="#i-check" /></svg>';
        thumb.append(pickBtn);

        if (item.isContainer || item.joints.length > 0) {
          const badge = document.createElement('span');
          badge.className = 'sb-card-badge';
          badge.textContent = this.host.t(item.isContainer ? 'sbBadgeContainer' : 'sbBadgeJointed');
          thumb.append(badge);
        }

        const nameEl = document.createElement('span');
        nameEl.className = 'sb-card-name';
        nameEl.textContent = label;
        card.append(thumb, nameEl);

        if (idx < 15) loadThumb(img, item.name);
        else observer.observe(card);
        return card;
      }),
    );
    el('sb-empty-catalog').hidden = items.length > 0;
  }

  private renderCatalogStates() {
    const placedSet = new Set(this.objects.map((o) => o.name));
    for (const card of el('sb-grid').querySelectorAll<HTMLElement>('.sb-card')) {
      const name = card.dataset.object!;
      card.dataset.placed = String(placedSet.has(name));
      card.dataset.picked = String(this.pickedAssets.has(name));
      const pickBtn = card.querySelector<HTMLButtonElement>('.sb-pick-btn');
      pickBtn?.setAttribute('aria-pressed', String(this.pickedAssets.has(name)));
    }
  }

  private renderPickedBar() {
    const bar = el('sb-picked-bar');
    bar.hidden = this.pickedAssets.size === 0;
    const list = el('sb-picked-chips');
    list.replaceChildren(
      ...[...this.pickedAssets].map((name) => {
        const chip = document.createElement('span');
        chip.className = 'sb-chip';
        const label = document.createElement('span');
        label.textContent = this.host.objectLabel(name);
        const del = document.createElement('button');
        del.type = 'button';
        del.className = 'sb-chip-x';
        del.dataset.unpick = name;
        del.textContent = '×';
        chip.append(label, del);
        return chip;
      }),
    );
  }

  private renderPlacedList() {
    const list = el('sb-placed-list');
    el('sb-placed-count').textContent = String(this.objects.length);
    el<HTMLButtonElement>('sb-clear').disabled = this.objects.length === 0;
    el<HTMLButtonElement>('sb-export').disabled = this.objects.length === 0;
    el<HTMLButtonElement>('sb-save').disabled = this.objects.length === 0;
    if (!this.objects.length) {
      list.innerHTML = `<span class="sb-placed-empty">${this.host.t('sbTableEmpty')}</span>`;
      return;
    }
    list.replaceChildren(
      ...this.objects.map((obj) => {
        const chip = document.createElement('div');
        chip.className = 'sb-placed-chip';
        chip.dataset.selected = String(obj.name === this.selectedName);

        const sel = document.createElement('button');
        sel.type = 'button';
        sel.className = 'sb-placed-select';
        sel.dataset.selectObj = obj.name;
        sel.textContent = this.host.objectLabel(obj.name);

        const del = document.createElement('button');
        del.type = 'button';
        del.className = 'sb-chip-x';
        del.dataset.removeObj = obj.name;
        del.title = this.host.t('sbRemove');
        del.textContent = '×';

        chip.append(sel, del);
        return chip;
      }),
    );
  }

  private renderStageBar() {
    const bar = el('sb-stage-bar');
    if (!this.active) {
      bar.hidden = true;
      return;
    }
    bar.hidden = false;
    const hint = el('sb-stage-hint');
    const actions = el('sb-stage-actions');
    const obj = this.selectedName ? this.objects.find((o) => o.name === this.selectedName) : undefined;
    if (!obj) {
      hint.hidden = false;
      actions.hidden = true;
      return;
    }
    hint.hidden = true;
    actions.hidden = false;
    el('sb-sel-name').textContent = this.host.objectLabel(obj.name);

    const spec = this.host.getSpec();
    const containers = this.objects.filter(
      (o) => o.name !== obj.name && Boolean(spec.objects.find((e) => e.name === o.name)?.interiorM),
    );
    const intoWrap = el('sb-into-wrap');
    intoWrap.hidden = containers.length === 0;
    intoWrap.replaceChildren(
      ...containers.slice(0, 3).map((c) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'sb-stage-btn';
        btn.dataset.into = c.name;
        btn.textContent = this.host.t('sbPutInto').replace('{target}', this.host.objectLabel(c.name));
        return btn;
      }),
    );
  }

  private bindEvents() {
    el('sb-back').addEventListener('click', () => this.close(true));
    el('sb-clear').addEventListener('click', () => {
      this.objects = [];
      this.selectedName = undefined;
      this.setStatus('');
      void this.commitLive();
    });
    el('sb-export').addEventListener('click', () => {
      if (!this.objects.length) return;
      const task = this.currentTask();
      const blob = new Blob([JSON.stringify(task, null, 2) + '\n'], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${task.id}.json`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
    el('sb-save').addEventListener('click', async () => {
      if (!this.objects.length) return;
      const task = this.currentTask();
      await this.host.onSaveTask(task);
      this.close(false);
    });

    el('sb-search').addEventListener('input', (e) => {
      this.search = (e.target as HTMLInputElement).value;
      this.renderCatalog();
    });
    el('sb-filters').addEventListener('click', (e) => {
      const cat = (e.target as Element).closest<HTMLElement>('[data-cat]')?.dataset.cat as ObjectCategory | undefined;
      if (!cat) return;
      this.category = cat;
      this.renderFilters();
      this.renderCatalog();
    });

    el('sb-grid').addEventListener('click', (e) => {
      const pickBtn = (e.target as Element).closest<HTMLElement>('[data-pick]');
      if (pickBtn) {
        e.stopPropagation();
        const name = pickBtn.dataset.pick!;
        if (this.pickedAssets.has(name)) this.pickedAssets.delete(name);
        else this.pickedAssets.add(name);
        this.renderCatalogStates();
        this.renderPickedBar();
        return;
      }
      const card = (e.target as Element).closest<HTMLElement>('.sb-card');
      if (card?.dataset.object) this.addObjectAt(card.dataset.object);
    });
    el('sb-grid').addEventListener('keydown', (e) => {
      if (e.key !== 'Enter' && e.key !== ' ') return;
      const card = (e.target as Element).closest<HTMLElement>('.sb-card');
      if (!card?.dataset.object) return;
      e.preventDefault();
      this.addObjectAt(card.dataset.object);
    });
    el('sb-grid').addEventListener('dragstart', (e) => {
      const card = (e.target as Element).closest<HTMLElement>('.sb-card');
      const name = card?.dataset.object;
      if (!name || !e.dataTransfer) return;
      this.draggingCatalogName = name;
      e.dataTransfer.effectAllowed = 'copy';
      e.dataTransfer.setData('application/x-ymir-object', name);
      e.dataTransfer.setData('text/plain', name);
    });
    el('sb-grid').addEventListener('dragend', () => {
      this.draggingCatalogName = undefined;
      this.syncOverlay();
    });

    el('sb-picked-chips').addEventListener('click', (e) => {
      const name = (e.target as Element).closest<HTMLElement>('[data-unpick]')?.dataset.unpick;
      if (!name) return;
      this.pickedAssets.delete(name);
      this.renderCatalogStates();
      this.renderPickedBar();
    });
    el('sb-place-picked').addEventListener('click', () => this.placePickedDeterministically());
    el('sb-ai-compose').addEventListener('click', () => void this.runAiCompose(true));
    el('sb-ai-go').addEventListener('click', () => void this.runAiCompose(false));
    el('sb-log-close').addEventListener('click', () => {
      el('sb-agent-log').hidden = true;
    });
    el('sb-task-id').addEventListener('input', (e) => {
      const val = (e.target as HTMLInputElement).value.trim();
      if (val) this.sceneId = val;
    });
    el('sb-task-prompt').addEventListener('input', (e) => {
      this.host.setTaskPrompt((e.target as HTMLTextAreaElement).value);
    });
    el('sb-rewrite-btn').addEventListener('click', () => {
      void this.host.onRewritePrompt((text, tone) => {
        this.setStatus(text, tone);
        el<HTMLTextAreaElement>('sb-task-prompt').value = this.host.getTaskPrompt();
      });
    });
    el('sb-ai-prompt').addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        void this.runAiCompose(false);
      }
    });

    el('sb-placed-list').addEventListener('click', (e) => {
      const rem = (e.target as Element).closest<HTMLElement>('[data-remove-obj]')?.dataset.removeObj;
      if (rem) {
        this.removeObject(rem);
        return;
      }
      const sel = (e.target as Element).closest<HTMLElement>('[data-select-obj]')?.dataset.selectObj;
      if (sel) this.selectObject(sel);
    });

    el('sb-rot-ccw').addEventListener('click', () => this.rotateSelected(45));
    el('sb-rot-cw').addEventListener('click', () => this.rotateSelected(-45));
    el('sb-delete').addEventListener('click', () => {
      if (this.selectedName) this.removeObject(this.selectedName);
    });
    el('sb-into-wrap').addEventListener('click', (e) => {
      const target = (e.target as Element).closest<HTMLElement>('[data-into]')?.dataset.into;
      if (target) this.placeSelectedInside(target);
    });

    // Direct 3D drag-and-drop from Asset Catalog onto the tabletop canvas.
    const stage = el('stage');
    stage.addEventListener('dragover', (e) => {
      if (!this.active || !this.draggingCatalogName || this.host.isLocked()) return;
      e.preventDefault();
      e.stopPropagation();
      if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
      const view = this.host.getView();
      const spec = this.host.getSpec();
      const pt = view.pickTablePoint(e.clientX, e.clientY);
      const entry = spec.objects.find((o) => o.name === this.draggingCatalogName);
      if (!pt || !entry) return;
      const [cx, cy] = clampXYToTable(entry, pt[0], pt[1], this.ground, 0);
      const container = findContainerUnder(entry.name, cx, cy, this.objects, spec);
      const containerObj = container ? this.objects.find((o) => o.name === container) : undefined;
      const others = this.objects.filter((o) => o.name !== entry.name);
      const z = restingZ(entry, tableOf(this.ground).tableTopM, 0);
      const valid =
        Boolean(containerObj) ||
        validateSandboxObjects([...others, { name: entry.name, positionM: [cx, cy, z], yawRad: 0 }], spec, this.ground).ok;
      view.setSceneOverlay({
        positionM: [cx, cy, z],
        radiusM: this.radiusOf(entry.name, 0),
        valid,
        ...(containerObj && {
          containerTarget: { positionM: containerObj.positionM, radiusM: this.radiusOf(containerObj.name, containerObj.yawRad) },
        }),
      });
    });
    stage.addEventListener('dragleave', (e) => {
      if (!this.active || !this.draggingCatalogName) return;
      if (!stage.contains(e.relatedTarget as Node | null)) this.syncOverlay();
    });
    stage.addEventListener('drop', (e) => {
      if (!this.active || !this.draggingCatalogName || this.host.isLocked()) return;
      e.preventDefault();
      e.stopPropagation();
      const name = this.draggingCatalogName;
      this.draggingCatalogName = undefined;
      const pt = this.host.getView().pickTablePoint(e.clientX, e.clientY);
      this.addObjectAt(name, pt ? [pt[0], pt[1]] : undefined);
    });

    // Direct 3D object dragging & yaw-handle spinning on the canvas (capture phase so OrbitControls yields).
    const canvas = el('canvas');
    canvas.addEventListener(
      'pointerdown',
      (e) => {
        if (!this.active || e.button !== 0 || this.host.isLocked()) return;
        const view = this.host.getView();
        const hit = view.pickSceneTarget(e.clientX, e.clientY);
        if (!hit) {
          if (this.selectedName) this.selectObject(undefined);
          return;
        }
        const obj = this.objects.find((o) => o.name === hit.name);
        if (!obj) return;
        e.preventDefault();
        e.stopImmediatePropagation();
        canvas.setPointerCapture(e.pointerId);
        view.setOrbitEnabled(false);
        view.beginObjectDrag(obj.name);
        this.selectedName = obj.name;
        this.renderPlacedList();
        this.renderStageBar();
        stage.classList.add('sb-dragging');

        if (hit.kind === 'yaw-handle') {
          this.drag = {
            kind: 'yaw',
            name: obj.name,
            pointerId: e.pointerId,
            originPos: [...obj.positionM] as Vec3,
            originYaw: obj.yawRad,
            currentYaw: obj.yawRad,
            valid: true,
          };
        } else {
          const pt = view.pickTablePoint(e.clientX, e.clientY);
          const grabOffset: [number, number] = pt
            ? [obj.positionM[0] - pt[0], obj.positionM[1] - pt[1]]
            : [0, 0];
          this.drag = {
            kind: 'move',
            name: obj.name,
            pointerId: e.pointerId,
            originPos: [...obj.positionM] as Vec3,
            grabOffset,
            currentPos: [...obj.positionM] as Vec3,
            originYaw: obj.yawRad,
            currentYaw: obj.yawRad,
            moved: false,
            valid: true,
          };
          this.syncOverlay();
        }
      },
      true,
    );

    canvas.addEventListener(
      'pointermove',
      (e) => {
        if (!this.active || this.host.isLocked()) return;
        const view = this.host.getView();
        const spec = this.host.getSpec();
        if (!this.drag) {
          const hit = view.pickSceneTarget(e.clientX, e.clientY);
          stage.classList.toggle('sb-hover-yaw', hit?.kind === 'yaw-handle');
          stage.classList.toggle('sb-hover-obj', hit?.kind === 'object');
          view.setSceneHandleHover(hit?.kind === 'yaw-handle');
          return;
        }
        if (e.pointerId !== this.drag.pointerId) return;
        e.preventDefault();
        e.stopImmediatePropagation();
        const pt = view.pickTablePoint(e.clientX, e.clientY);
        const entry = spec.objects.find((o) => o.name === this.drag!.name);
        if (!pt || !entry) return;

        if (this.drag.kind === 'yaw') {
          const rawYaw = Math.atan2(pt[1] - this.drag.originPos[1], pt[0] - this.drag.originPos[0]);
          const step = e.shiftKey ? Math.PI / 180 : Math.PI / 12;
          const snapped = Math.round(rawYaw / step) * step;
          this.drag.currentYaw = snapped;
          const next = this.objects.map((o) =>
            o.name === this.drag!.name ? { ...o, yawRad: Math.round(snapped * 1e4) / 1e4 } : o,
          );
          this.drag.valid = validateSandboxObjects(next, spec, this.ground).ok;
          view.previewObjectDrag(this.drag.name, this.drag.originPos, this.drag.originPos, snapped - this.drag.originYaw);
          view.setSceneOverlay({
            name: this.drag.name,
            positionM: this.drag.originPos,
            radiusM: this.radiusOf(this.drag.name, snapped),
            yawRad: snapped,
            valid: this.drag.valid,
          });
          return;
        }

        const rawX = pt[0] + this.drag.grabOffset[0];
        const rawY = pt[1] + this.drag.grabOffset[1];
        const [cx, cy] = clampXYToTable(entry, rawX, rawY, this.ground, this.drag.currentYaw);
        const { tableTopM } = tableOf(this.ground);
        const z = restingZ(entry, tableTopM, this.drag.currentYaw);
        this.drag.currentPos = [cx, cy, z];
        this.drag.moved =
          this.drag.moved ||
          Math.hypot(cx - this.drag.originPos[0], cy - this.drag.originPos[1]) > 0.004;

        const container = findContainerUnder(this.drag.name, cx, cy, this.objects, spec);
        const containerObj = container ? this.objects.find((o) => o.name === container) : undefined;
        this.drag.containerTarget = container;

        const next = this.objects.map((o) =>
          o.name === this.drag!.name
            ? { ...o, positionM: this.drag!.kind === 'move' ? this.drag!.currentPos : o.positionM, yawRad: this.drag!.currentYaw, jitterWith: undefined }
            : o,
        );
        this.drag.valid = Boolean(containerObj) || validateSandboxObjects(next, spec, this.ground).ok;
        view.previewObjectDrag(
          this.drag.name,
          this.drag.originPos,
          this.drag.currentPos,
          this.drag.currentYaw - this.drag.originYaw,
        );
        view.setSceneOverlay({
          name: this.drag.name,
          positionM: this.drag.currentPos,
          radiusM: this.radiusOf(this.drag.name, this.drag.currentYaw),
          yawRad: this.drag.currentYaw,
          valid: this.drag.valid,
          ...(containerObj && {
            containerTarget: {
              positionM: containerObj.positionM,
              radiusM: this.radiusOf(containerObj.name, containerObj.yawRad),
            },
          }),
        });
      },
      true,
    );

    // Wheel rotates the object smoothly while dragging it!
    canvas.addEventListener(
      'wheel',
      (e) => {
        if (!this.active || !this.drag || this.drag.kind !== 'move' || this.host.isLocked()) return;
        e.preventDefault();
        e.stopImmediatePropagation();
        const delta = (e.deltaY > 0 ? -1 : 1) * (e.shiftKey ? Math.PI / 36 : Math.PI / 12);
        this.drag.currentYaw += delta;
        this.drag.moved = true;
        const view = this.host.getView();
        const spec = this.host.getSpec();
        const next = this.objects.map((o) =>
          o.name === this.drag!.name
            ? { ...o, positionM: this.drag!.kind === 'move' ? this.drag!.currentPos : o.positionM, yawRad: this.drag!.currentYaw, jitterWith: undefined }
            : o,
        );
        this.drag.valid = Boolean(this.drag.containerTarget) || validateSandboxObjects(next, spec, this.ground).ok;
        view.previewObjectDrag(
          this.drag.name,
          this.drag.originPos,
          this.drag.currentPos,
          this.drag.currentYaw - this.drag.originYaw,
        );
        view.setSceneOverlay({
          name: this.drag.name,
          positionM: this.drag.currentPos,
          radiusM: this.radiusOf(this.drag.name, this.drag.currentYaw),
          yawRad: this.drag.currentYaw,
          valid: this.drag.valid,
        });
      },
      { capture: true, passive: false },
    );

    const finishDrag = (e: PointerEvent) => {
      if (!this.drag || e.pointerId !== this.drag.pointerId) return;
      const drag = this.drag;
      this.drag = undefined;
      if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
      const view = this.host.getView();
      const spec = this.host.getSpec();
      if (this.host.isLocked()) {
        view.previewObjectDrag(drag.name, drag.originPos, drag.originPos, 0);
        view.endObjectDrag();
        view.setOrbitEnabled(true);
        stage.classList.remove('sb-dragging');
        this.syncOverlay();
        return;
      }
      view.endObjectDrag();
      view.setOrbitEnabled(true);
      stage.classList.remove('sb-dragging');

      if (drag.kind === 'yaw') {
        if (drag.valid && Math.abs(drag.currentYaw - drag.originYaw) > 1e-4) {
          this.objects = this.objects.map((o) =>
            o.name === drag.name ? { ...o, yawRad: Math.round(drag.currentYaw * 1e4) / 1e4 } : o,
          );
          this.setStatus('');
          void this.commitLive();
        } else {
          void this.commitLive();
        }
        return;
      }

      if (!drag.moved) {
        this.syncOverlay();
        return;
      }

      if (drag.containerTarget) {
        const res = placeInsideContainer(drag.name, drag.containerTarget, this.objects, spec, this.ground);
        if (res.ok) {
          this.objects = res.objects;
          this.setStatus('');
          void this.commitLive();
          return;
        }
      }

      const next = this.objects.map((o) =>
        o.name === drag.name
          ? {
              ...o,
              positionM: drag.currentPos,
              yawRad: Math.round(drag.currentYaw * 1e4) / 1e4,
              jitterWith: undefined,
            }
          : o,
      );
      if (validateSandboxObjects(next, spec, this.ground).ok) {
        this.objects = next;
        this.setStatus('');
      } else {
        // Auto-snap to nearest free spot near release point if slightly colliding!
        const entry = spec.objects.find((o) => o.name === drag.name);
        const others = this.objects.filter((o) => o.name !== drag.name);
        const spot = entry ? findFreeSpot(entry, others, spec, this.ground, [drag.currentPos[0], drag.currentPos[1]], drag.currentYaw) : undefined;
        if (spot) {
          this.objects = [...others, spot];
          this.setStatus('');
        } else {
          this.setStatus(this.host.t('sbOverlapReverted'), 'error');
        }
      }
      void this.commitLive();
    };
    canvas.addEventListener('pointerup', finishDrag, true);
    canvas.addEventListener('pointercancel', finishDrag, true);

    window.addEventListener('keydown', (e) => {
      if (!this.active || this.host.isLocked()) return;
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable)) return;
      if (e.key === 'Escape') {
        if (this.selectedName) this.selectObject(undefined);
        else this.close(true);
        return;
      }
      if (!this.selectedName) return;
      const step = e.shiftKey ? 0.002 : 0.01;
      if (e.key === 'q' || e.key === 'Q') {
        e.preventDefault();
        this.rotateSelected(e.shiftKey ? 5 : 15);
      } else if (e.key === 'e' || e.key === 'E') {
        e.preventDefault();
        this.rotateSelected(e.shiftKey ? -5 : -15);
      } else if (e.key === 'Delete' || e.key === 'Backspace') {
        e.preventDefault();
        this.removeObject(this.selectedName);
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        this.nudgeSelected(step, 0);
      } else if (e.key === 'ArrowDown') {
        e.preventDefault();
        this.nudgeSelected(-step, 0);
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        this.nudgeSelected(0, step);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        this.nudgeSelected(0, -step);
      }
    });
  }
}
