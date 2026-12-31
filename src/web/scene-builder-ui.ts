import { assetOf, catalogEntry, type Vec3, type Workcell } from '../sim/contract';
import { sceneGround, tableOf, type SceneGround } from '../sim/scene';
import type { Task } from '../task/task';
import {
  buildSandboxTask,
  clampXYToTable,
  extractSandboxObjects,
  findContainerUnder,
  findFreeSpot,
  findFreeSpotForExisting,
  instanceCounts,
  instanceOrdinal,
  isWithinReachZone,
  listCatalogObjects,
  moveSandboxObject,
  nextInstanceName,
  objectFootprintOffsets,
  placeInsideContainer,
  reachZoneOf,
  restingZ,
  rotateSandboxObject,
  validateSandboxObjects,
  type ObjectCategory,
  type SandboxObject,
  type WorkcellObjectEntry,
} from '../scene/builder';
import { readOpenAiChatStream, runSceneAgent, type SceneAgentEvent } from '../scene/compose';
import type { Key } from './locale';
import { canSave, composeAction, type BuilderEvent, type BuilderPhase } from './mode-state';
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
  setupLocked: () => boolean;
  builderPhase: () => BuilderPhase;
  changeBuilder: (event: BuilderEvent) => boolean;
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
  get active() {
    return this.host.builderPhase() !== 'closed';
  }
  private ground!: SceneGround;
  private objects: SandboxObject[] = [];
  private selectedName?: string;
  private pickedAssets = new Set<string>();
  private category: ObjectCategory = 'all';
  private search = '';
  private sceneId = 'custom-scene';
  private composeAbort?: AbortController;
  private composeTimer?: ReturnType<typeof setInterval>;
  private draggingCatalogName?: string;
  private drag?: DragSession;
  private composeRun: Promise<void> = Promise.resolve();
  // Settles once every change so far is applied, with whether the last one was.
  private commitChain: Promise<boolean> = Promise.resolve(true);
  private thumbObserver?: IntersectionObserver;
  private reachHinted = false;

  constructor(private readonly host: SceneBuilderHost) {
    this.bindEvents();
  }

  open(baseTask: Task, seed: number) {
    if (!this.host.changeBuilder({ type: 'openBuilder', locked: this.host.setupLocked() })) return;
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
    this.host.getView().setSceneReachZone(reachZoneOf(this.ground));
    this.syncOverlay();
  }

  close(notify = true) {
    if (!this.host.changeBuilder({ type: 'closeBuilder' })) return;
    this.composeAbort?.abort();
    this.composeAbort = undefined;
    if (this.composeTimer) clearInterval(this.composeTimer);
    this.composeTimer = undefined;
    this.cancelDrag();
    this.draggingCatalogName = undefined;
    this.host.getView().setSceneOverlay(undefined);
    this.host.getView().setSceneReachZone(undefined);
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
    el('sb-ai-go').textContent = this.host.t(this.host.builderPhase() === 'composing' ? 'sbAiStop' : 'sbAiGenerate');
    if (!this.active) return;
    if (this.reachHinted) this.showReachHint(true);
    this.renderFilters();
    this.renderCatalog();
    this.renderPickedBar();
    this.renderPlacedList();
    this.renderStageBar();
  }

  private groupNames(name: string): string[] {
    return [name, ...this.objects.filter((o) => o.jitterWith === name).map((o) => o.name)];
  }

  // What a placed object is called: its catalog object's label, and where the table holds several instances of that
  // catalog object, the instance's place among them, as "Red block #2".
  private labelOf(obj: { name: string; asset?: string }): string {
    const label = this.host.objectLabel(assetOf(obj));
    const ordinal = instanceOrdinal(obj, this.objects);
    return ordinal === undefined ? label : `${label} #${ordinal}`;
  }

  private radiusOf(obj: { name: string; asset?: string }, yawRad = 0, rollRad?: number, pitchRad?: number): number {
    const entry = catalogEntry(this.host.getSpec(), obj);
    if (!entry) return 0.05;
    const fp = objectFootprintOffsets(entry, yawRad, rollRad, pitchRad);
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
      .then(
        () => true,
        (err) => {
          this.setStatus(err instanceof Error ? err.message : String(err), 'error');
          return false;
        },
      );
    return this.commitChain;
  }

  // Saves the scene as it stands, once a running compose has stopped and every change is applied. A failure keeps the
  // Scene Builder open and says why.
  private async save() {
    if (!this.host.changeBuilder({ type: 'save', objects: this.objects.length, locked: this.host.isLocked() })) return;
    this.syncSave();
    try {
      this.composeAbort?.abort();
      await this.composeRun;
      await this.commitChain;
      if (this.host.builderPhase() !== 'saving') return;
      await this.host.onSaveTask(this.currentTask());
      this.close(false);
    } catch (err) {
      this.host.changeBuilder({ type: 'saveFailed' });
      this.setStatus(err instanceof Error ? err.message : String(err), 'error');
    } finally {
      this.syncSave();
    }
  }

  private syncSave() {
    el<HTMLButtonElement>('sb-save').disabled = !canSave(this.host.builderPhase(), this.objects.length);
  }

  private setStatus(text: string, tone: 'neutral' | 'ok' | 'error' = 'neutral') {
    const node = el('sb-status');
    node.textContent = text;
    node.dataset.tone = tone;
    node.hidden = !text;
    this.reachHinted = false;
  }

  // Says that an object is out of the arms' reach, and takes back only its own words once none is.
  private showReachHint(outside: boolean) {
    if (outside) this.setStatus(this.host.t('sbOutsideReach'));
    else if (this.reachHinted) this.setStatus('');
    this.reachHinted = outside;
  }

  private syncOverlay() {
    if (!this.active) return;
    const view = this.host.getView();
    if (!this.selectedName) {
      view.setSceneOverlay(undefined);
      this.showReachHint(false);
      return;
    }
    const obj = this.objects.find((o) => o.name === this.selectedName);
    if (!obj) {
      this.selectedName = undefined;
      view.setSceneOverlay(undefined);
      this.showReachHint(false);
      return;
    }
    const outsideReach = !isWithinReachZone(obj.positionM, this.ground);
    view.setSceneOverlay({
      name: obj.name,
      positionM: obj.positionM,
      radiusM: this.radiusOf(obj, obj.yawRad, obj.rollRad, obj.pitchRad),
      yawRad: obj.yawRad,
      valid: true,
      outsideReach,
    });
    this.showReachHint(outsideReach);
  }

  private selectObject(name?: string) {
    this.selectedName = name && this.objects.some((o) => o.name === name) ? name : undefined;
    this.renderPlacedList();
    this.renderStageBar();
    this.syncOverlay();
  }

  // Where an object goes that the operator gave no point for: in the arms' reach, or elsewhere on the table once that is full.
  private defaultSpot(entry: WorkcellObjectEntry, name: string) {
    const find = (bounds: 'reach' | 'table') =>
      findFreeSpot(entry, this.objects, this.host.getSpec(), this.ground, undefined, 0, { name, bounds });
    return find('reach') ?? find('table');
  }

  // Places one more instance of a catalog object, whatever the table holds of it already: at the preferred point or
  // inside the container there, or else at a free spot. The first instance has the catalog object's name, and each
  // further one a name of its own.
  private addObjectAt(asset: string, preferredXY?: [number, number]) {
    const spec = this.host.getSpec();
    const entry = spec.objects.find((o) => o.name === asset);
    if (!entry) return;

    const name = nextInstanceName(asset, this.objects);
    let next = preferredXY && this.containerAt({ name, asset }, preferredXY)?.objects;
    if (!next) {
      const spot = preferredXY
        ? findFreeSpot(entry, this.objects, spec, this.ground, preferredXY, 0, { name })
        : this.defaultSpot(entry, name);
      if (spot) next = [...this.objects, spot];
    }
    if (!next) {
      this.setStatus(this.host.t('sbNoSpace'), 'error');
      return;
    }
    this.objects = next;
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
    const obj = this.objects.find((o) => o.name === this.selectedName);
    if (!obj) return;
    const nextYaw = obj.yawRad + (deltaDeg * Math.PI) / 180;
    const next = rotateSandboxObject(this.objects, obj.name, nextYaw, this.host.getSpec(), this.ground, { clampXY: true });
    if (next) this.applyTransform(next.objects);
  }

  private nudgeSelected(dx: number, dy: number) {
    const obj = this.objects.find((o) => o.name === this.selectedName);
    if (!obj) return;
    const xy: [number, number] = [obj.positionM[0] + dx, obj.positionM[1] + dy];
    const next = moveSandboxObject(this.objects, obj.name, xy, this.host.getSpec(), this.ground, { detachFromGroup: true });
    if (next) this.applyTransform(next.objects);
  }

  private applyTransform(next: SandboxObject[]) {
    const check = validateSandboxObjects(next, this.host.getSpec(), this.ground);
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
      // A picked asset the table already holds an instance of stays as it is.
      if (this.objects.some((o) => assetOf(o) === name)) continue;
      const entry = spec.objects.find((o) => o.name === name);
      if (!entry) continue;
      const spot = this.defaultSpot(entry, nextInstanceName(name, this.objects));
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

  private startAiCompose(usePickedOnly = false) {
    const prompt = el<HTMLInputElement>('sb-ai-prompt');
    const endpoint = this.host.getVlmStore().resolve('scene');
    const locked = this.host.isLocked();
    const action = composeAction(this.host.builderPhase(), {
      locked,
      instruction: prompt.value,
      picked: this.pickedAssets.size,
      configured: endpoint.configured && !!endpoint.model,
    });
    switch (action) {
      case 'ignore': return;
      case 'stop': return this.composeAbort?.abort();
      case 'focusPrompt': return prompt.focus();
      case 'settings':
        this.setStatus(this.host.t('sbNeedVlm'), 'error');
        return this.host.openSettings();
      case 'start':
        if (this.host.changeBuilder({ type: 'compose', locked }))
          this.composeRun = this.runAiCompose(usePickedOnly, prompt.value.trim(), endpoint.model);
    }
  }

  private async runAiCompose(usePickedOnly: boolean, instruction: string, model: string) {
    const selectedAssets = [...this.pickedAssets];
    const ac = new AbortController();
    this.composeAbort = ac;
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
    logModel.textContent = model;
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

    // Whether the agent's last scene is the one the episode runs, or nothing while the agent has set none.
    let applied: boolean | undefined;
    try {
      const result = await runSceneAgent(
        {
          instruction: instruction || this.host.t('sbAiDefaultArrange'),
          selectedAssets: selectedAssets.length ? selectedAssets : undefined,
          currentObjects: !usePickedOnly && this.objects.length ? this.objects : undefined,
          spec: this.host.getSpec(),
          ground: this.ground,
          model,
        },
        async (messages, tools, callbacks) => {
          const response = await fetch('/vlm/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            signal: ac.signal,
            body: JSON.stringify({
              body: {
                model,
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
            // A stopped run changes nothing more, even where its reply had already arrived.
            ac.signal.throwIfAborted();
            this.objects = nextObjects;
            this.sceneId = meta.id;
            el<HTMLInputElement>('sb-task-id').value = meta.id;
            if (meta.prompt) {
              el<HTMLTextAreaElement>('sb-task-prompt').value = meta.prompt;
              this.host.setTaskPrompt(meta.prompt);
            }
            this.selectedName = nextObjects[0]?.name;
            applied = await this.commitLive();
          },
        },
      );
      ac.signal.throwIfAborted();

      logElapsed.textContent = `${((performance.now() - startedAt) / 1000).toFixed(1)}s`;
      if (!result.objects.length) {
        logDot.dataset.state = 'error';
        this.setStatus(this.host.t('sbAiEmpty'), 'error');
        return;
      }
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
      applied ??= await this.commitLive();
      // A scene that did not apply keeps its error on show.
      logDot.dataset.state = applied ? 'ok' : 'error';
      if (!applied) return;
      const summary = this.host.t('sbAiPlaced').replace('{n}', String(result.objects.length));
      this.setStatus(result.notes ? `${summary} · ${result.notes}` : summary, 'ok');
    } catch (err) {
      if (this.composeAbort !== ac) return;
      logElapsed.textContent = `${((performance.now() - startedAt) / 1000).toFixed(1)}s`;
      if (ac.signal.aborted) {
        logDot.dataset.state = 'error';
        this.setStatus(this.host.t('sbAiStopped'));
      } else {
        logDot.dataset.state = 'error';
        this.setStatus(err instanceof Error ? err.message : String(err), 'error');
      }
    } finally {
      // A closed builder may already have reopened and started a new run.
      if (!this.composeAbort || this.composeAbort === ac) {
        if (this.composeTimer) clearInterval(this.composeTimer);
        this.composeTimer = undefined;
        this.composeAbort = undefined;
        this.host.changeBuilder({ type: 'composeEnded' });
        goBtn.textContent = this.host.t('sbAiGenerate');
        goBtn.className = 'primary sb-ai-btn';
        el<HTMLButtonElement>('sb-ai-compose').disabled = false;
      }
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

    const counts = instanceCounts(this.objects);
    grid.replaceChildren(
      ...items.map((item, idx) => {
        const card = document.createElement('div');
        card.className = 'sb-card';
        card.dataset.object = item.name;
        card.dataset.placed = String(counts.has(item.name));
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

        // How many instances of the asset the table holds.
        const count = document.createElement('span');
        count.className = 'sb-card-count';
        this.showCount(count, counts.get(item.name) ?? 0);
        thumb.append(count);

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

  private showCount(badge: HTMLElement, count: number) {
    badge.hidden = count === 0;
    badge.dataset.count = String(count);
    badge.textContent = `×${count}`;
    badge.title = this.host.t('sbInstanceCount').replace('{n}', String(count));
  }

  private renderCatalogStates() {
    const counts = instanceCounts(this.objects);
    for (const card of el('sb-grid').querySelectorAll<HTMLElement>('.sb-card')) {
      const name = card.dataset.object!;
      card.dataset.placed = String(counts.has(name));
      const badge = card.querySelector<HTMLElement>('.sb-card-count');
      if (badge) this.showCount(badge, counts.get(name) ?? 0);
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
    this.syncSave();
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
        sel.textContent = this.labelOf(obj);
        sel.title = obj.name;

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
    el('sb-sel-name').textContent = this.labelOf(obj);

    const spec = this.host.getSpec();
    const containers = this.objects.filter(
      (o) => o.name !== obj.name && Boolean(catalogEntry(spec, o)?.interiorM),
    );
    const intoWrap = el('sb-into-wrap');
    intoWrap.hidden = containers.length === 0;
    intoWrap.replaceChildren(
      ...containers.slice(0, 3).map((c) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'sb-stage-btn';
        btn.dataset.into = c.name;
        btn.textContent = this.host.t('sbPutInto').replace('{target}', this.labelOf(c));
        return btn;
      }),
    );
  }

  // The container under a point and the scene with the item inside it, where it fits: an object of the scene by its
  // name, or one more instance of its asset.
  private containerAt(item: { name: string; asset?: string }, [x, y]: [number, number], objects = this.objects) {
    const spec = this.host.getSpec();
    const target = findContainerUnder(item.name, x, y, this.objects, spec);
    if (!target) return;
    const result = placeInsideContainer(item.name, target, objects, spec, this.ground, { asset: item.asset });
    if (result.ok) return { target, objects: result.objects };
  }

  private previewPlacement(obj: SandboxObject, objects: SandboxObject[], xy: [number, number], dragging: boolean) {
    const target = this.containerAt(obj, xy, objects)?.target;
    const container = target && this.objects.find((o) => o.name === target);
    const valid = validateSandboxObjects(objects, this.host.getSpec(), this.ground).ok || Boolean(container);
    const outsideReach = !isWithinReachZone(obj.positionM, this.ground);
    this.host.getView().setSceneOverlay({
      name: dragging ? obj.name : undefined,
      positionM: obj.positionM,
      radiusM: this.radiusOf(obj, obj.yawRad, obj.rollRad, obj.pitchRad),
      yawRad: obj.yawRad,
      valid,
      outsideReach,
      ...(container && {
        containerTarget: {
          positionM: container.positionM,
          radiusM: this.radiusOf(container, container.yawRad, container.rollRad, container.pitchRad),
        },
      }),
    });
    this.showReachHint(outsideReach);
    return { target, valid };
  }

  private previewMove(drag: Extract<DragSession, { kind: 'move' }>, xy: [number, number]) {
    const next = moveSandboxObject(this.objects, drag.name, xy, this.host.getSpec(), this.ground, {
      yawRad: drag.currentYaw,
      detachFromGroup: true,
    });
    if (!next) return;
    drag.currentPos = next.moved.positionM;
    const [x, y] = drag.currentPos;
    const preview = this.previewPlacement(next.moved, next.objects, [x, y], true);
    drag.containerTarget = preview.target;
    drag.valid = preview.valid;
    const view = this.host.getView();
    view.previewObjectDrag(this.groupNames(drag.name), drag.originPos, drag.currentPos, drag.currentYaw - drag.originYaw);
  }

  private endDrag(revert: boolean) {
    if (!this.drag) return;
    const { pointerId } = this.drag;
    this.drag = undefined;
    const canvas = el('canvas');
    if (canvas.hasPointerCapture(pointerId)) canvas.releasePointerCapture(pointerId);
    const view = this.host.getView();
    view.endObjectDrag(revert);
    view.setOrbitEnabled(true);
    el('stage').classList.remove('sb-dragging');
  }

  private cancelDrag() {
    if (!this.drag) return;
    this.endDrag(true);
    this.syncOverlay();
  }

  private finishDrag() {
    const drag = this.drag;
    if (!drag) return;
    if (this.host.isLocked()) return this.cancelDrag();
    const spec = this.host.getSpec();
    let next: SandboxObject[] | undefined;
    if (drag.kind === 'yaw') {
      if (!drag.valid || Math.abs(drag.currentYaw - drag.originYaw) <= 1e-4) return this.cancelDrag();
      next = rotateSandboxObject(this.objects, drag.name, drag.currentYaw, spec, this.ground)?.objects;
      if (!next || !validateSandboxObjects(next, spec, this.ground).ok) return this.cancelDrag();
    } else {
      if (!drag.moved) return this.cancelDrag();
      const [x, y] = drag.currentPos;
      const candidate = moveSandboxObject(this.objects, drag.name, [x, y], spec, this.ground, {
        yawRad: drag.currentYaw,
        detachFromGroup: true,
      });
      if (drag.containerTarget && candidate) {
        // The wheel may have changed the item's yaw since pointerdown.
        const res = placeInsideContainer(drag.name, drag.containerTarget, candidate.objects, spec, this.ground);
        if (res.ok) next = res.objects;
      }
      if (!next && candidate && validateSandboxObjects(candidate.objects, spec, this.ground).ok) next = candidate.objects;
      next ??= findFreeSpotForExisting(this.objects, drag.name, [x, y], spec, this.ground, drag.currentYaw);
      if (!next) {
        this.cancelDrag();
        this.setStatus(this.host.t('sbOverlapReverted'), 'error');
        return;
      }
    }
    this.endDrag(false);
    this.objects = next;
    this.setStatus('');
    void this.commitLive();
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
    el('sb-save').addEventListener('click', () => void this.save());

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
    el('sb-ai-compose').addEventListener('click', () => this.startAiCompose(true));
    el('sb-ai-go').addEventListener('click', () => this.startAiCompose(false));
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
        this.startAiCompose(false);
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
      // A catalog card always brings one more instance, under the name the drop will give it.
      const xy: [number, number] = [pt[0], pt[1]];
      const name = nextInstanceName(entry.name, this.objects);
      const [x, y] = clampXYToTable(entry, pt[0], pt[1], this.ground);
      const z = restingZ(entry, tableOf(this.ground).tableTopM);
      const obj: SandboxObject = {
        name,
        ...(name !== entry.name && { asset: entry.name }),
        positionM: [x, y, z],
        yawRad: 0,
      };
      this.previewPlacement(obj, [...this.objects, obj], xy, false);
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
        if (!this.active || this.drag || e.button !== 0 || this.host.isLocked()) return;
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
        view.beginObjectDrag(this.groupNames(obj.name));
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
        if (!pt) return;
        const drag = this.drag;
        if (drag.kind === 'yaw') {
          const rawYaw = Math.atan2(pt[1] - drag.originPos[1], pt[0] - drag.originPos[0]);
          const step = e.shiftKey ? Math.PI / 180 : Math.PI / 12;
          const snapped = Math.round(rawYaw / step) * step;
          const next = rotateSandboxObject(this.objects, drag.name, snapped, spec, this.ground, { clampXY: false });
          if (!next) return;
          drag.currentYaw = snapped;
          drag.valid = validateSandboxObjects(next.objects, spec, this.ground).ok;
          const obj = next.rotated;
          view.previewObjectDrag(this.groupNames(drag.name), drag.originPos, obj.positionM, snapped - drag.originYaw);
          view.setSceneOverlay({
            name: drag.name,
            positionM: obj.positionM,
            radiusM: this.radiusOf(obj, snapped, obj.rollRad, obj.pitchRad),
            yawRad: snapped,
            valid: drag.valid,
            outsideReach: !isWithinReachZone(obj.positionM, this.ground),
          });
          return;
        }

        const rawX = pt[0] + drag.grabOffset[0];
        const rawY = pt[1] + drag.grabOffset[1];
        drag.moved ||= Math.hypot(rawX - drag.originPos[0], rawY - drag.originPos[1]) > 0.004;
        if (!drag.moved) return;
        this.previewMove(drag, [rawX, rawY]);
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
        this.previewMove(this.drag, [this.drag.currentPos[0], this.drag.currentPos[1]]);
      },
      { capture: true, passive: false },
    );

    canvas.addEventListener('pointerup', (e) => {
      if (e.pointerId === this.drag?.pointerId) this.finishDrag();
    }, true);
    const cancel = (e: PointerEvent) => {
      if (e.pointerId === this.drag?.pointerId) this.cancelDrag();
    };
    canvas.addEventListener('pointercancel', cancel, true);
    canvas.addEventListener('lostpointercapture', cancel, true);

    // Capture editor shortcuts before the Workbench's Teleop key handler.
    window.addEventListener('keydown', (e) => {
      if (!this.active || this.drag || this.host.isLocked() || e.ctrlKey || e.metaKey || e.altKey) return;
      const target = e.target as HTMLElement | null;
      if (target && (['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName) || target.isContentEditable)) return;
      const step = e.shiftKey ? 0.002 : 0.01;
      if (e.key === 'Escape') {
        if (this.selectedName) this.selectObject(undefined);
        else this.close(true);
      } else if (!this.selectedName) return;
      else if (e.key === 'q' || e.key === 'Q') this.rotateSelected(e.shiftKey ? 5 : 15);
      else if (e.key === 'e' || e.key === 'E') this.rotateSelected(e.shiftKey ? -5 : -15);
      else if (e.key === 'Delete' || e.key === 'Backspace') this.removeObject(this.selectedName);
      else if (e.key === 'ArrowUp') this.nudgeSelected(step, 0);
      else if (e.key === 'ArrowDown') this.nudgeSelected(-step, 0);
      else if (e.key === 'ArrowLeft') this.nudgeSelected(0, step);
      else if (e.key === 'ArrowRight') this.nudgeSelected(0, -step);
      else return;
      e.preventDefault();
      e.stopPropagation();
    }, true);
  }
}
