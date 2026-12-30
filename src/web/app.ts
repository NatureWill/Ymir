import {
  AgentPanel,
  type AgentStatusPayload,
  type AgentVisionFrame,
  type AgentVisionPayload,
  type DriftPolicy,
} from './agent-panel';
import { ModelPicker } from './model-picker';
import { RemotePolicyOrchestratorUI } from './remote-policy-orchestrator-ui';
import { PromptRewriterUI } from './prompt-rewriter-ui';
import { SceneBuilderUI } from './scene-builder-ui';
import { SettingsModal } from './settings-modal';
import { ObjectThumbnailRenderer } from './thumbnails';
import { VlmSettingsStore } from './vlm-settings';
import type { Backend } from '../physics/backend';
import { trainingGeometry } from '../policy/remote-policy/profile';
import { brandLabel, isRemotePolicyId } from '../policy/remote-policy/registry';
import {
  RemotePolicyRun,
  type ConnectionState,
  type EpisodeHost,
  type ExposeOptions,
} from '../policy/remote-policy/run';
import { dial, SocketExchange } from '../policy/remote-policy/transport';
import { modelRoute } from '../policy/remote-policy/wire';
import {
  canonical,
  horizonRange,
  assetOf,
  catalogEntry,
  isObject,
  isRemotePolicy,
  readInstallation,
  readTaskPrompt,
  teacherStyles,
  ticksFromSeconds,
  type Command,
  type Installation,
  type PolicyProfile,
  type TeacherStyle,
  type Vec3,
  type Workcell,
} from '../sim/contract';
import { teaches } from '../task/teachers/source';
import type {
  ApproachMode,
  GripForce,
  GripMode,
  MotionFrame,
  SpeedProfile,
  ManipulationIntent,
  TeleopSide,
  TeleopTargetSide,
} from '../task/teleop';
import type { RemotePolicyTrace, Recording } from '../sim/recording';
import { primaryObject } from '../sim/rules';
import { tableOf } from '../sim/scene';
import { robotOf, seedsOf, withTaskPrompt } from '../task/task';
import { lanes } from './activity';
import type {} from './automation';
import { control, externalAgentHolds, operatorBlocked, operatorMay } from './control-lock';
import { applyInstallation, workbenchFeatures } from './features';
import { goalText, resultMetric, wording } from './goals';
import { locales, type Key } from './locale';
import { KeySounds } from './sound';
import { listed } from './tasks';
import type { ManipulationIR } from '../ir/schema';
import type { CompiledPreviewReply, Envelope, Frame, LiveStreamCommand, Reply, Request, Session, WorkspaceMode } from './protocol';
import { TeleopRemote } from './teleop-remote';
import type { GizmoHit, OverlayDensity } from './teleop-overlay';
import { isViewportRenderer } from './viewport';
import { loadHousing, type Shell } from './robot-housing';
import { loadTableLook, type TableLook } from '../render/studio';
import { WorkcellView, type CameraPreset, type ViewMode } from './view';

function el<T extends HTMLElement = HTMLElement>(id: string) {
  return document.getElementById(id) as T;
}
const select = (id: string) => el<HTMLSelectElement>(id);
let lang: 'en' | 'zh' =
  localStorage.getItem('ymir-language') === 'zh' ||
  (!localStorage.getItem('ymir-language') && navigator.language.startsWith('zh'))
    ? 'zh'
    : 'en';
// An instance of a catalog object that the locale does not name reads as its catalog object.
const words = wording(
    () => locales[lang],
    () => spec,
    (name) => session?.task.scene.objects.find((o) => o.name === name)?.asset
  ),
  { t, objectName } = words;
// The built-in tasks of the loaded station's workcell by id, with the one the workbench opens with first: the
// two-block stack where the workcell has it.
let opening = 'stack-blocks';
const presets: Record<string, unknown> = {},
  presetNames: Record<string, Key> = {};
function listPresets(robot: string) {
  // The listed tasks of this robot, or those of them the workbench is configured to show.
  const shown = workbenchFeatures().builtinTaskIds;
  const tasks = listed.filter((e) => e.task.robot === robot && (!shown || shown.includes(e.task.id)));
  if (!tasks.length) throw new Error(`The workbench lists no task for ${robot}`);
  if (!tasks.some((e) => e.task.id === opening)) opening = tasks[0].task.id;
  tasks.sort((a, b) => Number(b.task.id === opening) - Number(a.task.id === opening));
  for (const e of tasks) {
    presets[e.task.id] = e.task;
    presetNames[e.task.id] = e.title;
  }
  presetId = evalPresetId = opening;
}
// Tasks opened from files stay in this browser's list until the evaluator removes them.
const storedTasks = 'ymir-tasks';
const recentTasksStorage = 'ymir-recent-tasks';
const compactTaskThreshold = 6;
let imported: { key: string; input: unknown }[] = [];
const tasksForOtherWorkcells: unknown[] = [];
type TaskFilter = 'all' | 'recent' | 'imported' | 'teacher';
let recentTasks: string[] = (() => {
  try {
    const parsed: unknown = JSON.parse(localStorage.getItem(recentTasksStorage) ?? '[]');
    return Array.isArray(parsed) ? parsed.filter((v): v is string => typeof v === 'string').slice(0, 12) : [];
  } catch {
    return [];
  }
})();
let pickerFilter: TaskFilter = 'all';
let pickerQuery = '';
let pickerActiveKey = '';
let pickerRows: { key: string; input: unknown }[] = [];
let view: WorkcellView,
  // The decoded maps of the work surface's look, which every view of the page is built from. Undefined where the
  // workcell profile names no look.
  look: TableLook | undefined,
  // The decorative housing every view of the page shows in Orbit. Undefined when the profile has none or it could
  // not be loaded.
  shell: Shell | undefined,
  // The installation of the workcell profile the build was made for.
  installation: Installation,
  spec: Workcell,
  session: Session,
  current: Frame,
  mode: ViewMode = 'orbit';
let remote: RemotePolicyRun | undefined,
  connection: ConnectionState = 'idle';
let playing = false,
  generation = 0,
  operating: Promise<void> | undefined,
  failed = false;
let geometry: Awaited<ReturnType<typeof trainingGeometry>> | undefined;
let trustedOrigin: string | null = null;
const modelField = () => el<HTMLSelectElement>('model');
// The gateway's models for the configured key, as Bun last listed them. Listing never starts a model.
let models: { id: string; state: string }[] = [],
  modelProblem: Key | undefined,
  listing = 0;
const gatewayProblems = ['invalidKey', 'gatewayUnreachable', 'gatewayReply'] as const;
let presetId = opening;
let evalPresetId = opening;
let teleopPresetId: string | undefined;
let agentPresetId: string | undefined;
const promptDrafts = new Map<string, string>();
let workspace: WorkspaceMode = 'evaluation';
let evaluation: Session | undefined;
let teleopSession: Session | undefined;
let agentSession: Session | undefined;
let agentPanel: AgentPanel | undefined;
let agentDriftPolicy: DriftPolicy = 'abort';
let agentRunning = false;
let controlDockOpen = localStorage.getItem('ymir-control-dock') !== 'closed';
let agentTab: 'terminal' | 'context' = 'terminal';
let lastCtxPolicy: DriftPolicy | undefined;
let lastCtxGoalText = '';
let ctxToolsPopulated = false;
let refreshAgentContext: () => void = () => {};
const vlmStore = new VlmSettingsStore();
let settingsModal: SettingsModal | undefined;
let agentModelPicker: ModelPicker | undefined;
let sceneBuilder: SceneBuilderUI | undefined;
let promptRewriter: PromptRewriterUI | undefined;
let policyOrchestrator: RemotePolicyOrchestratorUI | undefined;
let orchestratorUntilTick = 0;
let thumbnailRenderer: ObjectThumbnailRenderer | undefined;
let syncAgentVlmSummary: () => void = () => {};
let replayName = '',
  hasRecording = false;
let setupChange: Promise<void> | undefined;
// Teleoperation UI state.
let handRemote: TeleopRemote;
let teleopSide: TeleopTargetSide = 'left';
let teleopHoverM = 0.06;
let teleopMotion: 'arc' | 'direct' = 'arc';
let teleopProfile: SpeedProfile = 'normal';
let teleopFrame: MotionFrame = 'table';
let teleopContactStop = false;
let teleopSlipStop = true;
let teleopReleaseLift = false;
let teleopPourPivot = false;
let teleopHudGrid = false;
let teleopGizmoDensity: OverlayDensity = (() => {
  const saved = localStorage.getItem('ymir-teleop-gizmo');
  return saved === 'off' || saved === 'minimal' || saved === 'full' ? saved : 'minimal';
})();
let teleopPosStep = 0.015;
let teleopAngStep = 15;
let teleopCamera: CameraPreset | 'head' = 'iso';
let teleopUserPaused = false;
let teleopDrag:
  | {
      side: TeleopSide | 'coop';
      kind: GizmoHit['kind'];
      anchor: Vec3;
      startHit?: Vec3;
      startX: number;
      startY: number;
      lastSent: number;
    }
  | undefined;
let teleopHoverGizmo: GizmoHit | undefined;
// How the workbench opens a run: with the station's model policy, with the task's teacher, by teleoperation, or
// without a policy, playing the joint targets Script debug edits. It offers a teacher only where its features say
// so. Otherwise a teacher drives only the run automation asks one for and the replay of a recording, and the run the
// operator opens next takes the model policy.
type Mode = 'remote-policy' | 'teacher' | 'teleop' | 'actions';
const modeOf = ({ policy }: Session): Mode =>
  policy.id === 'teleop'
    ? 'teleop'
    : policy.id === 'hold' || policy.id === 'actions'
      ? 'actions'
      : policy.id === 'teacher' && workbenchFeatures().teacher
        ? 'teacher'
        : 'remote-policy';
// The policy Evaluation runs unless the operator chooses the teacher.
const evaluationPolicy = 'remote-policy';
// The name a policy shows under: the brand's for the model policy, and the locale's for the others.
const policyName = (policy: PolicyProfile) => (isRemotePolicy(policy) ? workbenchFeatures().policyLabel : t(policy.id as Key));
// Whether a task has a teacher the operator may choose: it is scored, and a teacher is registered for it.
const teachable = (input: unknown) => isObject(input) && isObject(input.success) && teaches(String(input.id));
// The policy a button of the policy row chooses: the task's teacher, or the model policy.
const choiceOf = (button: HTMLElement): Mode => (button.dataset.value === 'teacher' ? 'teacher' : 'remote-policy');
// The teacher's controls of Evaluate, which exist only where the workbench offers teachers: its choice beside the
// model policy, and the row of its styles below the policy row.
function mountTeacherControls() {
  el('model-policy').dataset.value = workbenchFeatures().policyId;
  if (!workbenchFeatures().teacher || document.getElementById('teacher-style-row')) return;
  const choice = document.createElement('button');
  choice.type = 'button';
  choice.dataset.value = choice.dataset.i = 'teacher';
  choice.setAttribute('aria-pressed', 'false');
  el('policy').append(choice);
  const row = document.createElement('div'),
    label = document.createElement('span'),
    styles = document.createElement('div');
  row.className = 'setting';
  row.id = 'teacher-style-row';
  row.hidden = true;
  label.id = 'teacher-style-label';
  label.dataset.i = 'teacherStyle';
  styles.id = 'teacher-style';
  styles.className = 'segmented';
  styles.setAttribute('role', 'group');
  styles.setAttribute('aria-labelledby', label.id);
  for (const [style, key] of [
    ['baseline', 'teacherStyleBaseline'],
    ['human', 'teacherStyleHuman'],
  ] as const) {
    const button = document.createElement('button');
    button.type = 'button';
    button.dataset.style = style;
    button.dataset.i = key;
    styles.append(button);
  }
  row.append(label, styles);
  el('policy-row').after(row);
}
// The style the operator's teacher runs take, kept in this browser.
let teacherStyle: TeacherStyle = localStorage.getItem('ymir-teacher-style') === 'human' ? 'human' : 'baseline';
// The decorative housing shows until the operator hides it in this browser, where the workbench lets them.
let housingShown = localStorage.getItem('ymir-housing') !== 'off';
// The command ghost stays on until the evaluator turns it off in this browser.
let ghost = localStorage.getItem('ymir-ghost') !== 'off';
// Keys sound as they go down until the evaluator mutes them in this browser.
const sounds = new KeySounds(localStorage.getItem('ymir-sound') === 'off');
// The joint whose gauge follows its link in the viewport.
let pinned: number | undefined;
let workerError: Error | undefined;
const worker = new Worker(new URL('./worker.js', location.href), { type: 'module' });
const pending = new Map<number, { resolve: (value: Reply) => void; reject: (reason: Error) => void }>();
let nextId = 1;
function report(error: unknown) {
  el('message').hidden = false;
  el('message').textContent = `${t('error')} · ${error instanceof Error ? error.message : String(error)}`;
}
function request(request: Request): Promise<Reply> {
  if (workerError) return Promise.reject(workerError);
  return new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, request });
  });
}
// Bytes received in the last few seconds of the first load, for the rate and the time left.
const received: { at: number; loaded: number }[] = [];
function showDownload(loaded: number, total: number) {
  const now = performance.now();
  received.push({ at: now, loaded });
  while (received.length > 2 && now - received[1].at > 3000) received.shift();
  const bar = el<HTMLProgressElement>('loading-bar');
  bar.hidden = !total;
  if (!total) return;
  bar.value = loaded / total;
  const detail = el('loading-detail');
  if (loaded >= total) {
    detail.textContent = t('preparing');
    return;
  }
  const first = received[0],
    rate = now - first.at > 500 ? ((loaded - first.loaded) / (now - first.at)) * 1000 : 0;
  const mb = (bytes: number) => (bytes / 1e6).toFixed(1);
  const parts = [
    t('downloadRate')
      .replace('{loaded}', mb(loaded))
      .replace('{total}', mb(total))
      .replace('{rate}', rate ? mb(rate) : '—'),
  ];
  if (rate) {
    const left = Math.ceil((total - loaded) / rate);
    parts.push(
      left < 60
        ? t('secondsLeft').replace('{s}', String(left))
        : t('minutesLeft').replace('{m}', String(Math.floor(left / 60))).replace('{s}', String(left % 60))
    );
  }
  detail.textContent = parts.join(' · ');
}
worker.onmessage = ({ data: { id, reply } }: MessageEvent<Envelope>) => {
  if (reply.type === 'progress') return showDownload(reply.loaded, reply.total);
  if (!id && reply.type === 'ready') {
    view.dispose();
    spec = reply.spec;
    view = new WorkcellView(el<HTMLCanvasElement>('canvas'), reply.geometry, spec, look, shell);
    configureRenderer();
    view.inset = viewportInsets();
    view.setHeadInset(viewportInsets());
    view.onDraw = placeChip;
    view.setGhost(ghost);
    setHousing(housingShown, false);
    view.setMode(mode);
  }
  if (reply.type === 'frame') showFrame(reply.frame);
  if (reply.type === 'session') {
    view.spec = spec = reply.spec;
    if (reply.scene) view.setScene(reply.scene);
    session = reply.session;
    workspace =
      reply.workspace ?? (session.replay ? 'replay' : session.policy.id === 'teleop' ? 'teleop' : 'evaluation');
    if (workspace !== 'teleop') previewDraft();
    if (session.replay) hasRecording = true;
    else if (workspace === 'agent') agentSession = session;
    else if (workspace === 'teleop') {
      teleopSession = session;
      handRemote.reset();
    }
    else evaluation = session;
    const names = session.task.scene.objects.map((o) => o.name);
    view.showObjects(names);
    const goal = session.goal;
    sounds.scene(
      session.task.scene.objects.map((o) => catalogEntry(spec, o)),
      // A key sounds past half its travel.
      () => (goal ? 0.5 : 0)
    );
    el('sound').hidden = !sounds.keyed;
    populate();
    showFrame(reply.frame);
  }
  if (reply.type === 'empty') {
    if (workspace !== 'teleop' && workspace !== 'agent') {
      workspace = 'replay';
      populate();
    }
  }
  if (id) {
    const p = pending.get(id);
    pending.delete(id);
    if (reply.type === 'error') p?.reject(new Error(reply.message));
    else p?.resolve(reply);
  } else if (reply.type === 'error') report(reply.message);
};
worker.onerror = (event) => {
  workerError = new Error(event.message);
  for (const p of pending.values()) p.reject(workerError);
  pending.clear();
  report(workerError);
};
const option = (label: string, value: string) => new Option(label, value);
const limitField = () => el<HTMLInputElement>('time-limit');
const stopField = () => el<HTMLInputElement>('stop-on-success');
const stopPreference = () => localStorage.getItem('ymir.stopOnSuccess') !== 'false';
const promptField = () => el<HTMLTextAreaElement>('task-prompt');
function fitPrompt() {
  if (CSS.supports('field-sizing', 'content')) return;
  const field = promptField();
  if (!field.clientWidth) return;
  const scroll = field.scrollTop;
  field.style.height = 'auto';
  field.style.height = field.scrollHeight + field.offsetHeight - field.clientHeight + 'px';
  field.scrollTop = scroll;
}
function selectedPrompt() {
  return promptDrafts.get(presetId) ?? session.task.prompt ?? '';
}
function seconds(ticks: number) {
  return String(Number((ticks / spec.physicsHz).toFixed(6)));
}
function taskId(input: unknown) {
  return isObject(input) && typeof input.id === 'string' ? input.id : 'task';
}
function taskKey(input: unknown) {
  const text = canonical(input);
  return Object.keys(presets).find((key) => canonical(presets[key]) === text) ?? 'file:' + taskId(input);
}
function taskInput(key: string) {
  return key === 'custom' ? evaluation?.task : (presets[key] ?? imported.find((e) => e.key === key)?.input);
}
function storeTasks() {
  try {
    localStorage.setItem(
      storedTasks,
      JSON.stringify([...tasksForOtherWorkcells, ...imported.map((e) => e.input)])
    );
  } catch {
    /* The list still works for this visit. */
  }
}
function remember(key: string, input: unknown) {
  if (!key.startsWith('file:')) return;
  imported = [...imported.filter((e) => e.key !== key), { key, input }];
  storeTasks();
}
async function restoreTasks() {
  let saved: unknown;
  try {
    saved = JSON.parse(localStorage.getItem(storedTasks) ?? '[]');
  } catch {
    return;
  }
  if (!Array.isArray(saved)) return;
  for (const input of saved) {
    if (isRecording(input)) continue;
    if (isObject(input) && typeof input.robot === 'string' && input.robot !== robotOf(spec)) {
      tasksForOtherWorkcells.push(input);
      continue;
    }
    try {
      await request({ type: 'validateLoad', input });
      const key = taskKey(input);
      if (key.startsWith('file:')) imported = [...imported.filter((e) => e.key !== key), { key, input }];
    } catch {
      /* A task this build no longer accepts leaves the list. */
    }
  }
  storeTasks();
}
function taskTitle(key: string, input: unknown) {
  return key in presetNames ? t(presetNames[key]) : taskId(input);
}
function noteRecentTask(key: string) {
  if (!key || key === 'custom') return;
  recentTasks = [key, ...recentTasks.filter((k) => k !== key)].slice(0, 12);
  try {
    localStorage.setItem(recentTasksStorage, JSON.stringify(recentTasks));
  } catch {
    /* ignore */
  }
}
function allTasks() {
  const rows = [...Object.keys(presets).map((key) => ({ key, input: presets[key] })), ...imported];
  if (presetId === 'custom' && evaluation) rows.push({ key: 'custom', input: evaluation.task });
  return rows;
}
function taskSearchText(key: string, input: unknown) {
  const names =
    key in presetNames
      ? [locales.en[presetNames[key]], locales.zh[presetNames[key]]]
      : [taskId(input)];
  return [
    ...names,
    taskId(input),
    key,
    goalText(words, input, true),
    goalText(words, input, false),
  ]
    .join(' ')
    .toLowerCase();
}
function pickerOpen() {
  return !el('task-picker').hidden;
}
function closeTaskPicker(restoreFocus = false) {
  if (!pickerOpen()) return;
  el('task-picker').hidden = true;
  el('task-picker-backdrop').hidden = true;
  el('task-card').setAttribute('aria-expanded', 'false');
  el('task-browse').setAttribute('aria-expanded', 'false');
  if (restoreFocus) {
    const target = el('task-card').hidden ? el('task-browse') : el('task-card');
    target.focus();
  }
}
function renderTaskPicker(scrollCurrent = false) {
  const all = allTasks();
  const byKey = new Map(all.map((r) => [r.key, r]));
  const recentRows = recentTasks.map((k) => byKey.get(k)).filter((r): r is { key: string; input: unknown } => !!r);
  const importedRows = all.filter((r) => r.key.startsWith('file:'));
  // The tasks a teacher performs, where the workbench offers teachers.
  const teacherRows = workbenchFeatures().teacher ? all.filter((r) => teachable(r.input)) : [];
  const filters: { id: TaskFilter; label: string; count: number }[] = [
    { id: 'all', label: t('filterAll'), count: all.length },
    ...(recentRows.length ? [{ id: 'recent' as const, label: t('filterRecent'), count: recentRows.length }] : []),
    ...(importedRows.length ? [{ id: 'imported' as const, label: t('filterImported'), count: importedRows.length }] : []),
    ...(teacherRows.length ? [{ id: 'teacher' as const, label: t('filterTeacher'), count: teacherRows.length }] : []),
  ];
  if (!filters.some((f) => f.id === pickerFilter)) pickerFilter = 'all';
  el('task-filters').replaceChildren(
    ...filters.map(({ id, label, count }) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'tpk-filter';
      btn.dataset.filter = id;
      btn.setAttribute('aria-pressed', String(id === pickerFilter));
      btn.textContent = `${label} (${count})`;
      return btn;
    }),
  );
  const base =
    pickerFilter === 'recent'
      ? recentRows
      : pickerFilter === 'imported'
        ? importedRows
        : pickerFilter === 'teacher'
          ? teacherRows
          : all;
  const tokens = pickerQuery.trim().toLowerCase().split(/\s+/).filter(Boolean);
  pickerRows = tokens.length
    ? base.filter(({ key, input }) => {
        const hay = taskSearchText(key, input);
        return tokens.every((tok) => hay.includes(tok));
      })
    : base;
  if (!pickerRows.some((r) => r.key === pickerActiveKey)) {
    pickerActiveKey = pickerRows.some((r) => r.key === presetId) ? presetId : (pickerRows[0]?.key ?? '');
  }
  const list = el('task-picker-list');
  const locked = setupLocked();
  list.replaceChildren(
    ...pickerRows.map(({ key, input }) => {
      const item = document.createElement('li');
      item.className = 'tpk-item';
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'tpk-row';
      btn.role = 'option';
      btn.dataset.task = key;
      btn.disabled = locked;
      btn.setAttribute('aria-selected', String(key === presetId));
      btn.dataset.active = String(key === pickerActiveKey);
      const main = document.createElement('span');
      main.className = 'tpk-main';
      const titleLine = document.createElement('span');
      titleLine.className = 'tpk-title-line';
      const title = document.createElement('span');
      title.className = 'tpk-title';
      const label = taskTitle(key, input);
      title.textContent = label;
      titleLine.append(title);
      const idText = taskId(input);
      if (idText && idText !== label) {
        const idEl = document.createElement('span');
        idEl.className = 'tpk-id';
        idEl.textContent = idText;
        titleLine.append(idEl);
      }
      main.append(titleLine);
      const goal = goalText(words, input, false);
      if (goal) {
        const goalEl = document.createElement('span');
        goalEl.className = 'tpk-goal';
        goalEl.textContent = goal;
        main.append(goalEl);
      }
      const badges = document.createElement('span');
      badges.className = 'tpk-badges';
      if (key.startsWith('file:')) {
        const b = document.createElement('span');
        b.className = 'tpk-badge imported';
        b.textContent = t('importedBadge');
        badges.append(b);
      }
      if (teacherRows.some((r) => r.key === key)) {
        const b = document.createElement('span');
        b.className = 'tpk-badge teacher';
        b.textContent = t('teacherBadge');
        badges.append(b);
      }
      if (key === presetId) {
        badges.insertAdjacentHTML('beforeend', '<svg class="tpk-check" aria-hidden="true"><use href="#i-check" /></svg>');
      }
      btn.append(main, badges);
      item.append(btn);
      if (key.startsWith('file:')) {
        const remove = document.createElement('button');
        remove.type = 'button';
        remove.className = 'tpk-remove';
        remove.dataset.remove = key;
        remove.disabled = locked;
        remove.title = t('removeTask').replace('{task}', label);
        remove.setAttribute('aria-label', remove.title);
        remove.innerHTML = '<svg aria-hidden="true"><use href="#i-close" /></svg>';
        item.append(remove);
      }
      return item;
    }),
  );
  el('task-picker-empty').hidden = pickerRows.length > 0;
  list.hidden = pickerRows.length === 0;
  el<HTMLButtonElement>('picker-open-task').disabled = locked;
  el('task-picker-meta').textContent =
    pickerRows.length === all.length
      ? t('taskTotal').replace('{total}', String(all.length))
      : t('taskMatches').replace('{shown}', String(pickerRows.length)).replace('{total}', String(all.length));
  if (scrollCurrent) {
    const active = list.querySelector<HTMLElement>('[data-active="true"]');
    active?.scrollIntoView({ block: 'nearest' });
  }
}
function openTaskPicker() {
  if (workspace === 'replay' || evaluationLocked()) return;
  pickerQuery = '';
  pickerFilter = 'all';
  pickerActiveKey = presetId;
  const input = el<HTMLInputElement>('task-search');
  input.value = '';
  el('task-picker-backdrop').hidden = false;
  el('task-picker').hidden = false;
  el('task-card').setAttribute('aria-expanded', 'true');
  el('task-browse').setAttribute('aria-expanded', 'true');
  renderTaskPicker(true);
  input.focus();
}
function stepTask(delta: -1 | 1) {
  if (workspace === 'replay' || evaluationLocked()) return;
  const rows = allTasks();
  if (rows.length <= 1) return;
  const idx = rows.findIndex((r) => r.key === presetId);
  const next = rows[(idx < 0 ? 0 : idx + delta + rows.length) % rows.length];
  if (next) void chooseTask(next.key)?.catch(report);
}
function revealSelectedTask() {
  const list = el('tasks'),
    row = list.querySelector('[aria-current="true"]')?.parentElement;
  if (!row || !list.clientHeight) return;
  const bottom = row.offsetTop + row.offsetHeight;
  if (row.offsetTop < list.scrollTop) list.scrollTop = row.offsetTop;
  else if (bottom > list.scrollTop + list.clientHeight) list.scrollTop = bottom - list.clientHeight;
}
function renderTasks() {
  const rows = allTasks();
  const compact = rows.length > compactTaskThreshold;
  const locked = setupLocked(),
    list = el('tasks'),
    previous = list.querySelector<HTMLButtonElement>('[aria-current="true"]')?.dataset.task,
    scroll = list.scrollTop,
    hadFocus = list.contains(document.activeElement);
  const activeIdx = rows.findIndex((r) => r.key === presetId);
  const currentRow = activeIdx >= 0 ? rows[activeIdx] : rows[0];
  el('task-count').textContent = rows.length ? `${activeIdx >= 0 ? activeIdx + 1 : 1} / ${rows.length}` : '';
  const card = el<HTMLButtonElement>('task-card');
  card.hidden = !compact;
  card.disabled = locked;
  if (currentRow) {
    const title = taskTitle(currentRow.key, currentRow.input);
    const goal = goalText(words, currentRow.input, true) || goalText(words, currentRow.input, false);
    el('task-card-title').textContent = title;
    el('task-card-goal').textContent = goal;
    el('task-card-goal').hidden = !goal;
    card.title = title + (goal ? '\n' + goalText(words, currentRow.input, false) : '');
  }
  el<HTMLButtonElement>('task-prev').disabled = locked || rows.length <= 1;
  el<HTMLButtonElement>('task-next').disabled = locked || rows.length <= 1;
  el<HTMLButtonElement>('task-browse').disabled = locked;
  el<HTMLButtonElement>('scene-builder-open').disabled = locked;
  promptRewriter?.setDisabled(locked);
  list.hidden = compact;
  el('open-task').hidden = compact;
  list.replaceChildren(
    ...rows.map(({ key, input }) => {
      const item = document.createElement('li'),
        choose = document.createElement('button'),
        name = document.createElement('span'),
        goal = document.createElement('span'),
        title = taskTitle(key, input);
      item.className = 'task-item';
      choose.type = 'button';
      choose.className = 'task';
      choose.dataset.task = key;
      choose.disabled = locked;
      choose.title = title + '\n' + goalText(words, input, false);
      choose.setAttribute('aria-current', String(key === presetId));
      name.className = 'task-title';
      name.textContent = title;
      if (key === 'custom') {
        const note = document.createElement('span');
        note.className = 'task-note';
        note.textContent = t('unsaved');
        name.append(note);
      }
      goal.className = 'task-goal';
      goal.textContent = goalText(words, input, true);
      choose.append(name, goal);
      item.append(choose);
      if (key.startsWith('file:')) {
        const remove = document.createElement('button');
        remove.type = 'button';
        remove.className = 'task-remove';
        remove.dataset.remove = key;
        remove.disabled = locked;
        remove.title = t('removeTask').replace('{task}', title);
        remove.setAttribute('aria-label', remove.title);
        remove.innerHTML = '<svg aria-hidden="true"><use href="#i-close" /></svg>';
        item.append(remove);
      }
      return item;
    })
  );
  if (!compact) {
    list.scrollTop = scroll;
    if (previous !== presetId) revealSelectedTask();
    if (hadFocus)
      list.querySelector<HTMLButtonElement>('[aria-current="true"]')?.focus({ preventScroll: true });
  }
  if (pickerOpen()) renderTaskPicker();
}
function setSidebar(open: boolean, store = true) {
  el('sidebar').hidden = !open;
  el('sidebar-open').hidden = open;
  if (open) {
    revealSelectedTask();
    fitPrompt();
  }
  view?.setHeadInset(viewportInsets());
  if (workspace === 'teleop' && teleopCamera === 'iso') view.fit('tabletop', viewportInsets());
  if (store) localStorage.setItem('ymir-sidebar', open ? 'open' : 'closed');
}
function emptyReplay() {
  return workspace === 'replay' && !hasRecording;
}
function activeFrame() {
  if (emptyReplay()) throw new Error(t('emptyReplay'));
  return current;
}
function evaluationLocked() {
  const finished = Boolean(current?.done || (liveRemotePolicy() && policyOrchestrator?.isCompleted));
  return (
    workspace === 'evaluation' &&
    current &&
    (current.playing ||
      playing ||
      Boolean(operating) ||
      (!finished && (current.sample.tick > 0 || !!remote)))
  );
}
// The operator cannot change the setup: an evaluation is under way, or an agent holds control.
function setupLocked() {
  return Boolean(evaluationLocked()) || operatorBlocked();
}
function setupProblem(): Key | undefined {
  if (workspace !== 'evaluation') return;
  if (!limitField().validity.valid) return 'invalidLimit';
  const remotePolicy = liveRemotePolicy();
  if (remotePolicy || promptDrafts.has(presetId)) {
    try {
      if (!readTaskPrompt(selectedPrompt()) && remotePolicy) return 'needPrompt';
    } catch {
      return 'promptTooLong';
    }
  }
  if (!remotePolicy) return;
  if (!trustedOrigin) return 'relayNeeded';
  if (modelProblem) return modelProblem;
  if (!modelField().value) return 'needModel';
}
async function refreshModels() {
  const ticket = ++listing;
  const reply = await fetch(workbenchFeatures().routePrefix + '/models', { cache: 'no-store' })
    .then(async (r) => ({ ok: r.ok, body: await r.json() }))
    .catch(() => ({ ok: false, body: { error: 'gatewayUnreachable' } }));
  if (ticket !== listing) return;
  const listed = reply.ok && isObject(reply.body) && Array.isArray(reply.body.models) ? reply.body.models : undefined;
  const error = isObject(reply.body) ? reply.body.error : undefined;
  models = listed ?? [];
  modelProblem = listed
    ? listed.length
      ? undefined
      : 'noModels'
    : (gatewayProblems.find((p) => p === error) ?? 'gatewayReply');
  const choice = modelField().value || localStorage.getItem('ymir-model');
  modelField().replaceChildren(...models.map(({ id }) => option(id, id)));
  modelField().value = models.some((m) => m.id === choice) ? choice! : (models[0]?.id ?? '');
  // The list can arrive before the first episode loads.
  if (current) showFrame(current);
}
// The relay closes with 4000 + the gateway's handshake status.
const closeProblems: Record<string, Key> = {
  4401: 'invalidKey',
  4403: 'modelRevoked',
  4404: 'modelRevoked',
  4429: 'gatewayBusy',
  4503: 'modelTimeout',
};
function explain(error: unknown) {
  // The transport reports the relay's close code after the brand's name.
  const closed = `${brandLabel()} disconnected (`;
  const at = error instanceof Error ? error.message.indexOf(closed) : -1;
  const code = at < 0 ? undefined : /^4\d{3}(?=\))/.exec((error as Error).message.slice(at + closed.length))?.[0];
  return code && closeProblems[code] ? new Error(t(closeProblems[code])) : error;
}
function setControlDock(open: boolean, store = true) {
  controlDockOpen = open;
  el('control-dock').hidden = !open;
  el('control-open').hidden = open;
  if (store) localStorage.setItem('ymir-control-dock', open ? 'open' : 'closed');
  view?.setHeadInset(viewportInsets());
  if (open && workspace === 'agent') {
    if (agentTab === 'terminal') {
      agentPanel?.fitTerminal();
      agentPanel?.focusTerminal();
    } else {
      refreshAgentContext();
    }
  }
  if (workspace === 'teleop' && teleopCamera === 'iso') view?.fit('tabletop', viewportInsets());
}
function syncControlOpenChip() {
  const labelKey: Record<WorkspaceMode, Key> = {
    evaluation: 'evaluation',
    teleop: 'teleopMode',
    agent: 'agentMode',
    replay: 'replayMode',
  };
  el('control-open-label').textContent = t(labelKey[workspace]);
  el('control-open-dot').hidden = workspace !== 'agent';
}
function populate() {
  if (!session) return;
  const installation = ` · ${spec.station.id} / ${Math.round(spec.station.mountHeightM * 1000)} mm`;
  el('engine').textContent = `MuJoCo ${spec.engine} / ${spec.physicsHz} Hz${installation}`;
  const replay = workspace === 'replay',
    teleop = workspace === 'teleop',
    agent = workspace === 'agent',
    empty = emptyReplay();
  el('control-dock').dataset.mode = workspace;
  view?.setHeadInset(viewportInsets());
  syncControlOpenChip();
  el('eval-mode').setAttribute('aria-pressed', String(workspace === 'evaluation'));
  el('teleop-mode').setAttribute('aria-pressed', String(teleop));
  el('agent-mode').setAttribute('aria-pressed', String(agent));
  el('replay-mode').setAttribute('aria-pressed', String(replay));
  el('task-pane').classList.toggle('replay-dim', replay);
  el('task-pane').inert = replay;
  if (replay && sceneBuilder?.active) sceneBuilder.close(false);
  if (replay) promptRewriter?.reset();
  el('eval-tools').hidden = workspace !== 'evaluation';
  el('replay-tools').hidden = !replay || empty;
  el('policy-row').hidden = teleop || agent;
  el('limit-row').hidden = teleop || agent;
  el('teleop-settings').hidden = !teleop;
  el('agent-settings').hidden = !agent;
  el('teleop-panel').hidden = el('teleop-camera-bar').hidden = !teleop || empty;
  el('agent-panel').hidden = !agent || empty;
  el('stage').classList.toggle('teleop-active', teleop && !empty);
  el('transport-bar').hidden = el('transport').hidden = el('stage').hidden = el('view-tools').hidden = empty;
  el('replay-empty').hidden = !empty;
  if (replay) closeTaskPicker();
  else renderTasks();
  if (empty) {
    el<HTMLButtonElement>('replay-mode').disabled = false;
    el('replay-mode').title = '';
    el('inspector').hidden = el('setup-hint').hidden = el('result').hidden = true;
    el('inspect').setAttribute('aria-expanded', 'false');
    el('summary').textContent = t('replayMode');
    return;
  }
  const { task, policy } = session;
  el('summary').textContent = replay
    ? replayName || task.id
    : taskTitle(presetId, taskInput(presetId) ?? task);
  const seeds = seedsOf(task);
  el('seed').classList.toggle('single', seeds.length === 1);
  el('seed').replaceChildren(
    ...seeds.map((seed) => {
      const choice = document.createElement('button');
      choice.type = 'button';
      choice.dataset.seed = choice.textContent = String(seed);
      choice.setAttribute('aria-pressed', String(seed === session.seed));
      choice.disabled = setupLocked();
      return choice;
    })
  );
  const debug = !replay && !teleop && !agent && modeOf(session) === 'actions';
  el('policy-label').textContent = t(debug ? 'scriptDebug' : 'policy');
  // The policy row names the policy that runs the evaluation: the model policy, beside the task's teacher where the
  // workbench offers teachers. Script debug puts its exit there instead.
  // A teacher's run that automation hands a workbench without teachers shows no policy to choose.
  const { teacher: teachers, policyLabel } = workbenchFeatures(),
    chosen = isRemotePolicy(policy) ? 'remote-policy' : teachers && policy.id === 'teacher' ? 'teacher' : undefined;
  el('policy').hidden = chosen === undefined;
  el('policy').classList.toggle('single', !teachers);
  el('model-policy').textContent = policyLabel;
  for (const button of el('policy').querySelectorAll<HTMLButtonElement>('button'))
    button.setAttribute('aria-pressed', String(choiceOf(button) === chosen));
  // The teacher's style, while the task's teacher runs the evaluation.
  const styles = document.getElementById('teacher-style-row');
  if (styles) styles.hidden = replay || teleop || agent || chosen !== 'teacher';
  for (const button of styles?.querySelectorAll<HTMLButtonElement>('button') ?? [])
    button.setAttribute('aria-pressed', String(button.dataset.style === ('style' in policy ? 'human' : 'baseline')));
  el('script-mode').hidden = el('script-editor').hidden = !debug;
  el<HTMLInputElement>('script-debug').checked = debug;
  el('debug-row').hidden = replay || teleop || agent;
  el('remote-policy-settings').hidden = !liveRemotePolicy();
  el('record-model-row').hidden = !replay || !session.model;
  if (replay) {
    el('record-name').textContent = replayName || task.id;
    el('record-task').textContent = task.id;
    el('record-model').textContent = session.model ?? '';
    el('replay-meta').textContent = [
      policyName(policy),
      t('seed') + ' ' + session.seed,
      seconds(session.horizonTicks) + ' s',
    ].join(' · ');
  } else {
    const editor = promptField(),
      prompt = selectedPrompt();
    if (editor.value !== prompt) {
      editor.value = prompt;
      fitPrompt();
    }
    stopField().checked = session.goal ? !!session.endAfterSuccess : stopPreference();
    const field = limitField();
    field.min = String(horizonRange.minimum / spec.physicsHz);
    field.max = String(horizonRange.maximum / spec.physicsHz);
    field.value = seconds(session.horizonTicks);
  }
}
function updateJoint(setInput = false) {
  if (!spec || !current) return;
  const index = select('joint').selectedIndex;
  if (index < 0) return;
  const joint = spec.joints[index],
    target = el<HTMLInputElement>('target');
  el('joint-value').textContent = `${current.sample.joints[index].toFixed(4)} rad`;
  el('issued-value').textContent = `${current.sample.targets[index].toFixed(4)} rad`;
  el('command-value').textContent = `${current.command[index].toFixed(4)} rad`;
  if (setInput) {
    target.min = String(joint.lower);
    target.max = String(joint.upper);
    target.value = String(Number(current.sample.targets[index].toFixed(5)));
  }
}
// Full-scale gap of an arm and of a hand lane, in radians. The square root keeps small gaps visible.
const laneScale = [0.15, 0.5, 0.15, 0.5];
const activityRows = document.createElement('canvas');
function drawActivity(frame: Frame) {
  const canvas = el<HTMLCanvasElement>('activity-canvas');
  if (!canvas.clientWidth) return;
  const rows = frame.activity.length / lanes,
    ratio = Math.min(devicePixelRatio, 2),
    width = Math.round(canvas.clientWidth * ratio),
    height = Math.round(canvas.clientHeight * ratio);
  if (canvas.width !== width || canvas.height !== height) Object.assign(canvas, { width, height });
  activityRows.width = rows;
  activityRows.height = lanes;
  const source = activityRows.getContext('2d')!,
    image = source.createImageData(rows, lanes);
  for (let row = 0; row < rows; row++)
    for (let lane = 0; lane < lanes; lane++) {
      const gap = frame.activity[row * lanes + lane],
        at = (lane * rows + row) * 4;
      image.data.set([224, 86, 47, 255 * Math.sqrt(Math.min(1, gap / laneScale[lane])) || 0], at);
    }
  source.putImageData(image, 0, 0);
  const ctx = canvas.getContext('2d')!,
    pitch = height / lanes,
    band = pitch - 2 * ratio,
    spanTicks = session.unlimited ? 18000 : session.horizonTicks,
    x = (tick: number) => (Math.min(tick, spanTicks) / spanTicks) * width;
  ctx.clearRect(0, 0, width, height);
  ctx.imageSmoothingEnabled = false;
  for (let lane = 0; lane < lanes; lane++) {
    ctx.fillStyle = '#ededed';
    ctx.fillRect(0, lane * pitch, width, band);
    ctx.drawImage(activityRows, 0, lane, rows, 1, 0, lane * pitch, width, band);
  }
  // Entry and action block starts of a model policy run cut the lanes.
  const trace = session.replay ? undefined : remote?.trace;
  const marks =
    session.marks ??
    (trace && [...(trace.entry ? [trace.entry.startTick] : []), ...trace.blocks.map((b) => b.startTick)]);
  ctx.fillStyle = '#fff';
  for (const tick of marks ?? [])
    if (tick > 0 && tick < session.horizonTicks) ctx.fillRect(Math.round(x(tick)), 0, ratio, height);
  ctx.fillStyle = '#171717';
  ctx.fillRect(Math.min(width - ratio, Math.round(x(frame.sample.tick))), 0, ratio, height);
}
function placeTeleopTags() {
  const teleop = workspace === 'teleop' && !emptyReplay() ? current?.teleop : undefined;
  const canvas = el('canvas');
  const hud = el('head-hud');
  const showHud = Boolean(teleop && mode === 'head' && teleopHudGrid);
  hud.toggleAttribute('hidden', !showHud);
  if (showHud) {
    hud.style.left = canvas.offsetLeft + 'px';
    hud.style.top = canvas.offsetTop + 'px';
    hud.style.width = canvas.clientWidth + 'px';
    hud.style.height = canvas.clientHeight + 'px';
  }
  for (const side of ['left', 'right'] as const) {
    const tag = el(`teleop-tag-${side}`);
    const hand = teleop?.[side];
    const at = hand && teleopGizmoDensity !== 'off' ? view.projectPoint(hand.target) : undefined;
    tag.hidden = !at;
    if (!at || !hand) continue;
    tag.style.left = canvas.offsetLeft + at.x + 'px';
    tag.style.top = canvas.offsetTop + at.y + 'px';
    tag.dataset.reachable = String(hand.reachable);
    tag.dataset.contact = String(hand.contact);
    tag.dataset.held = String(hand.held);
  }
}
function placeChip() {
  placeTeleopTags();
  const chip = el('joint-chip'),
    at = pinned === undefined || emptyReplay() ? undefined : view.project(pinned);
  chip.hidden = !at;
  if (!at || pinned === undefined) return;
  const canvas = el('canvas'),
    joint = spec.joints[pinned],
    share = (value: number) =>
      Math.min(100, Math.max(0, ((value - joint.lower) / (joint.upper - joint.lower)) * 100)),
    measured = current.sample.joints[pinned],
    command = current.command[pinned];
  chip.style.left = canvas.offsetLeft + at.x + 'px';
  chip.style.top = canvas.offsetTop + at.y + 'px';
  chip.classList.toggle('flip', at.x > canvas.clientWidth - 260);
  chip.classList.toggle('below', at.y < 110);
  el('chip-name').textContent = joint.name;
  el('chip-measured').style.left = share(measured) + '%';
  el('chip-command').style.left = share(command) + '%';
  el('chip-gap').style.left = Math.min(share(measured), share(command)) + '%';
  el('chip-gap').style.width = Math.abs(share(measured) - share(command)) + '%';
  el('chip-measured-value').textContent = measured.toFixed(3);
  el('chip-command-value').textContent = command.toFixed(3);
}
function setSound(on: boolean) {
  localStorage.setItem('ymir-sound', on ? 'on' : 'off');
  el('sound').setAttribute('aria-pressed', String(on));
  sounds.mute(!on);
}
// The control that shows or hides the decorative housing, which exists only where the workbench lets the operator
// choose: beside the command ghost's, among the view tools.
function mountHousingToggle() {
  if (workbenchFeatures().housingMode !== 'toggle' || document.getElementById('housing')) return;
  const toggle = document.createElement('button');
  toggle.id = 'housing';
  toggle.className = 'icon';
  toggle.dataset.tip = 'housing';
  toggle.title = t('housing');
  toggle.setAttribute('aria-label', toggle.title);
  toggle.innerHTML = '<svg><use href="#i-housing" /></svg>';
  toggle.addEventListener('click', () => setHousing(!housingShown));
  el('ghost').after(toggle);
}
// Shows or hides the decorative housing of the Orbit view. Where the workbench always shows it, it stays shown.
function setHousing(on: boolean, store = true) {
  const { housingMode } = workbenchFeatures();
  housingShown = on;
  if (store) localStorage.setItem('ymir-housing', on ? 'on' : 'off');
  const toggle = document.getElementById('housing');
  if (toggle) {
    toggle.hidden = !view?.hasHousing;
    toggle.setAttribute('aria-pressed', String(on));
  }
  view?.setHousing(housingMode !== 'toggle' || on);
}
function setGhost(on: boolean) {
  ghost = on;
  localStorage.setItem('ymir-ghost', on ? 'on' : 'off');
  el('ghost').setAttribute('aria-pressed', String(on));
  view.setGhost(on);
}
// The widths the floating left task panel and right control dock cover. A fit keeps the scene centered between them.
function viewportInsets() {
  const sidebar = el('sidebar');
  const dock = el('control-dock');
  const narrow = matchMedia('(max-width: 820px)').matches;
  return {
    left: sidebar.hidden ? 0 : sidebar.offsetWidth + 20,
    right: dock.hidden || narrow ? 0 : dock.offsetWidth + 20,
  };
}
let compileVersion = 0;
async function compileTeleopIR(program?: ManipulationIR, camera?: number[]): Promise<CompiledPreviewReply | undefined> {
  const version = ++compileVersion;
  const label = el('remote-preview');
  if (!program) {
    label.hidden = true;
    view?.previewHand();
    return undefined;
  }
  const reply = await request({ type: 'compileIR', program, camera });
  if (version !== compileVersion || workspace !== 'teleop' || reply.type !== 'compiled') return undefined;
  const side: TeleopSide = teleopSide === 'right' ? 'right' : 'left';
  const hand = reply.result.previewHands[side] ?? Object.values(reply.result.previewHands)[0];
  if (hand) {
    view.previewHand({ ...hand, poses: reply.result.poses });
    label.hidden = false;
    label.dataset.side = hand.side;
    el('remote-clipped').hidden = !hand.limited.length && reply.result.ok;
  } else {
    label.hidden = true;
    view.previewHand();
  }
  return reply.result;
}

async function execTeleopIR(
  program: ManipulationIR,
  camera?: number[],
  autoPlay = true,
  admit?: () => void
): Promise<Frame> {
  if (autoPlay && !playing && !teleopUserPaused) await request({ type: 'play' });
  admit?.();
  const reply = await request({ type: 'execIR', program, camera });
  if (reply.type !== 'frame') throw new Error('Unexpected worker reply');
  showFrame(reply.frame);
  return reply.frame;
}

function streamTeleopLive(command: LiveStreamCommand) {
  if (!playing && !teleopUserPaused) void request({ type: 'play' });
  void request({ type: 'streamLive', command })
    .then((reply) => {
      if (reply.type === 'frame') showFrame(reply.frame);
    })
    .catch(report);
}

function previewDraft() {
  void compileTeleopIR(undefined);
}

function updateTeleopUI(frame: Frame) {
  const teleop = workspace === 'teleop' ? frame.teleop : undefined;
  view.setTeleop(teleop, teleopSide);
  if (!teleop) return;
  const tableTop = tableOf(session.task.scene).tableTopM;
  for (const btn of el('teleop-active-side').querySelectorAll<HTMLButtonElement>('button'))
    btn.setAttribute('aria-pressed', String(btn.dataset.select === teleopSide));
  for (const btn of el('teleop-camera-bar').querySelectorAll<HTMLButtonElement>('button'))
    btn.setAttribute('aria-pressed', String(btn.dataset.cam === teleopCamera));
  const ref = teleop[teleopSide === 'right' ? 'right' : 'left'];
  for (const btn of el('teleop-approach-bar').querySelectorAll<HTMLButtonElement>('button'))
    btn.setAttribute('aria-pressed', String(btn.dataset.approach === ref.approach));
  handRemote.update(frame, teleopSide, tableTop);
  const hasGoal = !!session.goal;
  el('teleop-goal-row').hidden = !hasGoal;
  if (hasGoal) {
    const met = frame.result.success === true;
    const badge = el('teleop-goal-status');
    badge.dataset.met = String(met);
    badge.textContent = t(met ? 'teleopGoalMet' : 'teleopGoalPending');
  }
  el<HTMLButtonElement>('teleop-export').disabled = frame.sample.tick < 1;
}
function showFrame(frame: Frame) {
  current = frame;
  if (emptyReplay()) return;
  view.apply(frame);
  updateTeleopUI(frame);
  if (workspace === 'agent') {
    agentPanel?.onFrame(frame);
    el<HTMLButtonElement>('agent-export').disabled = frame.sample.tick < 1;
  }
  sounds.frame(frame.sample.tick, frame.sample.objectJoints);
  drawActivity(frame);
  placeChip();
  const { sample, result } = frame;
  const running = frame.playing || playing;
  const live = isRemotePolicy(session.policy) && !session.replay;
  // A model that is not ready starts when the run connects; listing it leaves it as it is.
  const state = models.find((m) => m.id === modelField().value)?.state;
  el('remote-policy-status').textContent = t(
    connection === 'connecting' && state !== 'ready'
      ? 'starting'
      : connection === 'idle' && state === 'unloaded'
        ? 'modelUnloaded'
        : connection
  );
  const locked = setupLocked(),
    evaluating = !!evaluationLocked(),
    blocked = operatorBlocked();
  const reset = el<HTMLButtonElement>('reset');
  reset.disabled = blocked;
  reset.classList.toggle('icon', !evaluating);
  el('end-label').hidden = !evaluating;
  reset.title = t(evaluating ? 'endAndReset' : session.replay ? 'rewind' : 'reset');
  reset.setAttribute('aria-label', reset.title);
  const problem = setupProblem();
  el('setup-hint').hidden = !problem;
  if (problem) el('setup-hint').textContent = t(problem).replace('{max}', seconds(horizonRange.maximum));
  limitField().setAttribute('aria-invalid', String(problem === 'invalidLimit'));
  promptField().setAttribute('aria-invalid', String(problem === 'needPrompt' || problem === 'promptTooLong'));
  promptField().readOnly = locked;
  modelField().disabled = locked;
  el<HTMLButtonElement>('model-refresh').disabled = locked;
  policyOrchestrator?.render(locked);
  const orchDone = live && Boolean(policyOrchestrator?.isCompleted);
  const finished = frame.done || orchDone;
  const status =
    frame.comparison?.matches === false
      ? 'diverged'
      : finished
        ? result.success === undefined
          ? 'finished'
          : result.success
            ? 'passed'
            : 'failed'
        : running
          ? 'running'
          : sample.tick
            ? 'paused'
            : 'ready';
  el('status').textContent = t(status);
  el('status').dataset.state = status;
  el('seconds').textContent = (sample.tick / spec.physicsHz).toFixed(2);
  el('limit').textContent = session.unlimited ? '∞' : `${seconds(session.horizonTicks)} s`;
  el('tick').textContent = session.unlimited
    ? `${sample.tick} ${t('tick')}`
    : `${sample.tick} / ${session.horizonTicks} ${t('tick')}`;
  el('play-label').textContent = t(
    running
      ? 'pause'
      : finished
        ? session.replay
          ? 'playAgain'
          : 'again'
        : sample.tick
          ? 'resume'
          : session.replay
            ? 'playback'
            : 'run'
  );
  el('play-icon').setAttribute('href', running ? '#i-pause' : '#i-play');
  el<HTMLButtonElement>('play').disabled =
    blocked || !!problem || (live && (failed || (Boolean(operating) && !playing)));
  const progress = el<HTMLProgressElement>('progress');
  progress.hidden = !!session.unlimited;
  progress.max = session.horizonTicks;
  progress.value = sample.tick;
  // The Inspector follows the object the success rule names first.
  const names = session.task.scene.objects.map((o) => o.name),
    primary = primaryObject(session.goal, names);
  // A scene the Scene Builder has cleared holds no object to follow.
  el('object-label').textContent = t('objectPosition').replace('{object}', names.length ? objectName(names[primary]) : '—');
  el('object-position').textContent =
    sample.objectPoses[primary]
      ?.slice(0, 3)
      .map((n) => n.toFixed(3))
      .join(' / ') ?? '—';
  el('travel').textContent =
    typeof result.travelM === 'number' ? `${(result.travelM * 1000).toFixed(1)} mm` : '—';
  el('contact').textContent =
    [...(frame.table ? [t('table')] : []), ...(frame.robot.length ? [t('robot')] : [])].join(' + ') ||
    t('air');
  el('result').hidden = !finished;
  if (finished) {
    el('result').dataset.state = status;
    el('result-icon').setAttribute('href', status === 'failed' || status === 'diverged' ? '#i-close' : '#i-check');
    el('result-title').textContent = t(status);
    const stoppedEarly = frame.done && sample.tick < session.horizonTicks && result.success === true;
    const verdictTick = stoppedEarly ? sample.tick : result.successTick;
    el('verdict').textContent =
      t((result.reason ?? 'noGoal') as Key) +
      (typeof verdictTick === 'number'
        ? ' ' + t(stoppedEarly ? 'stoppedAt' : 'decidedAt').replace('{s}', (verdictTick / spec.physicsHz).toFixed(2))
        : '') +
      (frame.comparison ? ' ' + t(frame.comparison.matches ? 'verified' : 'mismatch') : '') +
      (session.physics ? ' ' + playedBack(session.physics) : '');
    el('result-metric').textContent = session.goal ? resultMetric(words, session.goal, result) : '';
  }
  el<HTMLButtonElement>('step').disabled =
    blocked || !!problem || finished || running || (live && (failed || Boolean(operating)));
  el<HTMLButtonElement>('export').disabled =
    !finished ||
    frame.comparison?.matches === false ||
    (live && !policyOrchestrator?.hasTimeline && !remote?.trace?.sessionEnded);
  limitField().disabled = locked;
  stopField().disabled = locked || !session.goal;
  for (const id of ['tasks', 'policy', 'teacher-style', 'seed'])
    for (const button of document.getElementById(id)?.querySelectorAll('button') ?? []) button.disabled = locked;
  // A task without a teacher offers none.
  const teacherChoice = el('policy').querySelector<HTMLButtonElement>('[data-value="teacher"]');
  if (teacherChoice) {
    const offered = teachable(session.task);
    teacherChoice.disabled = locked || !offered;
    teacherChoice.title = offered ? '' : t('noTeacher');
  }
  el<HTMLInputElement>('script-debug').disabled = el<HTMLButtonElement>('script-mode').disabled = locked;
  el<HTMLButtonElement>('open-task').disabled = locked;
  el<HTMLButtonElement>('task-card').disabled = locked;
  el<HTMLButtonElement>('task-browse').disabled = locked;
  el<HTMLButtonElement>('scene-builder-open').disabled = locked;
  promptRewriter?.setDisabled(locked);
  el<HTMLButtonElement>('task-prev').disabled = locked || allTasks().length <= 1;
  el<HTMLButtonElement>('task-next').disabled = locked || allTasks().length <= 1;
  if (locked) closeTaskPicker();
  const why = blocked ? controlLine() : locked ? t('resetToChange') : '';
  el<HTMLButtonElement>('eval-mode').disabled = blocked;
  el('eval-mode').title = blocked ? why : '';
  el<HTMLButtonElement>('teleop-mode').disabled = locked;
  el('teleop-mode').title = why;
  el<HTMLButtonElement>('agent-mode').disabled = locked;
  el('agent-mode').title = why;
  el<HTMLButtonElement>('replay-mode').disabled = locked;
  el('replay-mode').title = why;
  el('phase-row').hidden = !frame.phase || workspace === 'teleop' || workspace === 'agent';
  if (frame.phase) el('phase').textContent = t(`phase_${frame.phase}`);
  el<HTMLInputElement>('target').disabled = el<HTMLButtonElement>('apply').disabled =
    blocked || running || frame.done || session.replay || modeOf(session) !== 'actions';
  updateJoint();
}
// A recording from another engine plays back its samples rather than replaying here.
function playedBack({ id, engine, version, device }: Backend) {
  return t('playedBack')
    .replace('{id}', id)
    .replace('{engine}', engine)
    .replace('{version}', version)
    .replace('{device}', device);
}
let fps = 0;
let fpsTimer = 0;
const recent: number[] = [];
window.addEventListener('ymir-present', (event) => {
  const f = (event as CustomEvent<import('./viewport').Presentation>).detail;
  while (recent.length && recent[0] < f.time - 1000) recent.shift();
  recent.push(f.time);
  fps = recent.length > 2 ? Math.round(1000 * (recent.length - 1) / (f.time - recent[0])) : 0;
  clearTimeout(fpsTimer);
  fpsTimer = window.setTimeout(() => {
    fps = 0;
    recent.length = 0;
    rendererStatus();
  }, 500);
  rendererStatus();
});
function rendererStatus() {
  if (!view) return;
  const choice = select('viewport-renderer').value;
  el('render-status').textContent = view.status === choice ? '' : t(view.status);
  el('render-fps').textContent = fps ? `${fps} FPS` : '-- FPS';
  el('render-choice').dataset.active = view.status;
  const f = view.lastFrame;
  if (f) el('render-metrics').textContent = [
    f.width + ' × ' + f.height,
    t('prepareTime') + ' ' + f.prepareMs.toFixed(1) + ' ms',
    f.queueMs === undefined ? '' : t('queueTime') + ' ' + f.queueMs.toFixed(1) + ' ms',
  ].filter(Boolean).join(' · ');
}
function configureRenderer() {
  const value = new URL(location.href).searchParams.get('renderer');
  const choice = isViewportRenderer(value) ? value : 'webgpu';
  select('viewport-renderer').value = choice;
  view.onRendererChange = rendererStatus;
  view.setRenderer(choice);
  rendererStatus();
}
function setMode(v: ViewMode) {
  mode = v;
  teleopCamera = v === 'head' ? 'head' : teleopCamera === 'head' ? 'iso' : teleopCamera;
  view?.setMode(v);
  el('orbit').setAttribute('aria-pressed', String(v === 'orbit'));
  el('head').setAttribute('aria-pressed', String(v === 'head'));
  el('fit').hidden = el('render-choice').hidden = v === 'head';
  for (const btn of el('teleop-camera-bar').querySelectorAll<HTMLButtonElement>('button'))
    btn.setAttribute('aria-pressed', String(btn.dataset.cam === teleopCamera));
  rendererStatus();
}
// Covers Pi's terminal, or stands where it would be, while an external agent holds control.
function showExternalAgent() {
  const host = el('ghostty-host');
  let notice = host.querySelector<HTMLElement>('.agent-external');
  if (!externalAgentHolds()) {
    notice?.remove();
    return;
  }
  if (!notice) {
    notice = document.createElement('div');
    notice.className = 'agent-external';
    host.append(notice);
  }
  // The name is the client's own text, so it is no replacement pattern.
  notice.textContent = t('agentExternalInControl').replace('{name}', () => control().holder!.name);
}
// The name is the client's own text, so it goes in last and is no replacement pattern.
function controlLine() {
  const { state, holder, calls } = control();
  if (state === 'operator') return t('agentsHeldOff');
  if (state === 'free') return t('agentsAllowed');
  return t('controlledBy').replace('{n}', String(calls)).replace('{name}', () => holder!.name);
}
// Where the operator's input reaches the simulation or an agent other than through `bind`.
const operatorRegions = [
  '#prompt-field',
  '#scene-builder-pane',
  '#sb-stage-bar',
  // The Teleop remote, less its Export.
  '#teleop-panel .remote-top',
  '#teleop-panel .remote-scroll > section',
  '#teleop-settings > :not(.teleop-sidebar-actions)',
  '#teleop-panel .remote-bottom',
  '#agent-model-picker',
  '#agent-policy',
  '#ctx-block-custom',
  // Settings can be read.
  '#vlm-form',
].join();
const operatorButtons = ['agent-run', 'agent-clear', 'agent-ctx-apply-reset', 'open-record', 'choose-record'];
let shownBlocked = false;
function renderControl() {
  const { state } = control(),
    blocked = operatorBlocked();
  if (blocked && !shownBlocked && agentModelPicker) {
    // Text that was being typed is not a choice.
    agentModelPicker.close();
    agentModelPicker.value = vlmStore.resolve('agent').model;
  }
  const lock = (region: HTMLElement, locked: boolean) => {
    if (locked && !region.inert && region.contains(document.activeElement))
      (document.activeElement as HTMLElement).blur();
    region.inert = locked;
  };
  for (const region of document.querySelectorAll<HTMLElement>(operatorRegions)) lock(region, blocked);
  lock(el('ghostty-host'), externalAgentHolds());
  for (const id of operatorButtons) el<HTMLButtonElement>(id).disabled = blocked;
  // A frame takes time to show, and the state also comes with every call an agent makes.
  if (blocked !== shownBlocked) {
    shownBlocked = blocked;
    if (current) showFrame(current);
  }
  const line = controlLine(),
    held = state === 'operator',
    served = agentPanel?.mcpServed === true;
  el('control-banner').hidden = state === 'free';
  el('control-banner-text').textContent = line;
  el('control-take-over').hidden = !blocked;
  el('control-hand-back').hidden = !held;
  const chip = el('control-chip');
  chip.hidden = blocked || !served || !agentPanel!.online;
  chip.textContent = line;
  chip.setAttribute('aria-pressed', String(held));
  el('agent-external').hidden = !served;
  el('agent-mcp-url').textContent = new URL('/mcp', location.href).href;
  el('agent-skill-url').textContent = new URL('/agent/skill.md', location.origin).href;
  el('agent-external-status').textContent = agentPanel?.online ? line : '';
  showExternalAgent();
}
function localize() {
  document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
  document.title = `Ymir · ${t('workbench')}`;
  document.querySelectorAll<HTMLElement>('[data-i]').forEach((n) => (n.textContent = t(n.dataset.i as Key)));
  document
    .querySelectorAll<HTMLElement>('[data-aria]')
    .forEach((n) => n.setAttribute('aria-label', t(n.dataset.aria as Key)));
  document.querySelectorAll<HTMLElement>('[data-tip]').forEach((n) => {
    const label = t(n.dataset.tip as Key);
    n.title = label;
    n.setAttribute('aria-label', label);
  });
  for (const button of el('remote-mode').querySelectorAll('button'))
    button.title = t(button.dataset.control === 'stage' ? 'remoteStageTip' : 'remoteLiveTip');
  el('viewport-renderer').title = t('renderHint');
  el('language').textContent = t('language');
  promptField().placeholder = t('promptPlaceholder');
  el<HTMLInputElement>('task-search').placeholder = t('searchTasksPlaceholder');
  el<HTMLTextAreaElement>('agent-custom-instructions').placeholder = t('agentCtxCustomPlaceholder');
  el('agent-run').textContent = t(agentRunning ? 'agentStop' : 'agentRun');
  renderControl();
  refreshAgentContext();
  syncAgentVlmSummary();
  settingsModal?.localize();
  sceneBuilder?.localize();
  promptRewriter?.localize();
  policyOrchestrator?.localize();
  const kbd = document.querySelector<HTMLElement>('.task-kbd');
  if (kbd) kbd.textContent = /Mac|iPhone|iPad/i.test(navigator.platform) ? '⌘K' : 'Ctrl K';
  syncControlOpenChip();
  populate();
  setMode(mode);
  if (current && !emptyReplay()) showFrame(current);
}
const isActions = (input: unknown): input is { kind: unknown; commands: unknown } =>
  isObject(input) && input.format === 'ymir-actions@1';
const isRecording = (input: unknown) => isObject(input) && 'format' in input && !isActions(input);
async function load(
  input: unknown,
  seed?: number,
  source?: string,
  policy: Mode = evaluationPolicy,
  horizonTicks?: number,
  fileName?: string,
  // The joint targets a run without a policy plays.
  actions?: Command[],
  targetWorkspace?: WorkspaceMode,
  // The style of a teacher's run. Without one, a run the operator opens takes the style they chose.
  style?: TeacherStyle,
  // Automation supplies its own settings independently of the operator's preference.
  settings: Pick<Session, 'endAfterSuccess'> = { endAfterSuccess: stopPreference() ? { settleTicks: 0 } : undefined },
) {
  const replay = isRecording(input);
  if (replay && evaluationLocked()) throw new Error(t('resetToChange'));
  // A task opens with the model policy where the station has one, with or without a success rule. Without a model
  // policy the robot holds still or plays actions. A teacher drives only the scored tasks it registers for.
  if (isObject(input) && !replay) {
    const modelled = spec.station.controller !== undefined,
      judged = isObject(input.success);
    if (policy === 'remote-policy' && !modelled) policy = 'actions';
    else if (policy === 'teacher' && !(judged && teaches(String(input.id))))
      policy = judged && modelled ? 'remote-policy' : 'actions';
  }
  if (policy === 'teacher' && workbenchFeatures().teacher) style ??= teacherStyle;
  const loadWorkspace: WorkspaceMode | undefined = replay
    ? 'replay'
    : (targetWorkspace ?? (workspace === 'agent' && policy === 'teleop' ? 'agent' : undefined));
  const chosen = {
    policy: policy === 'actions' ? undefined : policy,
    ...(style && { teacherStyle: style }),
    actions: policy === 'actions' ? actions : undefined,
    ...(policy === 'teleop' && { unlimited: true }),
    ...(!replay && policy !== 'teleop' && settings),
    ...(loadWorkspace && { workspace: loadWorkspace }),
  };
  if (!replay && (remote || operating)) {
    await request({ type: 'validateLoad', input, seed, ...chosen, horizonTicks });
    await stopRemote();
  }
  const reply = await request({ type: 'load', input, seed, ...chosen, horizonTicks });
  if (reply.type !== 'session') throw new Error('Missing episode');
  if (reply.session.replay) replayName = fileName || reply.session.task.id;
  else {
    presetId = source ?? 'custom';
    if (loadWorkspace === 'agent') agentPresetId = presetId;
    else if (policy === 'teleop') teleopPresetId = presetId;
    else evalPresetId = presetId;
    if (source !== undefined && source !== 'custom') noteRecentTask(presetId);
    if (source === undefined || fileName !== undefined) promptDrafts.delete(presetId);
    if (policy === 'teleop') teleopUserPaused = false;
  }
  orchestratorUntilTick = 0;
  policyOrchestrator?.reset();
  populate();
  if (!setupChange) showFrame(current);
  updateJoint(true);
  if (workspace === 'agent') {
    agentPanel?.resetTimeline();
    agentPanel?.syncConfig();
  }
  el('message').hidden = true;
  return session;
}
const host: EpisodeHost = {
  async advance(ticks) {
    await request({ type: 'step', ticks });
    return { ...current.sample, done: current.done };
  },
  async append(commands, until) {
    await request({ type: 'append', commands, until });
  },
  async expose(options?: ExposeOptions) {
    return { tick: activeFrame().sample.tick, ...view.policyExposure(options) };
  },
};
function liveRemotePolicy() {
  return workspace === 'evaluation' && isRemotePolicy(session.policy);
}
function drawLatency() {
  const times = (remote?.trace?.blocks ?? [])
    .map((block) => block.requestMs)
    .filter((ms) => ms !== undefined);
  const latest = times.at(-1),
    chart = document.querySelector<SVGSVGElement>('#latency-chart')!,
    curve = chart.querySelector('polyline')!;
  el('remote-policy-latency').textContent = latest === undefined ? '—' : Math.round(latest) + ' ms';
  el('remote-policy-latency').title =
    latest === undefined
      ? ''
      : remote?.asyncActive && remote.lastSpliceWaitMs !== undefined
        ? `Async 2.5Hz · RTT ${Math.round(latest)} ms · splice wait ${Math.round(remote.lastSpliceWaitMs)} ms`
        : `${Math.round(latest)} ms`;
  chart.toggleAttribute('hidden', latest === undefined);
  if (latest === undefined) {
    curve.removeAttribute('points');
    return;
  }
  const xStep = 82 / Math.max(1, times.length - 1),
    yScale = 17 / Math.max(1, ...times);
  const points = times.map((ms, i) => [3 + i * xStep, 21 - ms * yScale]);
  curve.setAttribute('points', points.map(([x, y]) => x + ',' + y).join(' '));
  const [x, y] = points.at(-1)!,
    dot = chart.querySelector('circle')!;
  dot.setAttribute('cx', String(x));
  dot.setAttribute('cy', String(y));
}
async function stopRemote() {
  generation++;
  playing = false;
  policyOrchestrator?.abort();
  const prior = remote;
  try {
    await prior?.cancel();
  } finally {
    await operating?.catch(() => {});
    remote = undefined;
    drawLatency();
    failed = false;
    connection = 'idle';
  }
}
async function reset() {
  let failure: unknown;
  try {
    if (!session.replay) await stopRemote();
  } catch (error) {
    failure = error;
  }
  orchestratorUntilTick = 0;
  policyOrchestrator?.reset();
  teleopUserPaused = false;
  await request({ type: 'reset' });
  if (failure) report(failure);
  else el('message').hidden = true;
}
async function sendTeleop(action: ManipulationIntent, autoPlay = true, scheduled = false) {
  const manual = workspace === 'teleop' && !scheduled;
  const stop = action.type === 'stop';
  if (manual && stop) handRemote.stop();
  const state = current.teleop;
  const inFlight = [state?.latest, state?.left.operation, state?.right.operation].some(op =>
    op && op.phase !== 'finished' && op.phase !== 'rejected');
  // A paused direct jog has no next physics tick at which to admit a queued stop.
  const jog = manual && (!stop || (!current.playing && !inFlight));
  const reply = await request({ type: 'teleop', action, jog });
  if (reply.type !== 'frame') throw new Error('Missing teleop frame');
  if (autoPlay && (workspace === 'teleop' || workspace === 'agent') && !current.playing && !teleopUserPaused) {
    await request({ type: 'play' });
  }
  return current;
}
function resolveClickSide(point: Vec3): TeleopSide {
  if (teleopSide === 'left' || teleopSide === 'right') return teleopSide;
  const teleop = current?.teleop;
  if (!teleop) return point[1] >= 0 ? 'left' : 'right';
  const dl = Math.hypot(point[0] - teleop.left.actual[0], point[1] - teleop.left.actual[1]);
  const dr = Math.hypot(point[0] - teleop.right.actual[0], point[1] - teleop.right.actual[1]);
  return dl <= dr ? 'left' : 'right';
}
function setTeleopSide(next: TeleopTargetSide) {
  teleopSide = next;
  if (current) updateTeleopUI(current);
}
async function ensureModelRoute(epoch: number) {
  if (!trustedOrigin) throw new Error(t('relayNeeded'));
  const chosen = modelField().value;
  await refreshModels();
  if (epoch !== generation) return undefined;
  if (modelProblem) throw new Error(t(modelProblem));
  if (!models.some((m) => m.id === chosen)) throw new Error(t('modelRevoked'));
  const route = modelRoute(trustedOrigin + '/models/' + chosen + '/policy');
  if (!geometry) {
    const res = await fetch('./workcell/training-geometry.json');
    if (!res.ok) throw new Error(t('missingGeometry'));
    geometry = await trainingGeometry(new Uint8Array(await res.arrayBuffer()), installation.trainingGeometrySha256);
  }
  if (epoch !== generation) return undefined;
  const url = new URL(route.path, location.href);
  url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  return { route, url };
}
async function getRun(epoch: number) {
  if (remote) return remote;
  const ready = await ensureModelRoute(epoch);
  if (!ready) return;
  const { route, url } = ready;
  remote = new RemotePolicyRun(
    { prompt: session.prompt, horizonTicks: session.horizonTicks },
    session.seed,
    route.model,
    spec,
    geometry!,
    current.sample,
    host,
    async (signal, lost) => new SocketExchange(await dial(() => new WebSocket(url), signal), lost),
    (state) => {
      connection = state;
      if (state === 'connected') drawLatency();
      if (state === 'fault') {
        failed = true;
        if (!operating)
          report(t('disconnected') + ' ' + current.sample.tick + ' · ' + t('cleanupUnknown'));
      }
      showFrame(current);
    },
    'ymir-studio@1',
    'sync'
  );
  return remote;
}
async function operateOrchestrated() {
  if (operating || failed || !policyOrchestrator) throw new Error(t('resetRequired'));
  const originalTask = selectedPrompt().trim();
  if (!originalTask) throw new Error(t('needPrompt'));
  const epoch = generation;
  playing = true;
  const sceneObjects = session.task.scene.objects.map((o) => {
    // An instance the locales do not name is labelled as its catalog object.
    const named = (strings: Record<Key, string>) =>
      [o.name, assetOf(o)].map((name) => `object_${name}` as Key).find((key) => Object.hasOwn(strings, key));
    const en = named(locales.en),
      zh = named(locales.zh);
    const enName = en ? locales.en[en] : o.name;
    const zhName = zh ? locales.zh[zh] : '';
    const label = zhName && zhName !== enName ? `${enName} / ${zhName}` : enName;
    return {
      name: o.name,
      label,
      isContainer: Boolean(catalogEntry(spec, o)?.interiorM),
    };
  });
  operating = (async () => {
    const ready = await ensureModelRoute(epoch);
    if (!ready || epoch !== generation) return;
    await policyOrchestrator!.run({
      originalTask,
      taskName: session.task.id,
      seed: session.seed,
      spec,
      geometry: geometry!,
      policyModel: ready.route.model,
      policyMode: 'sync',
      horizonTicks: session.horizonTicks,
      confirmedUntilTick: orchestratorUntilTick,
      sceneObjects,
      host,
      connect: async (signal, lost) =>
        new SocketExchange(await dial(() => new WebSocket(ready.url), signal), lost),
      getState: () => ({
        tick: current.sample.tick,
        joints: current.sample.joints,
        done: current.done,
        goalSuccess: current.done && current.result?.success,
      }),
      captureHeadJpeg: (scale = 1) => view.headExposure(scale).jpeg,
      onRunCreated: (run) => {
        remote = run;
      },
      onConnectionState: (state) => {
        connection = state;
        if (state === 'connected') drawLatency();
        if (state === 'fault') failed = true;
        showFrame(current);
      },
      onConfirmedUntil: (u) => {
        orchestratorUntilTick = Math.max(orchestratorUntilTick, u);
      },
      shouldStop: () => epoch !== generation || !playing || operatorBlocked(),
    });
  })();
  showFrame(current);
  try {
    await operating;
  } catch (error) {
    if (epoch === generation) {
      failed = true;
      connection = 'fault';
    }
    throw explain(error);
  } finally {
    operating = undefined;
    playing = false;
    showFrame(current);
  }
}
async function operate(ticks: number, continuous: boolean) {
  if (operating || failed) throw new Error(t('resetRequired'));
  const epoch = generation;
  playing = continuous;
  operating = (async () => {
    const run = await getRun(epoch);
    if (!run || epoch !== generation) return;
    do {
      const start = performance.now();
      await run.advance(continuous ? 20 : ticks, () => epoch !== generation || (continuous && !playing));
      if (!continuous || !playing || current.done || epoch !== generation) break;
      await new Promise((resolve) =>
        setTimeout(resolve, Math.max(0, 1000 / 30 - (performance.now() - start)))
      );
    } while (playing && epoch === generation);
  })();
  showFrame(current);
  try {
    await operating;
  } catch (error) {
    if (epoch === generation && remote) {
      failed = true;
      connection = 'fault';
    }
    throw explain(error);
  } finally {
    operating = undefined;
    playing = false;
    showFrame(current);
  }
}
async function advance(ticks: number) {
  await applyPrompt();
  if (liveRemotePolicy()) await operate(ticks, false);
  else await host.advance(ticks);
  return current.sample;
}
async function recording(trace?: RemotePolicyTrace, options?: { partial?: boolean; asActions?: boolean }): Promise<Recording> {
  const reply = await request({
    type: 'record',
    trace: session.replay || options?.asActions ? undefined : (trace ?? remote?.trace),
    ...(options?.partial && { partial: true }),
    ...(options?.asActions && { asActions: true }),
  });
  if (reply.type !== 'record') throw new Error('Missing recording');
  return reply.recording;
}
function save(url: string, name: string) {
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
}
// The operator's input. An agent's calls do not come this way.
function bind(id: string, event: string, fn: () => unknown) {
  el(id).addEventListener(event, () => {
    if (!operatorMay(id)) return;
    Promise.resolve().then(fn).catch(report);
  });
}
function togglePanel(open: boolean) {
  el('inspector').hidden = !open;
  el('inspect').setAttribute('aria-expanded', String(open));
  if (open) el('close-panel').focus();
  else el('inspect').focus();
}
async function changeSetup(action: () => Promise<unknown>) {
  const previous = setupChange;
  const change = (async () => {
    if (previous) await previous.catch(() => {});
    await action();
  })();
  setupChange = change;
  try {
    await change;
  } finally {
    if (setupChange === change) {
      setupChange = undefined;
      populate();
      if (current) showFrame(current);
    }
  }
}
async function applyPrompt() {
  if (workspace !== 'evaluation' || evaluationLocked()) return;
  const task = withTaskPrompt(session.task, promptDrafts.get(presetId));
  if (task !== session.task)
    await changeSetup(() => load(task, session.seed, presetId, modeOf(session), session.horizonTicks, undefined, session.actions));
}
function sameTaskSelection(a: Session, b: Session) {
  return (
    a.task.id === b.task.id &&
    a.seed === b.seed &&
    canonical(a.task.scene) === canonical(b.task.scene) &&
    canonical(a.goal ?? null) === canonical(b.goal ?? null)
  );
}
async function switchWorkspace(next: WorkspaceMode) {
  await changeSetup(async () => {
    if (next === workspace) return;
    if (evaluationLocked()) throw new Error(t('resetToChange'));
    const prevMode = workspace;
    const previous =
      workspace === 'agent'
        ? agentSession
        : workspace === 'teleop'
          ? teleopSession
          : workspace === 'evaluation'
            ? evaluation
            : undefined;
    const desiredKey = previous ? presetId : undefined;
    if (prevMode === 'agent') agentPanel?.deactivate();
    workspace = next;
    const reply = await request({ type: 'workspace', mode: next });
    if (next === 'teleop') {
      if (matchMedia('(max-width: 1120px)').matches) setSidebar(false, false);
      if (!controlDockOpen) setControlDock(true, false);
      if (reply.type === 'empty') {
        const seed = previous?.seed ?? evaluation?.seed;
        const input =
          (desiredKey && desiredKey !== 'custom' ? taskInput(desiredKey) : undefined) ??
          previous?.task ??
          evaluation?.task ??
          presets[opening];
        await load(input, seed, desiredKey ?? evalPresetId, 'teleop', undefined, undefined, undefined, 'teleop');
      } else if (previous && teleopSession && (teleopPresetId !== desiredKey || !sameTaskSelection(teleopSession, previous))) {
        const input = (desiredKey && desiredKey !== 'custom' ? taskInput(desiredKey) : undefined) ?? previous.task;
        await load(input, previous.seed, desiredKey ?? evalPresetId, 'teleop', undefined, undefined, undefined, 'teleop');
      } else {
        presetId = teleopPresetId ?? evalPresetId;
      }
      requestAnimationFrame(() => {
        if (mode === 'orbit' && teleopCamera !== 'head') view.setCameraPreset(teleopCamera);
      });
    } else if (next === 'agent') {
      if (matchMedia('(max-width: 1120px)').matches) setSidebar(false, false);
      if (!controlDockOpen) setControlDock(true, false);
      if (reply.type === 'empty') {
        const seed = previous?.seed ?? evaluation?.seed;
        const input =
          (desiredKey && desiredKey !== 'custom' ? taskInput(desiredKey) : undefined) ??
          previous?.task ??
          evaluation?.task ??
          presets[opening];
        await load(input, seed, desiredKey ?? evalPresetId, 'teleop', undefined, undefined, undefined, 'agent');
      } else if (previous && agentSession && (agentPresetId !== desiredKey || !sameTaskSelection(agentSession, previous))) {
        const input = (desiredKey && desiredKey !== 'custom' ? taskInput(desiredKey) : undefined) ?? previous.task;
        await load(input, previous.seed, desiredKey ?? evalPresetId, 'teleop', undefined, undefined, undefined, 'agent');
      } else {
        presetId = agentPresetId ?? evalPresetId;
      }
      await agentPanel?.activate();
      void vlmStore.ensureModels();
    } else if (next === 'evaluation') {
      if (previous && (!evaluation || evalPresetId !== desiredKey || !sameTaskSelection(evaluation, previous))) {
        const input = (desiredKey && desiredKey !== 'custom' ? taskInput(desiredKey) : undefined) ?? previous.task;
        await load(input, previous.seed, desiredKey ?? evalPresetId, evaluationPolicy, undefined, undefined, undefined, 'evaluation');
      } else {
        presetId = evalPresetId;
      }
    }
    el('message').hidden = true;
    if (!emptyReplay()) updateJoint(true);
  });
}
function setPolicy(policy: Mode) {
  return changeSetup(() =>
    load(session.task, session.seed, presetId, policy, session.horizonTicks, undefined, session.actions)
  );
}
function chooseTask(key: string) {
  const input = taskInput(key);
  if (!input) return;
  return changeSetup(() => {
    const episodes: unknown = isObject(input) ? input.episodes : undefined;
    const seeds: unknown[] = Array.isArray(episodes)
      ? episodes.map((e) => (isObject(e) ? e.seed : undefined))
      : isObject(episodes) && Array.isArray(episodes.seeds)
        ? episodes.seeds
        : [];
    // A chosen task runs for the time its file suggests. A limit the evaluator sets lasts until another task opens.
    return load(input, seeds.includes(session.seed) ? session.seed : undefined, key, modeOf(session));
  });
}
async function removeTask(key: string) {
  if (evaluationLocked()) throw new Error(t('resetToChange'));
  promptDrafts.delete(key);
  imported = imported.filter((e) => e.key !== key);
  storeTasks();
  if (presetId === key) await chooseTask(opening);
  else populate();
}
// A scene file opens as a task that only sets the scene: it has no instruction and nothing is judged.
const isSceneFile = (input: unknown): input is Record<string, unknown> =>
  isObject(input) && !('robot' in input) && !('format' in input) && ('surfaces' in input || 'extends' in input);
const sceneTask = (scene: Record<string, unknown>, fileName: string) => ({
  schemaVersion: 1,
  id: typeof scene.id === 'string' ? scene.id : fileName.replace(/\.json$/, ''),
  robot: robotOf(spec),
  scene,
  episodes: { seeds: [0] },
});
// The policy an imported file opens with. In Evaluate a bare scene opens with the robot holding still, and the
// operator may leave Script debug for the model policy.
function importPolicy(sceneOnly: boolean): Mode {
  if (workspace === 'teleop' || workspace === 'agent') return 'teleop';
  if (sceneOnly) return 'actions';
  return evaluation ? modeOf(evaluation) : evaluationPolicy;
}
// The policy a Scene Builder scene opens with: in Evaluate the model policy, unless the operator is in Script debug.
function builderPolicy(): Mode {
  if (workspace === 'teleop' || workspace === 'agent') return 'teleop';
  return evaluation && modeOf(evaluation) === 'actions' ? 'actions' : evaluationPolicy;
}
async function importFile(file: File, expected?: WorkspaceMode) {
  if (evaluationLocked()) throw new Error(t('resetToChange'));
  await changeSetup(async () => {
    const raw = await file.text();
    if (operatorBlocked()) throw new Error(controlLine());
    const parsed: unknown = JSON.parse(raw);
    const sceneOnly = isSceneFile(parsed);
    const input: unknown = sceneOnly ? sceneTask(parsed, file.name) : parsed;
    const replay = isRecording(input);
    if (expected === 'replay' && !replay) throw new Error(t('needRecord'));
    // A joint actions file plays on the task that is open, as the sequence Script debug edits.
    if (isActions(input)) {
      if (!evaluation || input.kind !== 'joint' || !Array.isArray(input.commands)) throw new Error(t('needJointActions'));
      const { task, seed, horizonTicks } = evaluation;
      await load(task, seed, presetId, 'actions', horizonTicks, undefined, input.commands);
      return;
    }
    if (expected === 'evaluation' && replay) throw new Error(t('needTask'));
    const key = replay ? 'custom' : taskKey(input);
    const target = workspace === 'agent' ? 'agent' : undefined;
    await load(input, undefined, key, importPolicy(sceneOnly), undefined, file.name, undefined, target);
    if (!replay) remember(key, input);
  });
}
async function importFiles(files: FileList | File[], expected?: WorkspaceMode) {
  const list = Array.from(files);
  if (!list.length) return;
  if (list.length === 1) return importFile(list[0], expected);
  if (evaluationLocked()) throw new Error(t('resetToChange'));
  await changeSetup(async () => {
    const texts = await Promise.all(list.map((file) => file.text()));
    if (operatorBlocked()) throw new Error(controlLine());
    const importedBatch: { key: string; input: unknown; name: string; sceneOnly: boolean }[] = [];
    let firstError: unknown;
    for (const [i, file] of list.entries()) {
      try {
        const parsed: unknown = JSON.parse(texts[i]);
        const sceneOnly = isSceneFile(parsed);
        const input: unknown = sceneOnly ? sceneTask(parsed, file.name) : parsed;
        if (isRecording(input) || isActions(input)) continue;
        await request({ type: 'validateLoad', input });
        if (operatorBlocked()) throw new Error(controlLine());
        importedBatch.push({ key: taskKey(input), input, name: file.name, sceneOnly });
      } catch (error) {
        if (operatorBlocked()) throw new Error(controlLine());
        firstError ??= error;
      }
    }
    if (operatorBlocked()) throw new Error(controlLine());
    for (const entry of importedBatch) remember(entry.key, entry.input);
    if (importedBatch.length) {
      const first = importedBatch[0];
      const target = workspace === 'agent' ? 'agent' : undefined;
      await load(first.input, undefined, first.key, importPolicy(first.sceneOnly), undefined, first.name, undefined, target);
      if (pickerOpen()) renderTaskPicker(true);
    }
    if (firstError) report(firstError);
  });
}
function bindUI() {
  const approxTok = (text: string) => {
    if (!text) return 0;
    let cjk = 0;
    for (const ch of text) if (ch.charCodeAt(0) > 0x2e7f) cjk++;
    return Math.max(1, Math.ceil(cjk * 1.1 + (text.length - cjk) / 4));
  };
  const flashBlock = (id: string) => {
    const node = el(id);
    node.classList.remove('flash');
    void node.offsetWidth;
    node.classList.add('flash');
  };
  const renderAgentContext = () => {
    const snap = agentPanel?.getContextSnapshot();
    if (!snap) return;
    const totalSysTok = snap.estimatedSystemTokens;
    const cachePct = snap.totalTokens > 0 ? `${Math.round(snap.cacheHitRate * 100)}%` : '—';
    el('agent-ctx-meta').textContent = snap.locked
      ? `${t('agentPrefixLocked')} ${cachePct} · ~${totalSysTok} + ${snap.estimatedToolsTokens} tok`
      : `${t('agentPrefixLive')} · ~${totalSysTok} + ${snap.estimatedToolsTokens} tok`;

    const banner = el('agent-ctx-lock-banner');
    const applyReset = el('agent-ctx-apply-reset');
    if (snap.locked) {
      banner.hidden = false;
      banner.classList.toggle('dirty', snap.dirtyWhileLocked);
      banner.textContent = snap.dirtyWhileLocked
        ? t('agentPrefixDirty')
        : `${t('agentPrefixLocked')} (${cachePct})`;
      applyReset.hidden = !snap.dirtyWhileLocked;
    } else {
      banner.hidden = true;
      applyReset.hidden = true;
    }

    el('ctx-core-text').textContent = snap.parts.core;
    el('ctx-core-tok').textContent = `~${approxTok(snap.parts.core)} tok`;

    el('ctx-policy-tag').textContent =
      snap.driftPolicy === 'abort' ? t('agentPolicyAbort') : t('agentPolicyContinue');
    el('ctx-policy-text').textContent = snap.parts.policy;
    el('ctx-policy-tok').textContent = `~${approxTok(snap.parts.policy)} tok`;
    if (lastCtxPolicy !== undefined && lastCtxPolicy !== snap.driftPolicy) flashBlock('ctx-block-policy');
    lastCtxPolicy = snap.driftPolicy;

    el('ctx-goal-text').textContent = snap.parts.taskGoal;
    el('ctx-goal-tok').textContent = `~${approxTok(snap.parts.taskGoal)} tok`;
    if (lastCtxGoalText && lastCtxGoalText !== snap.parts.taskGoal) flashBlock('ctx-block-goal');
    lastCtxGoalText = snap.parts.taskGoal;

    const customArea = el<HTMLTextAreaElement>('agent-custom-instructions');
    if (document.activeElement !== customArea && customArea.value !== snap.customInstructions) {
      customArea.value = snap.customInstructions;
    }
    const customTok = snap.parts.custom ? approxTok(snap.parts.custom) : 0;
    el('ctx-custom-tok').textContent = customTok > 0 ? `~${customTok} tok` : '0 tok';
    el('agent-custom-clear').hidden = !snap.customInstructions.trim();

    el('ctx-tools-count').textContent = `${snap.tools.length} tools`;
    el('ctx-tools-tok').textContent = `~${snap.estimatedToolsTokens} tok`;
    if (!ctxToolsPopulated) {
      ctxToolsPopulated = true;
      el('ctx-tools-pills').replaceChildren(
        ...snap.tools.map((tool) => {
          const pill = document.createElement('span');
          pill.className = 'ctx-tool-pill';
          pill.textContent = tool.name;
          return pill;
        }),
      );
      el('ctx-tools-list').replaceChildren(
        ...snap.tools.map((tool) => {
          const item = document.createElement('div');
          item.className = 'ctx-tool-item';
          const name = document.createElement('strong');
          name.textContent = `${tool.name}(`;
          const params = document.createElement('span');
          params.className = 'ctx-tool-params';
          params.textContent = tool.params.join(', ');
          const close = document.createElement('strong');
          close.textContent = ')';
          const desc = document.createElement('div');
          desc.textContent = tool.description;
          item.append(name, params, close, desc);
          return item;
        }),
      );
    }

    const openingPre = el('ctx-opening-text');
    const transcriptList = el('ctx-transcript-list');
    if (snap.transcript.length === 0) {
      el('ctx-messages-title').textContent = t('agentCtxOpeningTitle');
      el('ctx-messages-tag').textContent = t('agentCtxOpeningSource');
      el('ctx-messages-meta').textContent = `~${approxTok(snap.openingUserPrompt)} tok`;
      openingPre.textContent = snap.openingUserPrompt;
      openingPre.hidden = false;
      transcriptList.hidden = true;
    } else {
      el('ctx-messages-title').textContent = t('agentCtxMessagesTitle');
      el('ctx-messages-tag').textContent = `${snap.transcript.length} msgs`;
      el('ctx-messages-meta').textContent =
        snap.totalFramesInContext > 0 ? `${snap.totalFramesInContext} frames` : '';
      openingPre.hidden = true;
      transcriptList.hidden = false;
      transcriptList.replaceChildren(
        ...snap.transcript.map((m) => {
          const li = document.createElement('li');
          li.className = 'ctx-msg-row';
          const main = document.createElement('span');
          main.className = 'ctx-msg-main';
          const role = document.createElement('span');
          role.className = 'ctx-msg-role';
          role.dataset.role = m.role;
          role.textContent = m.label;
          const detail = document.createElement('span');
          detail.className = 'ctx-msg-detail';
          detail.textContent = m.detail;
          main.append(role, detail);
          li.append(main);
          if (m.cached) {
            const badge = document.createElement('span');
            badge.className = 'ctx-cache-badge';
            badge.textContent = t('agentCtxCached');
            li.append(badge);
          }
          return li;
        }),
      );
    }
  };
  refreshAgentContext = renderAgentContext;

  const setAgentTab = (next: 'terminal' | 'context') => {
    agentTab = next;
    for (const btn of el('agent-tabs').querySelectorAll<HTMLButtonElement>('button')) {
      const active = btn.dataset.agentTab === next;
      btn.setAttribute('aria-selected', String(active));
      btn.setAttribute('aria-pressed', String(active));
    }
    el('agent-term-view').hidden = next !== 'terminal';
    el('agent-ctx-view').hidden = next !== 'context';
    if (next === 'context') {
      renderAgentContext();
    } else {
      agentPanel?.fitTerminal();
      agentPanel?.focusTerminal();
    }
  };

  agentModelPicker = new ModelPicker(
    el('agent-model-picker'),
    {
      placeholder: t('vlmModelPlaceholder'),
      getModels: () => vlmStore.getModels(),
      onEnsureModels: () => void vlmStore.ensureModels(),
      emptyText: () => t('vlmNoModels'),
      onCommit: (modelId) => {
        if (!modelId) return;
        vlmStore.patchRoleEndpoint('agent', { model: modelId });
      },
    },
    'agent-model-input',
  );
  const applyAgentVlmEndpoint = () => {
    const endpoint = vlmStore.resolve('agent');
    agentPanel?.syncConfig({
      model: endpoint.model,
      models: vlmStore.getModels(),
    });
    if (agentModelPicker && agentModelPicker.value !== endpoint.model) {
      agentModelPicker.value = endpoint.model;
    }
    agentModelPicker?.setPlaceholder(t('vlmModelPlaceholder'));
  };
  syncAgentVlmSummary = applyAgentVlmEndpoint;
  settingsModal = new SettingsModal({
    store: vlmStore,
    t,
    getGatewayOrigin: () => trustedOrigin,
  });
  settingsModal.localize();
  vlmStore.subscribe(() => applyAgentVlmEndpoint());
  vlmStore.subscribeModels(() => {
    agentModelPicker?.refresh();
    agentPanel?.syncConfig({ models: vlmStore.getModels() });
  });

  let agentVisionState: { source: AgentVisionPayload['source']; frames: AgentVisionFrame[]; selected: number } | undefined;
  let agentVisionOpen = localStorage.getItem('ymir-agent-vision') !== '0';

  const setAgentVisionOpen = (open: boolean) => {
    agentVisionOpen = open;
    localStorage.setItem('ymir-agent-vision', open ? '1' : '0');
    el('agent-vision').hidden = !open;
    el('agent-vision-toggle').setAttribute('aria-pressed', String(open));
    if (open && !agentVisionState && workspace === 'agent') {
      void agentPanel?.capturePreview('head');
    }
    if (agentTab === 'terminal') agentPanel?.fitTerminal();
  };

  const renderAgentVisionSelected = () => {
    const st = agentVisionState;
    const img = el<HTMLImageElement>('agent-vision-img');
    const empty = el('agent-vision-empty');
    const badge = el('agent-vision-badge');
    const meta = el('agent-vision-meta');
    const strip = el('agent-vision-strip');
    if (!st || !st.frames.length) {
      img.hidden = true;
      empty.hidden = false;
      badge.dataset.source = 'preview';
      badge.textContent = t('agentVisionPreview');
      meta.textContent = '';
      strip.hidden = true;
      return;
    }
    const idx = Math.max(0, Math.min(st.frames.length - 1, st.selected));
    const frame = st.frames[idx];
    const isAgent = st.source !== 'preview';
    badge.dataset.source = isAgent ? 'agent' : 'preview';
    badge.textContent = isAgent ? `${t('agentVisionFeed')} · ${st.source}` : t('agentVisionPreview');
    const camLabel =
      frame.camera === 'left_wrist'
        ? t('agentVisionWristL')
        : frame.camera === 'right_wrist'
          ? t('agentVisionWristR')
          : t('agentVisionHead');
    const ev = frame.events.length ? ` · ${frame.events[0]}` : '';
    const count = st.frames.length > 1 ? ` · ${idx + 1}/${st.frames.length}` : '';
    meta.textContent = `${camLabel} · t=${frame.simTimeS.toFixed(1)}s${count}${ev}`;
    img.src = `data:${frame.mimeType};base64,${frame.base64}`;
    img.alt = `${camLabel} t=${frame.simTimeS.toFixed(1)}s`;
    img.hidden = false;
    empty.hidden = true;
    for (const btn of el('agent-vision-cams').querySelectorAll<HTMLButtonElement>('button')) {
      btn.setAttribute('aria-pressed', String(btn.dataset.vcam === frame.camera));
    }
    if (st.frames.length > 1) {
      strip.hidden = false;
      let headIdx = 0;
      strip.replaceChildren(
        ...st.frames.map((f, i) => {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'agent-vision-thumb';
          btn.dataset.cam = f.camera;
          btn.setAttribute('aria-pressed', String(i === idx));
          const thumb = document.createElement('img');
          thumb.src = `data:${f.mimeType};base64,${f.base64}`;
          thumb.alt = '';
          const tag = document.createElement('span');
          tag.textContent =
            f.camera === 'left_wrist' ? 'W-L' : f.camera === 'right_wrist' ? 'W-R' : `H${++headIdx}`;
          btn.append(thumb, tag);
          btn.addEventListener('click', () => {
            if (!agentVisionState) return;
            agentVisionState.selected = i;
            renderAgentVisionSelected();
          });
          return btn;
        }),
      );
    } else {
      strip.hidden = true;
      strip.replaceChildren();
    }
  };

  const renderAgentVision = (payload: AgentVisionPayload) => {
    if (!payload.frames.length) return;
    // Default to the latest frame (so when wrist close-ups are appended, they surface immediately).
    agentVisionState = {
      source: payload.source,
      frames: payload.frames,
      selected: payload.frames.length - 1,
    };
    renderAgentVisionSelected();
    if (agentTab === 'terminal') agentPanel?.fitTerminal();
  };

  const updateAgentStatusUI = (st: AgentStatusPayload) => {
    agentRunning = st.running;
    const pill = el('agent-state-pill');
    const stateKey = st.goalMet ? 'goal' : st.running ? 'running' : 'idle';
    const stateLabel = t(st.goalMet ? 'agentGoalMet' : st.running ? 'agentRunning' : 'agentIdle');
    pill.dataset.state = stateKey;
    pill.textContent = stateLabel;
    el('control-open-dot').dataset.state = stateKey;
    const cacheStr = st.totalTokens > 0 ? `${Math.round(st.cacheHitRate * 100)}%` : '—';
    const sbTag = st.sandbox ? ` · ${st.sandbox}` : '';
    el('agent-stats').textContent = `${st.turns} turns · cache ${cacheStr}${sbTag}`;
    const runBtn = el('agent-run');
    runBtn.className = `${st.running ? 'outline' : 'primary'} agent-run-btn`;
    runBtn.textContent = t(st.running ? 'agentStop' : 'agentRun');
    if (st.driftPolicy !== agentDriftPolicy) {
      agentDriftPolicy = st.driftPolicy;
      for (const b of el('agent-policy').querySelectorAll('button'))
        b.setAttribute('aria-pressed', String(b.dataset.drift === agentDriftPolicy));
    }
    renderAgentContext();
  };
  agentPanel = new AgentPanel(el('ghostty-host'), {
    getSpec: () => spec,
    getFrame: () => current,
    getTableTopM: () => (session ? session.task.scene.surfaces[0]?.topM ?? 0.5 : 0.5),
    getTaskInfo: () => ({
      taskName: session ? taskTitle(presetId, taskInput(presetId) ?? session.task) : presetId,
      prompt: selectedPrompt(),
    }),
    headExposure: () => view.headExposure(),
    wristExposure: (eye, lookAt, up, fovDeg) => view.wristExposure(eye, lookAt, up, fovDeg),
    sendTeleop: (action, autoPlay = true) => sendTeleop(action, autoPlay),
    compileIR: async (program, camera) => {
      const reply = await request({ type: 'compileIR', program, camera });
      if (reply.type !== 'compiled') throw new Error('Unexpected worker reply');
      return reply.result;
    },
    execIR: (program, camera, autoPlay = true, admit) => execTeleopIR(program, camera, autoPlay, admit),
    play: async () => {
      if (!current?.playing) await request({ type: 'play' });
    },
    pause: async () => {
      if (current?.playing) await request({ type: 'pause' });
    },
    reset: async () => {
      await reset();
    },
    onStatus: updateAgentStatusUI,
    onEndpointEdit: (patch) => vlmStore.patchRoleEndpoint('agent', patch),
    onVisionFrames: (payload) => renderAgentVision(payload),
    onControl: renderControl,
    takeForAgent: async (accept) => {
      if (evaluationLocked()) throw new Error('an evaluation is in progress');
      if (sceneBuilder?.active) throw new Error('the Scene Builder is open');
      accept();
      await switchWorkspace('agent');
    },
  });
  void agentPanel.start();
  const savedAgent = agentPanel.getConfig();
  applyAgentVlmEndpoint();
  el<HTMLTextAreaElement>('agent-custom-instructions').value = savedAgent.customInstructions;
  agentDriftPolicy = savedAgent.driftPolicy;
  for (const b of el('agent-policy').querySelectorAll('button'))
    b.setAttribute('aria-pressed', String(b.dataset.drift === agentDriftPolicy));

  // For work the operator started that ends after an agent has taken control.
  const requireOperator = () => {
    if (operatorBlocked()) throw new Error(controlLine());
  };
  promptRewriter = new PromptRewriterUI({
    getVlmStore: () => vlmStore,
    getPrompt: () => promptField().value,
    setPrompt: (text) => {
      requireOperator();
      promptField().value = text;
      promptDrafts.set(presetId, text);
      fitPrompt();
      refreshAgentContext();
    },
    captureHeadJpeg: () => view.headExposure().jpeg,
    getSceneObjects: () =>
      session
        ? session.task.scene.objects.map((o) => ({
            name: o.name,
            ...(o.positionM && { positionM: o.positionM }),
            isContainer: Boolean(catalogEntry(spec, o)?.interiorM),
          }))
        : [],
    isLocked: () => setupLocked() || workspace === 'replay',
    t,
    openSettings: () => settingsModal?.open(),
  });
  policyOrchestrator = new RemotePolicyOrchestratorUI({
    t,
    getVlmModel: () => vlmStore.resolve('agent').model,
    onChange: () => {
      if (current && !emptyReplay()) showFrame(current);
    },
  });
  thumbnailRenderer = new ObjectThumbnailRenderer(async (names) => {
    const reply = await request({ type: 'previewObjects', names });
    return reply.type === 'objectPreviews' ? reply.previews : [];
  });
  sceneBuilder = new SceneBuilderUI({
    getSpec: () => spec,
    getView: () => view,
    getVlmStore: () => vlmStore,
    getTaskPrompt: () => promptField().value,
    setTaskPrompt: (text) => {
      requireOperator();
      promptField().value = text;
      promptDrafts.set(presetId, text);
      fitPrompt();
    },
    t,
    objectLabel: (name) => words.objectName(name),
    openSettings: () => settingsModal?.open(),
    thumbnails: thumbnailRenderer,
    onApplyLiveScene: async (task) => {
      requireOperator();
      await load(task, 0, 'custom', builderPolicy(), task.horizonTicks, undefined, undefined, workspace === 'replay' ? 'evaluation' : workspace);
    },
    onSaveTask: async (task) => {
      requireOperator();
      const key = taskKey(task);
      await load(task, 0, key, builderPolicy(), task.horizonTicks, undefined, undefined, workspace === 'replay' ? 'evaluation' : workspace);
      // Only a task that loads joins the list and the browser's storage.
      remember(key, task);
      populate();
    },
    onRewritePrompt: async (onStatus) => {
      await promptRewriter?.trigger(onStatus);
    },
    onClose: () => {
      populate();
    },
    isLocked: operatorBlocked,
  });
  bind('scene-builder-open', 'click', () => {
    if (!session || workspace === 'replay' || evaluationLocked()) return;
    sceneBuilder?.open(session.task, session.seed);
  });

  bind('eval-mode', 'click', () => switchWorkspace('evaluation'));
  bind('teleop-mode', 'click', () => switchWorkspace('teleop'));
  bind('agent-mode', 'click', () => switchWorkspace('agent'));
  bind('replay-mode', 'click', () => switchWorkspace('replay'));
  bind('inspect', 'click', () => togglePanel(!!el('inspector').hidden));
  bind('close-panel', 'click', () => togglePanel(false));
  const editingField = (target: EventTarget | null) =>
    target instanceof HTMLElement &&
    (target.tagName === 'INPUT' ||
      target.tagName === 'TEXTAREA' ||
      target.tagName === 'SELECT' ||
      target.isContentEditable ||
      Boolean(target.closest('#ghostty-host')));
  window.addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
      if (e.ctrlKey && !e.metaKey && editingField(e.target)) return;
      e.preventDefault();
      if (!operatorMay('task-browse')) return;
      if (pickerOpen()) closeTaskPicker(true);
      else openTaskPicker();
      return;
    }
    if (e.key === '/' && !e.metaKey && !e.ctrlKey && !e.altKey && !editingField(e.target) && !pickerOpen()) {
      if (workspace !== 'replay' && !setupLocked()) {
        e.preventDefault();
        openTaskPicker();
      }
      return;
    }
    if (e.key === 'Escape') {
      if (pickerOpen()) {
        e.preventDefault();
        closeTaskPicker(true);
        return;
      }
      if (workspace === 'teleop' && current?.teleop && operatorMay('teleop-stop')) {
        sendTeleop({ type: 'stop', side: 'both' }, false).catch(report);
        return;
      }
      if (pinned !== undefined) {
        pinned = undefined;
        placeChip();
      } else if (!el('inspector').hidden) togglePanel(false);
      return;
    }
    if (!operatorMay('teleop-panel')) return;
    if (workspace !== 'teleop' || !current?.teleop || e.metaKey || e.ctrlKey || e.altKey || editingField(e.target))
      return;
    const fine = e.shiftKey;
    const stepM = fine ? Math.max(0.005, teleopPosStep / 3) : teleopPosStep;
    const stepDeg = fine ? Math.max(5, Math.round(teleopAngStep / 3)) : teleopAngStep;
    const k = e.key.toLowerCase();
    if (k === '1') return setTeleopSide('left');
    if (k === '2') return setTeleopSide('right');
    if (k === '3') return setTeleopSide('both');
    if (e.key === 'Tab' && (e.target === document.body || e.target === el('canvas'))) {
      e.preventDefault();
      setTeleopSide(teleopSide === 'left' ? 'right' : 'left');
      return;
    }
    if (handRemote.key(k, fine)) {
      e.preventDefault();
      return;
    }
    if (e.code === 'Space' && !(e.target instanceof HTMLButtonElement)) {
      e.preventDefault();
      const ref = current.teleop[teleopSide === 'right' ? 'right' : 'left'];
      const next = ref.closure >= 0.5 ? 0 : 1;
      sendTeleop({
        type: 'grip',
        side: teleopSide,
        closure: next,
        ...(next === 0 && teleopReleaseLift && { retractM: 0.04 }),
      }).catch(report);
      return;
    }
    const moveMap: Record<string, Vec3> = {
      w: [stepM, 0, 0],
      s: [-stepM, 0, 0],
      a: [0, stepM, 0],
      d: [0, -stepM, 0],
      q: [0, 0, stepM],
      e: [0, 0, -stepM],
    };
    const moveOpts = () => ({
      profile: fine ? ('creep' as const) : teleopProfile,
      until: teleopContactStop ? ('contact' as const) : ('reached' as const),
      stopOnSlip: teleopSlipStop,
    });
    if (moveMap[k]) {
      e.preventDefault();
      sendTeleop({
        type: 'nudge',
        side: teleopSide,
        deltaM: moveMap[k],
        frame: teleopFrame,
        ...moveOpts(),
      }).catch(report);
      return;
    }
    const pivot = teleopPourPivot ? { pivotOffsetM: 0.045 } : {};
    if (k === 'r' || k === 'f') {
      e.preventDefault();
      sendTeleop({
        type: 'nudge',
        side: teleopSide,
        deltaYawDeg: k === 'r' ? stepDeg : -stepDeg,
        ...pivot,
        ...moveOpts(),
      }).catch(report);
      return;
    }
    if (k === 't' || k === 'g') {
      e.preventDefault();
      sendTeleop({
        type: 'nudge',
        side: teleopSide,
        deltaPitchDeg: k === 't' ? stepDeg : -stepDeg,
        ...pivot,
        ...moveOpts(),
      }).catch(report);
      return;
    }
    if (k === 'z' || k === 'c') {
      e.preventDefault();
      sendTeleop({
        type: 'nudge',
        side: teleopSide,
        deltaRollDeg: k === 'c' ? stepDeg : -stepDeg,
        ...pivot,
        ...moveOpts(),
      }).catch(report);
      return;
    }
    if (k === 'x') {
      e.preventDefault();
      sendTeleop({
        type: 'orient',
        side: teleopSide,
        yawDeg: 0,
        pitchDeg: 0,
        rollDeg: 0,
        profile: teleopProfile,
        stopOnSlip: teleopSlipStop,
      }).catch(report);
      return;
    }
    if (k === 'h') {
      e.preventDefault();
      sendTeleop({ type: 'home', side: teleopSide, profile: teleopProfile }).catch(report);
    }
  });
  bind('play', 'click', async () => {
    await setupChange;
    if (emptyReplay() || setupProblem()) return;
    if (playing) {
      playing = false;
      policyOrchestrator?.abort();
      showFrame(current);
      await operating;
      return;
    }
    await applyPrompt();
    if (current.done || (liveRemotePolicy() && policyOrchestrator?.isCompleted)) await reset();
    if (liveRemotePolicy()) {
      if (policyOrchestrator?.enabled) await operateOrchestrated();
      else await operate(0, true);
      return;
    }
    if (workspace === 'teleop') teleopUserPaused = current.playing;
    await request({ type: current.playing ? 'pause' : 'play' });
  });
  bind('step', 'click', async () => {
    await setupChange;
    if (!emptyReplay() && !setupProblem()) await advance(1);
  });
  bind('reset', 'click', async () => {
    await setupChange;
    if (!emptyReplay()) await reset();
  });
  el('tasks').addEventListener('click', (event) => {
    const { task, remove } = (event.target as Element).closest('button')?.dataset ?? {};
    Promise.resolve()
      .then(() => (remove ? removeTask(remove) : task ? chooseTask(task) : undefined))
      .catch(report);
  });
  bind('task-card', 'click', () => (pickerOpen() ? closeTaskPicker(true) : openTaskPicker()));
  bind('task-browse', 'click', () => (pickerOpen() ? closeTaskPicker(true) : openTaskPicker()));
  bind('task-prev', 'click', () => stepTask(-1));
  bind('task-next', 'click', () => stepTask(1));
  bind('task-picker-close', 'click', () => closeTaskPicker(true));
  bind('task-picker-backdrop', 'click', () => closeTaskPicker(false));
  bind('picker-open-task', 'click', () => el('task-file').click());
  el('task-search').addEventListener('input', () => {
    pickerQuery = el<HTMLInputElement>('task-search').value;
    renderTaskPicker(true);
  });
  el('task-filters').addEventListener('click', (event) => {
    const filter = (event.target as Element).closest('button')?.dataset.filter as TaskFilter | undefined;
    if (!filter || filter === pickerFilter) return;
    pickerFilter = filter;
    renderTaskPicker(true);
    el('task-search').focus();
  });
  el('task-picker-list').addEventListener('click', (event) => {
    const btn = (event.target as Element).closest('button');
    if (!btn) return;
    const { task, remove } = btn.dataset;
    if (remove) {
      Promise.resolve().then(() => removeTask(remove)).catch(report);
      return;
    }
    if (task) {
      closeTaskPicker(false);
      Promise.resolve().then(() => chooseTask(task)).catch(report);
    }
  });
  el('task-picker').addEventListener('keydown', (e) => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      if (!pickerRows.length) return;
      e.preventDefault();
      const idx = pickerRows.findIndex((r) => r.key === pickerActiveKey);
      const next = pickerRows[(idx < 0 ? 0 : idx + (e.key === 'ArrowDown' ? 1 : -1) + pickerRows.length) % pickerRows.length];
      pickerActiveKey = next.key;
      renderTaskPicker(true);
      return;
    }
    if (e.key === 'Enter' && pickerActiveKey && pickerRows.some((r) => r.key === pickerActiveKey)) {
      e.preventDefault();
      const chosen = pickerActiveKey;
      closeTaskPicker(false);
      Promise.resolve().then(() => chooseTask(chosen)).catch(report);
    }
  });
  bind('sidebar-close', 'click', () => {
    setSidebar(false);
    el('sidebar-open').focus();
  });
  bind('sidebar-open', 'click', () => {
    setSidebar(true);
    el('sidebar-close').focus();
  });
  el('seed').addEventListener('click', (event) => {
    const seed = Number((event.target as Element).closest('button')?.dataset.seed);
    if (!Number.isSafeInteger(seed) || seed === session.seed) return;
    changeSetup(() =>
      load(session.task, seed, presetId, modeOf(session), session.horizonTicks, undefined, session.actions)
    ).catch(
      report
    );
  });
  bind('script-debug', 'change', () =>
    setPolicy(el<HTMLInputElement>('script-debug').checked ? 'actions' : evaluationPolicy)
  );
  bind('script-mode', 'click', () => setPolicy(evaluationPolicy));
  // The policy that runs the evaluation, and the style of the teacher's runs.
  el('policy').addEventListener('click', (event) => {
    const button = (event.target as Element).closest('button');
    if (!button || choiceOf(button) === modeOf(session) || setupLocked()) return;
    setPolicy(choiceOf(button)).catch(report);
  });
  document.getElementById('teacher-style')?.addEventListener('click', (event) => {
    const value = (event.target as Element).closest('button')?.dataset.style;
    const chosen = teacherStyles.find((style) => style === value);
    if (!chosen || chosen === teacherStyle || setupLocked()) return;
    teacherStyle = chosen;
    localStorage.setItem('ymir-teacher-style', chosen);
    if (modeOf(session) === 'teacher') setPolicy('teacher').catch(report);
  });
  bind('task-prompt', 'input', () => {
    promptDrafts.set(presetId, promptField().value);
    fitPrompt();
    showFrame(current);
    if (workspace === 'agent') agentPanel?.syncConfig();
  });
  bind('model', 'change', () => {
    localStorage.setItem('ymir-model', modelField().value);
    showFrame(current);
  });
  bind('model-refresh', 'click', refreshModels);
  bind('stop-on-success', 'change', () => {
    if (workspace !== 'evaluation' || setupLocked() || !session.goal) return;
    localStorage.setItem('ymir.stopOnSuccess', String(stopField().checked));
    return changeSetup(() =>
      load(session.task, session.seed, presetId, modeOf(session), session.horizonTicks, undefined, session.actions)
    );
  });
  bind('time-limit', 'input', () => showFrame(current));
  bind('time-limit', 'change', () => {
    if (!limitField().validity.valid) return;
    const ticks = ticksFromSeconds(limitField().valueAsNumber, spec.physicsHz);
    return changeSetup(async () => {
      if (ticks !== session.horizonTicks)
        await load(session.task, session.seed, presetId, modeOf(session), ticks, undefined, session.actions);
    });
  });
  window.addEventListener('pagehide', () => {
    void remote?.cancel().catch(() => {});
  });
  bind('open-task', 'click', () => el('task-file').click());
  bind('open-record', 'click', () => el('record-file').click());
  bind('choose-record', 'click', () => el('record-file').click());
  for (const [id, expected] of [
    ['task-file', 'evaluation'],
    ['record-file', 'replay'],
  ] as const) {
    // A file chosen while an agent holds control is not opened. It can be chosen again.
    el(id).addEventListener('click', () => (el<HTMLInputElement>(id).value = ''));
    bind(id, 'change', async () => {
      const field = el<HTMLInputElement>(id),
        files = field.files ? Array.from(field.files) : [];
      field.value = '';
      if (files.length) await importFiles(files, expected);
    });
  }
  window.addEventListener('dragover', (e) => {
    e.preventDefault();
    if (operatorBlocked()) return;
    document.body.classList.add('drag');
  });
  window.addEventListener('dragleave', (e) => {
    if (!e.relatedTarget) document.body.classList.remove('drag');
  });
  window.addEventListener('drop', (e) => {
    e.preventDefault();
    document.body.classList.remove('drag');
    if (operatorBlocked()) return;
    const files = e.dataTransfer?.files ? Array.from(e.dataTransfer.files) : [];
    if (files.length) importFiles(files).catch(report);
  });
  const exportRecording = async () => {
    const orchestrated = !session.replay && Boolean(policyOrchestrator?.hasTimeline);
    const r = await recording(undefined, orchestrated ? { partial: !current.done, asActions: true } : undefined);
    const url = URL.createObjectURL(new Blob([JSON.stringify(r) + '\n'], { type: 'application/json' }));
    save(url, `${r.spec.task}-${r.spec.seed}.ymir.json`);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  bind('export', 'click', exportRecording);
  bind('teleop-export', 'click', exportRecording);
  bind('agent-export', 'click', exportRecording);
  bind('agent-run', 'click', () => {
    if (agentRunning) {
      agentPanel?.sendCommand('/stop');
      return;
    }
    const endpoint = vlmStore.resolve('agent');
    agentPanel?.syncConfig({
      model: endpoint.model,
      driftPolicy: agentDriftPolicy,
      customInstructions: el<HTMLTextAreaElement>('agent-custom-instructions').value,
    });
    if (agentTab !== 'terminal') setAgentTab('terminal');
    agentPanel?.sendCommand('/run');
    agentPanel?.focusTerminal();
  });
  el('agent-tabs').addEventListener('click', (event) => {
    const tab = (event.target as Element).closest('button')?.dataset.agentTab;
    if (tab === 'terminal' || tab === 'context') setAgentTab(tab);
  });
  bind('control-close', 'click', () => {
    setControlDock(false);
    el('control-open').focus();
  });
  bind('control-open', 'click', () => {
    setControlDock(true);
    el('control-close').focus();
  });
  bind('agent-vision-toggle', 'click', () => setAgentVisionOpen(!agentVisionOpen));
  el('agent-vision-cams').addEventListener('click', (event) => {
    const cam = (event.target as Element).closest('button')?.dataset.vcam;
    if (cam === 'head' || cam === 'left_wrist' || cam === 'right_wrist') {
      void agentPanel?.capturePreview(cam);
    }
  });
  bind('agent-vision-stage', 'click', () => {
    if (!agentVisionState?.frames.length) return;
    el('agent-vision-stage').classList.toggle('expanded');
    if (agentTab === 'terminal') agentPanel?.fitTerminal();
  });
  el('agent-vision-stage').addEventListener('transitionend', () => {
    if (agentTab === 'terminal') agentPanel?.fitTerminal();
  });
  el('agent-vision-img').addEventListener('load', () => {
    if (agentTab === 'terminal') agentPanel?.fitTerminal();
  });
  setAgentVisionOpen(agentVisionOpen);
  bind('agent-custom-instructions', 'input', () => {
    agentPanel?.syncConfig({ customInstructions: el<HTMLTextAreaElement>('agent-custom-instructions').value });
  });
  bind('agent-custom-clear', 'click', () => {
    el<HTMLTextAreaElement>('agent-custom-instructions').value = '';
    agentPanel?.syncConfig({ customInstructions: '' });
  });
  bind('agent-ctx-apply-reset', 'click', () => {
    agentPanel?.sendCommand('/reset');
  });
  bind('agent-ctx-copy', 'click', async () => {
    const snap = agentPanel?.getContextSnapshot();
    if (!snap) return;
    await navigator.clipboard?.writeText(snap.parts.assembled).catch(() => {});
    const btn = el('agent-ctx-copy');
    btn.textContent = t('agentCopied');
    setTimeout(() => {
      btn.textContent = t('agentCopyPrompt');
    }, 1200);
  });
  const bindCopy = (id: string, label: Key, text: () => string | Promise<string>) =>
    bind(id, 'click', async () => {
      await navigator.clipboard.writeText(await text());
      el(id).textContent = t('agentCopied');
      setTimeout(() => (el(id).textContent = t(label)), 1200);
    });
  bindCopy('agent-mcp-copy', 'copyMcpUrl', () => el('agent-mcp-url').textContent!);
  bindCopy('agent-skill-url-copy', 'copySkillUrl', () => el('agent-skill-url').textContent!);
  bindCopy('agent-skill-copy', 'copySkill', async () => {
    const reply = await fetch('/agent/skill.md');
    if (!reply.ok) throw new Error(`/agent/skill.md: HTTP ${reply.status}`);
    return reply.text();
  });
  bind('control-take-over', 'click', () => agentPanel?.takeOver());
  bind('control-hand-back', 'click', () => agentPanel?.handBack());
  bind('control-chip', 'click', () =>
    control().state === 'operator' ? agentPanel?.allowAgents() : agentPanel?.holdAgents()
  );
  bind('agent-clear', 'click', () => agentPanel?.sendCommand('/clear'));
  el('agent-policy').addEventListener('click', (event) => {
    const val = (event.target as Element).closest('button')?.dataset.drift as DriftPolicy | undefined;
    if (val !== 'continue' && val !== 'abort') return;
    agentDriftPolicy = val;
    for (const b of el('agent-policy').querySelectorAll('button'))
      b.setAttribute('aria-pressed', String(b.dataset.drift === val));
    agentPanel?.sendCommand(`/policy ${val}`);
  });
  bind('teleop-home-all', 'click', () => sendTeleop({ type: 'home', side: 'both', profile: teleopProfile }));
  el('teleop-hover').addEventListener('click', (event) => {
    const val = Number((event.target as Element).closest('button')?.dataset.hover);
    if (!Number.isFinite(val)) return;
    teleopHoverM = val;
    for (const btn of el('teleop-hover').querySelectorAll('button'))
      btn.setAttribute('aria-pressed', String(Number(btn.dataset.hover) === val));
  });
  el('teleop-motion').addEventListener('click', (event) => {
    const val = (event.target as Element).closest('button')?.dataset.motion;
    if (val !== 'arc' && val !== 'direct') return;
    teleopMotion = val;
    for (const btn of el('teleop-motion').querySelectorAll('button'))
      btn.setAttribute('aria-pressed', String(btn.dataset.motion === val));
  });
  el('teleop-speed').addEventListener('click', (event) => {
    const val = (event.target as Element).closest('button')?.dataset.profile as SpeedProfile | undefined;
    if (!val) return;
    teleopProfile = val;
    for (const btn of el('teleop-speed').querySelectorAll('button'))
      btn.setAttribute('aria-pressed', String(btn.dataset.profile === val));
  });
  el('teleop-frame').addEventListener('click', (event) => {
    const val = (event.target as Element).closest('button')?.dataset.frame as MotionFrame | undefined;
    if (!val) return;
    teleopFrame = val;
    handRemote.refreshPreview();
    for (const btn of el('teleop-frame').querySelectorAll('button'))
      btn.setAttribute('aria-pressed', String(btn.dataset.frame === val));
  });
  el('teleop-hud').addEventListener('click', (event) => {
    const val = (event.target as Element).closest('button')?.dataset.hud;
    if (val !== 'off' && val !== 'grid') return;
    teleopHudGrid = val === 'grid';
    for (const btn of el('teleop-hud').querySelectorAll('button'))
      btn.setAttribute('aria-pressed', String(btn.dataset.hud === val));
    placeTeleopTags();
  });
  const syncGizmoDensity = () => {
    view.setTeleopDensity(teleopGizmoDensity);
    for (const btn of el('teleop-gizmo').querySelectorAll('button'))
      btn.setAttribute('aria-pressed', String(btn.dataset.gizmo === teleopGizmoDensity));
    placeTeleopTags();
  };
  syncGizmoDensity();
  el('teleop-gizmo').addEventListener('click', (event) => {
    const val = (event.target as Element).closest('button')?.dataset.gizmo as OverlayDensity | undefined;
    if (val !== 'off' && val !== 'minimal' && val !== 'full') return;
    teleopGizmoDensity = val;
    localStorage.setItem('ymir-teleop-gizmo', val);
    syncGizmoDensity();
  });
  bind('teleop-contact-stop', 'click', () => {
    teleopContactStop = !teleopContactStop;
    el('teleop-contact-stop').setAttribute('aria-pressed', String(teleopContactStop));
    updateTeleopUI(current);
  });
  bind('teleop-slip-stop', 'click', () => {
    teleopSlipStop = !teleopSlipStop;
    el('teleop-slip-stop').setAttribute('aria-pressed', String(teleopSlipStop));
  });
  bind('teleop-release-lift', 'click', () => {
    teleopReleaseLift = !teleopReleaseLift;
    el('teleop-release-lift').setAttribute('aria-pressed', String(teleopReleaseLift));
  });
  el('teleop-camera-bar').addEventListener('click', (event) => {
    const btn = (event.target as Element).closest('button');
    if (!btn) return;
    if (btn.dataset.cam) {
      const cam = btn.dataset.cam as CameraPreset | 'head';
      teleopCamera = cam;
      if (cam === 'head') setMode('head');
      else {
        setMode('orbit');
        view.setCameraPreset(cam);
      }
      if (current) updateTeleopUI(current);
      return;
    }
  });
  el('teleop-panel').addEventListener('click', (event) => {
    const btn = (event.target as Element).closest('button');
    if (!btn) return;
    if (btn.dataset.select) {
      setTeleopSide(btn.dataset.select as TeleopTargetSide);
      return;
    }
    if (btn.id === 'teleop-stop') {
      sendTeleop({ type: 'stop', side: 'both' }, false).catch(report);
    }
  });
  bind('capture', 'click', () => {
    save(view.snapshot(), `${session.task.id}-${session.seed}-${mode}-${current.sample.tick}.png`);
  });
  bind('viewport-renderer', 'change', () => {
    const url = new URL(location.href);
    url.searchParams.set('renderer', select('viewport-renderer').value);
    history.replaceState(null, '', url);
    configureRenderer();
  });
  bind('orbit', 'click', () => setMode('orbit'));
  bind('head', 'click', () => setMode('head'));
  bind('fit', 'click', () => view.fit('workcell', viewportInsets()));
  bind('joint', 'change', () => {
    if (pinned !== undefined) pinned = select('joint').selectedIndex;
    updateJoint(true);
    placeChip();
  });
  bind('ghost', 'click', () => setGhost(!ghost));
  bind('sound', 'click', () => setSound(sounds.muted));
  // Audio may start only after a gesture on the page.
  for (const type of ['pointerdown', 'keydown'] as const)
    addEventListener(type, (event) => event.isTrusted && sounds.start(), { capture: true });
  // Viewport pointer interaction: in Teleop mode, drag 3D gizmos (XY/Z) or click to hover above a surface;
  // otherwise a non-dragging click pins the joint under the cursor.
  let pressed: { x: number; y: number; button: number } | undefined;
  const canvas = el('canvas');
  const stage = el('stage');
  const setStageCursor = (cls?: 'teleop-hover-xy' | 'teleop-hover-z' | 'teleop-drag-xy' | 'teleop-drag-z') => {
    stage.classList.remove('teleop-hover-xy', 'teleop-hover-z', 'teleop-drag-xy', 'teleop-drag-z');
    if (cls) stage.classList.add(cls);
  };
  canvas.addEventListener(
    'pointerdown',
    (e) => {
      if (sceneBuilder?.active) return;
      pressed = { x: e.clientX, y: e.clientY, button: e.button };
      if (workspace === 'teleop' && e.button === 0 && current?.teleop && !operatorBlocked()) {
        const hit = view.pickTeleopGizmo(e.clientX, e.clientY);
        if (hit) {
          const anchor: Vec3 =
            hit.side === 'coop'
              ? [
                  (current.teleop.left.target[0] + current.teleop.right.target[0]) * 0.5,
                  (current.teleop.left.target[1] + current.teleop.right.target[1]) * 0.5,
                  (current.teleop.left.target[2] + current.teleop.right.target[2]) * 0.5,
                ]
              : [...current.teleop[hit.side].target];
          const isRot = hit.kind.startsWith('rot-');
          const startHit = isRot ? undefined : view.teleopDragPoint(e.clientX, e.clientY, hit.kind as 'xy' | 'z', anchor);
          if (isRot || startHit) {
            e.stopImmediatePropagation();
            if (hit.side !== 'coop' && teleopSide !== 'both') setTeleopSide(hit.side);
            teleopDrag = {
              side: hit.side,
              kind: hit.kind,
              anchor,
              startHit,
              startX: e.clientX,
              startY: e.clientY,
              lastSent: 0,
            };
            view.setControlsEnabled(false);
            view.setTeleopHover(undefined);
            view.setTeleopHighlight(hit, hit);
            setStageCursor(hit.kind === 'z' ? 'teleop-drag-z' : 'teleop-drag-xy');
            try {
              canvas.setPointerCapture(e.pointerId);
            } catch {
              /* Synthetic events in tests may have no active pointer. */
            }
          }
        }
      }
    },
    { capture: true },
  );
  canvas.addEventListener('pointermove', (e) => {
    if (sceneBuilder?.active) return;
    if (operatorBlocked()) endTeleopDrag(e.pointerId);
    if (teleopDrag) {
      const now = performance.now();
      if (now - teleopDrag.lastSent < 28) return;
      const { anchor, startHit, kind, side, startX, startY } = teleopDrag;
      teleopDrag.lastSent = now;
      if (kind.startsWith('rot-')) {
        const deg = Math.round(((e.clientX - startX) - (e.clientY - startY)) * 0.35);
        const turn =
          kind === 'rot-bend' ? { bend: deg } : kind === 'rot-sway' ? { sway: deg } : { twist: deg };
        if (handRemote.staging) {
          handRemote.applyStageGizmoDelta(undefined, turn);
        } else if (side !== 'coop') {
          streamTeleopLive({ side, turnRateDegS: turn });
        }
        return;
      }
      const hit = view.teleopDragPoint(e.clientX, e.clientY, kind as 'xy' | 'z', anchor);
      if (!hit || !startHit) return;
      const delta: Vec3 =
        kind === 'xy' ? [hit[0] - startHit[0], hit[1] - startHit[1], 0] : [0, 0, hit[2] - startHit[2]];
      if (handRemote.staging) {
        handRemote.applyStageGizmoDelta(delta);
        return;
      }
      if (side === 'coop') {
        void execTeleopIR({
          format: 'ymir-ir@1',
          name: 'live:coop_drag',
          replace: true,
          entry: 'drag',
          modes: {
            drag: {
              arms: [{ side: 'coop', frame: 'table', move: { delta }, profile: teleopProfile }],
              on: [{ when: { kind: 'reached' }, to: { done: true } }],
            },
          },
        }).catch(report);
        teleopDrag.startHit = hit;
        return;
      }
      const center: Vec3 = [anchor[0] + delta[0], anchor[1] + delta[1], anchor[2] + delta[2]];
      sendTeleop({
        type: 'move',
        side,
        center,
        motion: 'direct',
        profile: teleopProfile,
        stopOnSlip: teleopSlipStop,
      }).catch(report);
      return;
    }
    if (workspace === 'teleop' && e.buttons === 0 && current?.teleop && !operatorBlocked()) {
      const gizmo = view.pickTeleopGizmo(e.clientX, e.clientY);
      if (gizmo?.side !== teleopHoverGizmo?.side || gizmo?.kind !== teleopHoverGizmo?.kind) {
        teleopHoverGizmo = gizmo;
        view.setTeleopHighlight(gizmo, undefined);
      }
      if (gizmo) {
        view.setTeleopHover(undefined);
        setStageCursor(gizmo.kind === 'z' ? 'teleop-hover-z' : 'teleop-hover-xy');
        return;
      }
      setStageCursor(undefined);
      const surface = view.pickTeleopSurface(e.clientX, e.clientY, teleopHoverM);
      view.setTeleopHover(surface ? { ...surface, side: resolveClickSide(surface.point) } : undefined);
    }
  });
  const endTeleopDrag = (pointerId?: number) => {
    if (!teleopDrag) return;
    teleopDrag = undefined;
    view.setControlsEnabled(true);
    view.setTeleopHighlight(undefined, undefined);
    setStageCursor(undefined);
    if (pointerId !== undefined) {
      try {
        canvas.releasePointerCapture(pointerId);
      } catch {
        /* ignore */
      }
    }
  };
  canvas.addEventListener('pointerup', (e) => {
    if (sceneBuilder?.active) return;
    if (teleopDrag) {
      endTeleopDrag(e.pointerId);
      pressed = undefined;
      return;
    }
    const start = pressed;
    pressed = undefined;
    if (!start || start.button !== 0 || Math.hypot(e.clientX - start.x, e.clientY - start.y) > 4) return;
    if (workspace === 'teleop' && !e.altKey && current?.teleop) {
      if (operatorBlocked()) return;
      const surface = view.pickTeleopSurface(e.clientX, e.clientY, teleopHoverM);
      if (surface) {
        const side = resolveClickSide(surface.point);
        sendTeleop({
          type: 'move',
          side,
          center: surface.hover,
          motion: teleopMotion,
          profile: teleopProfile,
          until: teleopContactStop ? 'contact' : 'reached',
          stopOnSlip: teleopSlipStop,
        }).catch(report);
      }
      return;
    }
    pinned = view.pick(e.clientX, e.clientY);
    if (pinned !== undefined) {
      select('joint').selectedIndex = pinned;
      updateJoint(true);
    }
    placeChip();
  });
  canvas.addEventListener('pointercancel', (e) => endTeleopDrag(e.pointerId));
  canvas.addEventListener('pointerleave', () => {
    if (!teleopDrag) {
      teleopHoverGizmo = undefined;
      view.setTeleopHighlight(undefined, undefined);
      view.setTeleopHover(undefined);
      setStageCursor(undefined);
    }
  });
  canvas.addEventListener(
    'wheel',
    (e) => {
      if (workspace !== 'teleop' || !e.shiftKey || !current?.teleop || operatorBlocked()) return;
      e.preventDefault();
      e.stopImmediatePropagation();
      if (handRemote.staging) {
        handRemote.key(e.deltaY < 0 ? 'q' : 'e', false);
        return;
      }
      const dz = e.deltaY < 0 ? 0.01 : -0.01;
      sendTeleop({
        type: 'nudge',
        side: teleopSide,
        deltaM: [0, 0, dz],
        frame: teleopFrame,
        profile: teleopProfile,
        until: teleopContactStop ? 'contact' : 'reached',
        stopOnSlip: teleopSlipStop,
      }).catch(report);
    },
    { capture: true, passive: false },
  );
  // A narrow Teleop dock sits below the viewport. Keep both hands in the remaining orbit area.
  matchMedia('(max-width: 820px)').addEventListener('change', e => {
    if (e.matches && workspace === 'teleop') setSidebar(false, false);
  });
  new ResizeObserver(() => {
    if (workspace === 'teleop' && teleopCamera === 'iso') view.fit('tabletop', viewportInsets());
  }).observe(el('stage'));
  new ResizeObserver(() => current && !emptyReplay() && drawActivity(current)).observe(el('activity-canvas'));
  bind('apply', 'click', async () => {
    const target = el<HTMLInputElement>('target');
    if (!target.reportValidity() || !Number.isFinite(target.valueAsNumber)) return;
    await request({
      type: 'target',
      command: { tick: current.sample.tick, targets: { [select('joint').value]: target.valueAsNumber } },
    });
    populate();
    updateJoint(true);
  });
  bind('language', 'click', () => {
    lang = lang === 'en' ? 'zh' : 'en';
    localStorage.setItem('ymir-language', lang);
    localize();
  });
}
async function start() {
  handRemote = new TeleopRemote({
    t,
    report,
    options: () => ({
      profile: teleopProfile,
      frame: teleopFrame,
      contact: teleopContactStop,
      slip: teleopSlipStop,
      releaseLift: teleopReleaseLift,
    }),
    compile: (ir) => compileTeleopIR(ir),
    // A field also sends its value as it loses focus, which the lock makes it do.
    exec: async (ir) => {
      if (operatorBlocked()) return current;
      teleopUserPaused = false;
      return execTeleopIR(ir, undefined, true);
    },
    streamLive: (cmd) => {
      if (!operatorBlocked()) streamTeleopLive(cmd);
    },
    setApproach: (approach) => {
      if (operatorBlocked()) return;
      void sendTeleop({ type: 'orient', side: teleopSide, approach, profile: teleopProfile, stopOnSlip: teleopSlipStop }).catch(report);
    },
  });
  mountTeacherControls();
  localize();
  const sidebar = localStorage.getItem('ymir-sidebar');
  setSidebar(sidebar ? sidebar === 'open' : matchMedia('(min-width: 761px)').matches, false);
  setControlDock(controlDockOpen, false);
  el('app').inert = true;
  // The installation of the workcell profile the build was made for states how the workbench is dressed: the look
  // of the work surface and the housing of the Orbit view.
  const stated = await fetch('./workcell/installation.json');
  if (!stated.ok) throw new Error(`Unable to load workcell/installation.json (${stated.status})`);
  installation = readInstallation(await stated.json());
  applyInstallation(installation);
  mountHousingToggle();
  const { tableLook, housingMode } = workbenchFeatures(),
    housingAsset = installation.housing?.asset;
  // The work surface's maps are part of what the policy's cameras see, so the workbench does not open without them.
  // They are decoded before the first view exists: tick 0 of every view, capture and exposure already shows them.
  // The housing is decoration: it arrives before the first view too, but without it the workbench opens undressed.
  let housingError: unknown;
  const [ready, maps, housing] = await Promise.all([
    request({
      type: 'init',
      station: new URL(location.href).searchParams.get('station') ?? undefined,
      gloveGrip: new URL(location.href).searchParams.get('gloveGrip') ?? undefined,
    }),
    tableLook ? loadTableLook(tableLook) : undefined,
    housingMode !== 'off' && housingAsset
      ? loadHousing(housingAsset).catch((error) => void (housingError = error))
      : undefined,
  ]);
  look = maps;
  shell = housing ?? undefined;
  if (ready.type !== 'ready') throw new Error('Missing workcell');
  spec = ready.spec;
  listPresets(robotOf(spec));
  view = new WorkcellView(el<HTMLCanvasElement>('canvas'), ready.geometry, spec, look, shell);
  configureRenderer();
  view.inset = viewportInsets();
  view.setHeadInset(viewportInsets());
  select('joint').replaceChildren(...spec.joints.map((j) => option(j.name, j.name)));
  select('joint').value = 'left_joint2';
  const config = await fetch(workbenchFeatures().routePrefix + '/config')
    .then((r) => (r.ok ? r.json() : null))
    .catch(() => null);
  trustedOrigin = config?.origin ?? null;
  if (trustedOrigin) void refreshModels();
  await vlmStore.loadServerConfig();
  await restoreTasks();
  await load(presets[opening], undefined, opening);
  bindUI();
  view.onDraw = placeChip;
  setGhost(ghost);
  setHousing(housingShown, false);
  setSound(!sounds.muted);
  el('loading').hidden = true;
  el('app').inert = false;
  window.ymir = {
    // Automation names the model policy by any id its brand accepts, and a teacher's style itself.
    load: (input, seed, policy, horizonTicks, actions, style, endAfterSuccess) =>
      load(
        input,
        seed,
        undefined,
        policy === undefined
          ? 'actions'
          : isRemotePolicyId(policy)
            ? 'remote-policy'
            : (policy as Mode),
        horizonTicks,
        undefined,
        actions?.commands,
        undefined,
        style ?? (policy === 'teacher' ? 'baseline' : undefined),
        { endAfterSuccess },
      ),
    teleop: (action) => sendTeleop(action, false, true),
    compileIR: async (program) => {
      const reply = await request({ type: 'compileIR', program });
      if (reply.type !== 'compiled') throw new Error('Unexpected worker reply');
      return reply.result;
    },
    execIR: (program) => execTeleopIR(program, undefined, false),
    get physicsHz(){return spec.physicsHz},
    step: advance,
    state: () => (playing ? { ...activeFrame(), playing: true } : activeFrame()),
    host,
    recording,
    orbitCapture:(...args)=>view.orbitCapture(...args),
    renderPosesPng: (...args) => view.renderPosesPng(...args),
    capture: (mode, pose) => ({ tick: activeFrame().sample.tick, ...view.capture(mode, pose) }),
    sound: () => sounds.state(),
  };
  // Loading the first task clears the message, and automation takes one shown before window.ymir as a failed start.
  if (housingError) report(housingError);
}
start().catch((error) => {
  el('loading').hidden = true;
  el('app').inert = false;
  report(error);
});
