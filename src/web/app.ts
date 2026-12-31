import { createAgentUI } from './agent-ui';
import { el, save } from './dom';
import {
  emptyReplay as isEmptyReplay, initialMode, policyFor, resolvePolicy, sceneBuilderActive, scriptDebug,
  transition, type BuilderEvent, type PolicyChoice, type RunPolicy,
} from './mode-state';
import { createReplayUI } from './replay-ui';
import { createTaskPicker, teachable } from './task-picker-ui';
import { createTeleopUI } from './teleop-ui';
import { createWorkerClient } from './worker-client';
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
  type Workcell,
} from '../sim/contract';
import { primaryObject } from '../sim/rules';
import { robotOf, seedsOf, withTaskPrompt, type Task } from '../task/task';
import type {} from './automation';
import { control, externalAgentHolds, operatorBlocked, operatorMay } from './control-lock';
import { applyInstallation, workbenchFeatures } from './features';
import { resultMetric, wording } from './goals';
import { locales, type Key } from './locale';
import { KeySounds } from './sound';
import type { Frame, Reply, Session, WorkspaceMode } from './protocol';
import { createViewportUI, viewportInsets } from './viewport-ui';
import { loadHousing, type Shell } from './robot-housing';
import { loadTableLook, type TableLook } from '../render/studio';
import { WorkcellView, type ViewMode } from './view';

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
let opening: string;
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
let presetId: string;
let evalPresetId: string;
const manualPresets: Partial<Record<'teleop' | 'agent', string>> = {};
const promptDrafts = new Map<string, string>();
let modes = initialMode;
const emptyReplay = () => isEmptyReplay(modes);
const runPolicy = (source: 'task' | 'sceneFile' | 'builder' = 'task') =>
  policyFor(modes, source, workbenchFeatures().teacher);

function changeBuilder(event: BuilderEvent) {
  const next = transition(modes, event);
  if (next === modes) return false;
  modes = next;
  return true;
}
let evaluation: Session | undefined;
let agentUI: ReturnType<typeof createAgentUI> | undefined;
let controlDockOpen = localStorage.getItem('ymir-control-dock') !== 'closed';

const vlmStore = new VlmSettingsStore();
let settingsModal: SettingsModal | undefined;

let sceneBuilder: SceneBuilderUI | undefined;
let promptRewriter: PromptRewriterUI | undefined;
let policyOrchestrator: RemotePolicyOrchestratorUI | undefined;
let orchestratorUntilTick = 0;

// The name a policy shows under: the brand's for the model policy, and the locale's for the others.
const policyName = (policy: PolicyProfile) => (isRemotePolicy(policy) ? workbenchFeatures().policyLabel : t(policy.id as Key));

// The policy a button of the policy row chooses: the task's teacher, or the model policy.
const choiceOf = (button: HTMLElement): 'teacher' | 'remote-policy' => (button.dataset.value === 'teacher' ? 'teacher' : 'remote-policy');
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
const viewportUI = createViewportUI(() => view, t);
// Keys sound as they go down until the evaluator mutes them in this browser.
const sounds = new KeySounds(localStorage.getItem('ymir-sound') === 'off');
// The joint whose gauge follows its link in the viewport.
let pinned: number | undefined;

function report(error: unknown) {
  el('message').hidden = false;
  el('message').textContent = `${t('error')} · ${error instanceof Error ? error.message : String(error)}`;
}

const client = createWorkerClient({
  onReply,
  report,
  onSetupSettled() {
    populate();
    if (current) showFrame(current);
  },
});
const { request, changeSetup } = client;
const taskPicker = createTaskPicker({
  words, bind, request, report, setupLocked, chooseTask, removeTask,
  get presetId() { return presetId; },
  get evaluation() { return evaluation; },
  canBrowse: () => modes.workspaceMode !== 'replay' && !evaluationLocked(),
});
const { taskTitle, taskInput, taskKey, remember, pickerOpen, openTaskPicker, closeTaskPicker } = taskPicker;

const teleopUI = createTeleopUI({
  bind, t, report, request, setMode, showFrame,
  get workspace() { return modes.workspaceMode; },
  get current() { return current; },
  get view() { return view; },
  get mode() { return mode; },
  get session() { return session; },
  get playing() { return playing; },
  get builderActive() { return sceneBuilderActive(modes); },
  pin(index) {
    pinned = index;
    if (pinned !== undefined) {
      select('joint').selectedIndex = pinned;
      updateJoint(true);
    }
    placeChip();
  },
});
const { sendTeleop, execTeleopIR } = teleopUI;

const playback = createReplayUI({
  request, bind, report, t, seconds, emptyReplay, importFiles,
  get session() { return session; },
  get current() { return current; },
  get trace() { return remote?.trace; },
  get hasTimeline() { return Boolean(policyOrchestrator?.hasTimeline); },
  get physicsHz() { return spec.physicsHz; },
  async play() {
    await client.setupChange;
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
    if (modes.workspaceMode === 'teleop') teleopUI.paused = current.playing;
    await request({ type: current.playing ? 'pause' : 'play' });
  },
  async step() {
    await client.setupChange;
    if (!emptyReplay() && !setupProblem()) await advance(1);
  },
  async reset() {
    await client.setupChange;
    if (!emptyReplay()) await reset();
  },
});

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
function onReply(reply: Reply, unsolicited: boolean) {
  if (reply.type === 'progress') return showDownload(reply.loaded, reply.total);
  if (unsolicited && reply.type === 'ready') {
    view.dispose();
    spec = reply.spec;
    view = new WorkcellView(el<HTMLCanvasElement>('canvas'), reply.geometry, spec, look, shell);
    viewportUI.configureRenderer();
    view.inset = viewportInsets();
    view.setHeadInset(viewportInsets());
    view.onDraw = placeChip;
    viewportUI.applyPreferences();
    view.setMode(mode);
  }
  if (reply.type === 'frame') showFrame(reply.frame);
  if (reply.type === 'session') {
    view.spec = spec = reply.spec;
    if (reply.scene) view.setScene(reply.scene);
    session = reply.session;
    const slot = reply.workspace ?? (session.replay ? 'replay' : session.policy.id === 'teleop' ? 'teleop' : 'evaluation');
    if (slot === 'replay') sceneBuilder?.close(false);
    modes = transition(modes, { type: 'session', workspace: slot, policyId: session.policy.id });
    if (slot === 'teleop') teleopUI.reset();
    else teleopUI.previewDraft();
    if (slot === 'evaluation') evaluation = session;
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
}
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

function setSidebar(open: boolean, store = true) {
  el('sidebar').hidden = !open;
  el('sidebar-open').hidden = open;
  if (open) {
    taskPicker.revealSelectedTask();
    fitPrompt();
  }
  view?.setHeadInset(viewportInsets());
  if (modes.workspaceMode === 'teleop' && teleopUI.camera === 'iso') view.fit('tabletop', viewportInsets());
  if (store) localStorage.setItem('ymir-sidebar', open ? 'open' : 'closed');
}

function activeFrame() {
  if (emptyReplay()) throw new Error(t('emptyReplay'));
  return current;
}
function evaluationLocked() {
  const finished = Boolean(current?.done || (liveRemotePolicy() && policyOrchestrator?.isCompleted));
  return (
    modes.workspaceMode === 'evaluation' &&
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
  if (modes.workspaceMode !== 'evaluation') return;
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
  if (open && modes.workspaceMode === 'agent') agentUI?.focus();
  if (modes.workspaceMode === 'teleop' && teleopUI.camera === 'iso') view?.fit('tabletop', viewportInsets());
}
function syncControlOpenChip() {
  const labelKey: Record<WorkspaceMode, Key> = {
    evaluation: 'evaluation',
    teleop: 'teleopMode',
    agent: 'agentMode',
    replay: 'replayMode',
  };
  el('control-open-label').textContent = t(labelKey[modes.workspaceMode]);
  el('control-open-dot').hidden = modes.workspaceMode !== 'agent';
}
function populate() {
  if (!session) return;
  const installation = ` · ${spec.station.id} / ${Math.round(spec.station.mountHeightM * 1000)} mm`;
  el('engine').textContent = `MuJoCo ${spec.engine} / ${spec.physicsHz} Hz${installation}`;
  const replay = modes.workspaceMode === 'replay',
    teleop = modes.workspaceMode === 'teleop',
    agent = modes.workspaceMode === 'agent',
    empty = emptyReplay();
  el('control-dock').dataset.mode = modes.workspaceMode;
  view?.setHeadInset(viewportInsets());
  syncControlOpenChip();
  el('eval-mode').setAttribute('aria-pressed', String(modes.workspaceMode === 'evaluation'));
  el('teleop-mode').setAttribute('aria-pressed', String(teleop));
  el('agent-mode').setAttribute('aria-pressed', String(agent));
  el('replay-mode').setAttribute('aria-pressed', String(replay));
  el('task-pane').classList.toggle('replay-dim', replay);
  el('task-pane').inert = replay;
  if (replay) promptRewriter?.reset();
  el('eval-tools').hidden = modes.workspaceMode !== 'evaluation';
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
  else {
    taskPicker.renderTasks();
    promptRewriter?.setDisabled(setupLocked());
  }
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
    ? playback.name || task.id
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
  const debug = scriptDebug(modes);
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
  if (replay) playback.showRecording(session, policyName(policy));
  else {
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

function placeChip() {
  teleopUI.placeTeleopTags();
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
function showFrame(frame: Frame) {
  current = frame;
  if (emptyReplay()) return;
  view.apply(frame);
  teleopUI.updateTeleopUI(frame);
  if (modes.workspaceMode === 'agent') {
    agentUI?.panel.onFrame(frame);
    el<HTMLButtonElement>('agent-export').disabled = frame.sample.tick < 1;
  }
  sounds.frame(frame.sample.tick, frame.sample.objectJoints);
  playback.drawActivity(frame);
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
  playback.showTimeline(frame, running, finished);
  el<HTMLButtonElement>('play').disabled =
    blocked || !!problem || (live && (failed || (Boolean(operating) && !playing)));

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
  el<HTMLButtonElement>('task-prev').disabled = locked || taskPicker.count <= 1;
  el<HTMLButtonElement>('task-next').disabled = locked || taskPicker.count <= 1;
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
  el('phase-row').hidden = !frame.phase || modes.workspaceMode === 'teleop' || modes.workspaceMode === 'agent';
  if (frame.phase) el('phase').textContent = t(`phase_${frame.phase}`);
  el<HTMLInputElement>('target').disabled = el<HTMLButtonElement>('apply').disabled =
    blocked || running || frame.done || session.replay || !scriptDebug(modes);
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
function setMode(v: ViewMode) {
  mode = v;
  teleopUI.setCamera(v);
  view?.setMode(v);
  el('orbit').setAttribute('aria-pressed', String(v === 'orbit'));
  el('head').setAttribute('aria-pressed', String(v === 'head'));
  el('fit').hidden = el('render-choice').hidden = v === 'head';
  viewportUI.rendererStatus();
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
  if (blocked && !shownBlocked) agentUI?.resetModel();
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
    served = agentUI?.panel.mcpServed === true;
  el('control-banner').hidden = state === 'free';
  el('control-banner-text').textContent = line;
  el('control-take-over').hidden = !blocked;
  el('control-hand-back').hidden = !held;
  const chip = el('control-chip');
  chip.hidden = blocked || !served || !agentUI!.panel.online;
  chip.textContent = line;
  chip.setAttribute('aria-pressed', String(held));
  el('agent-external').hidden = !served;
  el('agent-mcp-url').textContent = new URL('/mcp', location.href).href;
  el('agent-skill-url').textContent = new URL('/agent/skill.md', location.origin).href;
  el('agent-external-status').textContent = agentUI?.panel.online ? line : '';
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
  renderControl();
  agentUI?.localize();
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
  policy: RunPolicy = 'remote-policy',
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
  if (isObject(input) && !replay)
    policy = resolvePolicy(policy, {
      modelled: spec.station.controller !== undefined,
      judged: isObject(input.success),
      teachable: teachable(input),
    });
  if (policy === 'teacher' && workbenchFeatures().teacher) style ??= teacherStyle;
  const loadWorkspace: WorkspaceMode | undefined = replay
    ? 'replay'
    : (targetWorkspace ?? (modes.workspaceMode === 'agent' && policy === 'teleop' ? 'agent' : undefined));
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
  if (reply.session.replay) playback.name = fileName || reply.session.task.id;
  else {
    presetId = source ?? 'custom';
    if (policy === 'teleop') manualPresets[loadWorkspace === 'agent' ? 'agent' : 'teleop'] = presetId;
    else evalPresetId = presetId;
    if (source !== undefined && source !== 'custom') taskPicker.noteRecentTask(presetId);
    if (source === undefined || fileName !== undefined) promptDrafts.delete(presetId);
    if (policy === 'teleop') teleopUI.paused = false;
  }
  orchestratorUntilTick = 0;
  policyOrchestrator?.reset();
  populate();
  if (!client.setupChange) showFrame(current);
  updateJoint(true);
  if (modes.workspaceMode === 'agent') {
    agentUI?.panel.resetTimeline();
    agentUI?.panel.syncConfig();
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
  return modes.workspaceMode === 'evaluation' && isRemotePolicy(session.policy);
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
  teleopUI.paused = false;
  await request({ type: 'reset' });
  if (failure) report(failure);
  else el('message').hidden = true;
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

async function applyPrompt() {
  if (modes.workspaceMode !== 'evaluation' || evaluationLocked()) return;
  const task = withTaskPrompt(session.task, promptDrafts.get(presetId));
  if (task !== session.task)
    await changeSetup(() => load(task, session.seed, presetId, runPolicy(), session.horizonTicks, undefined, session.actions));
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
    if (next === modes.workspaceMode) return;
    const destination = transition(modes, { type: 'workspace', workspace: next, locked: evaluationLocked() });
    if (destination === modes) throw new Error(t('resetToChange'));
    const prevMode = modes.workspaceMode;
    const previous = prevMode === 'replay' ? undefined : session;
    const desiredKey = previous ? presetId : undefined;
    if (prevMode === 'agent') agentUI?.panel.deactivate();
    const reply = await request({ type: 'workspace', mode: next });
    if (reply.type === 'empty') {
      if (next === 'replay') sceneBuilder?.close(false);
      modes = destination;
      if (next === 'replay') populate();
    }
    if (next === 'teleop' || next === 'agent') {
      const saved = reply.type === 'session' ? reply.session : undefined;
      const savedKey = manualPresets[next];
      if (matchMedia('(max-width: 1120px)').matches) setSidebar(false, false);
      if (!controlDockOpen) setControlDock(true, false);
      if (reply.type === 'empty') {
        const seed = previous?.seed ?? evaluation?.seed;
        const input =
          (desiredKey && desiredKey !== 'custom' ? taskInput(desiredKey) : undefined) ??
          previous?.task ??
          evaluation?.task ??
          taskInput(opening);
        await load(input, seed, desiredKey ?? evalPresetId, 'teleop', undefined, undefined, undefined, next);
      } else if (previous && saved && (savedKey !== desiredKey || !sameTaskSelection(saved, previous))) {
        const input = (desiredKey && desiredKey !== 'custom' ? taskInput(desiredKey) : undefined) ?? previous.task;
        await load(input, previous.seed, desiredKey ?? evalPresetId, 'teleop', undefined, undefined, undefined, next);
      } else {
        presetId = savedKey ?? evalPresetId;
      }
      if (next === 'teleop') {
        requestAnimationFrame(() => {
          if (mode === 'orbit' && teleopUI.camera !== 'head') view.setCameraPreset(teleopUI.camera);
        });
      } else {
        await agentUI?.panel.activate();
        void vlmStore.ensureModels();
      }
    } else if (next === 'evaluation') {
      if (previous && (!evaluation || evalPresetId !== desiredKey || !sameTaskSelection(evaluation, previous))) {
        const input = (desiredKey && desiredKey !== 'custom' ? taskInput(desiredKey) : undefined) ?? previous.task;
        await load(input, previous.seed, desiredKey ?? evalPresetId, 'remote-policy', undefined, undefined, undefined, 'evaluation');
      } else {
        presetId = evalPresetId;
      }
    }
    el('message').hidden = true;
    if (!emptyReplay()) updateJoint(true);
  });
}
function setPolicy(event: PolicyChoice) {
  return changeSetup(async () => {
    const next = transition(modes, { ...event, locked: setupLocked() });
    if (next === modes) return;
    // Only the worker's successful session reply commits the new policy.
    await load(session.task, session.seed, presetId, next.policy, session.horizonTicks, undefined, session.actions);
  });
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
    return load(input, seeds.includes(session.seed) ? session.seed : undefined, key, runPolicy());
  });
}
async function removeTask(key: string) {
  if (evaluationLocked()) throw new Error(t('resetToChange'));
  promptDrafts.delete(key);
  taskPicker.forget(key);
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
    const target = modes.workspaceMode === 'agent' ? 'agent' : undefined;
    await load(input, undefined, key, runPolicy(sceneOnly ? 'sceneFile' : 'task'), undefined, file.name, undefined, target);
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
      const target = modes.workspaceMode === 'agent' ? 'agent' : undefined;
      await load(first.input, undefined, first.key, runPolicy(first.sceneOnly ? 'sceneFile' : 'task'), undefined, first.name, undefined, target);
      taskPicker.refreshPicker();
    }
    if (firstError) report(firstError);
  });
}
function bindUI() {
  settingsModal = new SettingsModal({
    store: vlmStore,
    t,
    getGatewayOrigin: () => trustedOrigin,
  });
  settingsModal.localize();
  agentUI = createAgentUI({
    t, bind, vlmStore,
    isActive: () => modes.workspaceMode === 'agent',
    hooks: {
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
      onControl: renderControl,
      takeForAgent: async (accept) => {
        if (evaluationLocked()) throw new Error('an evaluation is in progress');
        if (sceneBuilder?.active) throw new Error('the Scene Builder is open');
        accept();
        await switchWorkspace('agent');
      },
    },
  });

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
      agentUI?.refreshContext();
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
    isLocked: () => setupLocked() || modes.workspaceMode === 'replay',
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
  const thumbnailRenderer = new ObjectThumbnailRenderer(async (names) => {
    const reply = await request({ type: 'previewObjects', names });
    return reply.type === 'objectPreviews' ? reply.previews : [];
  });
  const loadBuiltScene = async (task: Task, save: boolean) => {
    requireOperator();
    if (modes.workspaceMode === 'replay') return;
    const key = save ? taskKey(task) : 'custom';
    await load(task, 0, key, runPolicy('builder'), task.horizonTicks, undefined, undefined, modes.workspaceMode);
    // Only a task that loads joins the list and the browser's storage.
    if (save) {
      remember(key, task);
      populate();
    }
  };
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
    onApplyLiveScene: (task) => loadBuiltScene(task, false),
    onSaveTask: (task) => loadBuiltScene(task, true),
    onRewritePrompt: async (onStatus) => {
      await promptRewriter?.trigger(onStatus);
    },
    onClose: () => {
      populate();
    },
    isLocked: operatorBlocked,
    setupLocked,
    builderPhase: () => modes.builder,
    changeBuilder,
  });
  bind('scene-builder-open', 'click', () => {
    if (!session) return;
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
      if (modes.workspaceMode !== 'replay' && !setupLocked()) {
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
      if (modes.workspaceMode === 'teleop' && current?.teleop && operatorMay('teleop-stop')) {
        sendTeleop({ type: 'stop', side: 'both' }, false).catch(report);
        return;
      }
      if (pinned !== undefined) {
        pinned = undefined;
        placeChip();
      } else if (!el('inspector').hidden) togglePanel(false);
      return;
    }
    teleopUI.keydown(e, editingField(e.target));
  });
  playback.bindEvents();
  taskPicker.bindEvents();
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
      load(session.task, seed, presetId, runPolicy(), session.horizonTicks, undefined, session.actions)
    ).catch(report);
  });
  bind('script-debug', 'change', () =>
    setPolicy({ type: 'scriptDebug', enabled: el<HTMLInputElement>('script-debug').checked })
  );
  bind('script-mode', 'click', () => setPolicy({ type: 'scriptDebug', enabled: false }));
  // The policy that runs the evaluation, and the style of the teacher's runs.
  el('policy').addEventListener('click', (event) => {
    const button = (event.target as Element).closest('button');
    if (!button || setupLocked()) return;
    setPolicy({
      type: 'selectPolicy', policy: choiceOf(button),
      teacherAvailable: workbenchFeatures().teacher && teachable(session.task),
    }).catch(report);
  });
  document.getElementById('teacher-style')?.addEventListener('click', (event) => {
    const value = (event.target as Element).closest('button')?.dataset.style;
    const chosen = teacherStyles.find((style) => style === value);
    if (!chosen || chosen === teacherStyle || setupLocked()) return;
    teacherStyle = chosen;
    localStorage.setItem('ymir-teacher-style', chosen);
    if (runPolicy() === 'teacher')
      changeSetup(() => load(session.task, session.seed, presetId, 'teacher', session.horizonTicks)).catch(report);
  });
  bind('task-prompt', 'input', () => {
    promptDrafts.set(presetId, promptField().value);
    fitPrompt();
    showFrame(current);
    if (modes.workspaceMode === 'agent') agentUI?.panel.syncConfig();
  });
  bind('model', 'change', () => {
    localStorage.setItem('ymir-model', modelField().value);
    showFrame(current);
  });
  bind('model-refresh', 'click', refreshModels);
  bind('stop-on-success', 'change', () => {
    if (modes.workspaceMode !== 'evaluation' || setupLocked() || !session.goal) return;
    localStorage.setItem('ymir.stopOnSuccess', String(stopField().checked));
    return changeSetup(() =>
      load(session.task, session.seed, presetId, runPolicy(), session.horizonTicks, undefined, session.actions)
    );
  });
  bind('time-limit', 'input', () => showFrame(current));
  bind('time-limit', 'change', () => {
    if (!limitField().validity.valid) return;
    const ticks = ticksFromSeconds(limitField().valueAsNumber, spec.physicsHz);
    return changeSetup(async () => {
      if (ticks !== session.horizonTicks)
        await load(session.task, session.seed, presetId, runPolicy(), ticks, undefined, session.actions);
    });
  });
  window.addEventListener('pagehide', () => {
    void remote?.cancel().catch(() => {});
  });

  bind('control-close', 'click', () => {
    setControlDock(false);
    el('control-open').focus();
  });
  bind('control-open', 'click', () => {
    setControlDock(true);
    el('control-close').focus();
  });

  bind('capture', 'click', () => {
    save(view.snapshot(), `${session.task.id}-${session.seed}-${mode}-${current.sample.tick}.png`);
  });
  viewportUI.bindEvents(bind);
  bind('orbit', 'click', () => setMode('orbit'));
  bind('head', 'click', () => setMode('head'));
  bind('joint', 'change', () => {
    if (pinned !== undefined) pinned = select('joint').selectedIndex;
    updateJoint(true);
    placeChip();
  });
  bind('sound', 'click', () => setSound(sounds.muted));
  // Audio may start only after a gesture on the page.
  for (const type of ['pointerdown', 'keydown'] as const)
    addEventListener(type, (event) => event.isTrusted && sounds.start(), { capture: true });
  teleopUI.bindEvents();
  // A narrow Teleop dock sits below the viewport. Keep both hands in the remaining orbit area.
  matchMedia('(max-width: 820px)').addEventListener('change', e => {
    if (e.matches && modes.workspaceMode === 'teleop') setSidebar(false, false);
  });
  new ResizeObserver(() => {
    if (modes.workspaceMode === 'teleop' && teleopUI.camera === 'iso') view.fit('tabletop', viewportInsets());
  }).observe(el('stage'));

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
  viewportUI.mountHousingToggle();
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
  opening = presetId = evalPresetId = taskPicker.listPresets(robotOf(spec));
  view = new WorkcellView(el<HTMLCanvasElement>('canvas'), ready.geometry, spec, look, shell);
  viewportUI.configureRenderer();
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
  await taskPicker.restoreTasks(robotOf(spec), isRecording);
  await load(taskInput(opening), undefined, opening);
  bindUI();
  view.onDraw = placeChip;
  viewportUI.applyPreferences(true);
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
            : (policy as RunPolicy),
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
    recording: playback.recording,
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
