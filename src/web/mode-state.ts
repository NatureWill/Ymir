import type { WorkspaceMode } from './protocol';

export type EvaluationPolicy = 'remote-policy' | 'teacher' | 'actions';
export type RunPolicy = EvaluationPolicy | 'teleop';
export type BuilderPhase = 'closed' | 'editing' | 'composing' | 'saving';

export interface ModeState {
  readonly workspaceMode: WorkspaceMode;
  // Replay and the two manual workspaces leave the evaluation's policy intact.
  readonly policy: EvaluationPolicy;
  readonly hasRecording: boolean;
  readonly builder: BuilderPhase;
}

export const initialMode: ModeState = {
  workspaceMode: 'evaluation',
  policy: 'remote-policy',
  hasRecording: false,
  builder: 'closed',
};

export type BuilderEvent =
  | { type: 'openBuilder'; locked: boolean }
  | { type: 'closeBuilder' }
  | { type: 'save'; objects: number; locked: boolean }
  | { type: 'saveFailed' }
  | { type: 'compose'; locked: boolean }
  | { type: 'composeEnded' };

export type PolicyChoice =
  | { type: 'selectPolicy'; policy: 'teacher' | 'remote-policy'; teacherAvailable: boolean }
  | { type: 'scriptDebug'; enabled: boolean };

type ModeEvent =
  | BuilderEvent
  | (PolicyChoice & { locked: boolean })
  | { type: 'workspace'; workspace: WorkspaceMode; locked: boolean }
  | { type: 'session'; workspace: WorkspaceMode; policyId: string };

export const scriptDebug = (state: ModeState) => state.workspaceMode === 'evaluation' && state.policy === 'actions';
export const sceneBuilderActive = (state: ModeState) => state.builder !== 'closed';
export const emptyReplay = (state: ModeState) => state.workspaceMode === 'replay' && !state.hasRecording;

export const canSave = (phase: BuilderPhase, objects: number) =>
  objects > 0 && (phase === 'editing' || phase === 'composing');

// The same button starts and stops composition. Stopping never requires a prompt or model.
export function composeAction(phase: BuilderPhase, input: {
  locked: boolean;
  instruction: string;
  picked: number;
  configured: boolean;
}) {
  if (input.locked || phase === 'closed' || phase === 'saving') return 'ignore';
  if (phase === 'composing') return 'stop';
  if (!input.instruction.trim() && !input.picked) return 'focusPrompt';
  return input.configured ? 'start' : 'settings';
}

// A refused or redundant event leaves the state unchanged. A session is authoritative, including
// loads initiated by automation and recordings with a policy unavailable in the operator's UI.
export function transition(state: ModeState, event: ModeEvent): ModeState {
  switch (event.type) {
    case 'workspace':
      if (event.locked || event.workspace === state.workspaceMode) return state;
      return {
        ...state,
        workspaceMode: event.workspace,
        builder: event.workspace === 'replay' ? 'closed' : state.builder,
      };
    case 'session': {
      const next = transition(state, { type: 'workspace', workspace: event.workspace, locked: false });
      if (event.workspace === 'replay') return { ...next, hasRecording: true };
      if (event.workspace !== 'evaluation') return next;
      const id = event.policyId;
      return { ...next, policy: id === 'hold' || id === 'actions' ? 'actions' : id === 'teacher' ? id : 'remote-policy' };
    }
    case 'selectPolicy':
      if (event.locked || state.workspaceMode !== 'evaluation' || scriptDebug(state) || state.policy === event.policy)
        return state;
      if (event.policy === 'teacher' && !event.teacherAvailable) return state;
      return { ...state, policy: event.policy };
    case 'scriptDebug':
      if (event.locked || state.workspaceMode !== 'evaluation' || event.enabled === scriptDebug(state)) return state;
      return { ...state, policy: event.enabled ? 'actions' : 'remote-policy' };
    case 'openBuilder':
      if (event.locked || state.workspaceMode === 'replay' || sceneBuilderActive(state)) return state;
      return { ...state, builder: 'editing' };
    case 'closeBuilder':
      return sceneBuilderActive(state) ? { ...state, builder: 'closed' } : state;
    case 'compose':
      return !event.locked && state.builder === 'editing' ? { ...state, builder: 'composing' } : state;
    case 'composeEnded':
      return state.builder === 'composing' ? { ...state, builder: 'editing' } : state;
    case 'save':
      // Save may interrupt compose. Its eventual completion must not unlock another save.
      if (event.locked || !canSave(state.builder, event.objects)) return state;
      return { ...state, builder: 'saving' };
    case 'saveFailed':
      return state.builder === 'saving' ? { ...state, builder: 'editing' } : state;
  }
}

// A bare scene file opens with the robot holding still. Builder edits and saves keep Script debug
// only if it was already selected. A teacher supplied by automation need not be offered in the UI.
export function policyFor(state: ModeState, source: 'task' | 'sceneFile' | 'builder', teachers: boolean): RunPolicy {
  if (state.workspaceMode === 'teleop' || state.workspaceMode === 'agent') return 'teleop';
  if (source === 'sceneFile') return 'actions';
  if (source === 'builder') return scriptDebug(state) ? 'actions' : 'remote-policy';
  return state.policy === 'teacher' && !teachers ? 'remote-policy' : state.policy;
}

export function resolvePolicy(
  requested: RunPolicy,
  task: { modelled: boolean; judged: boolean; teachable: boolean },
): RunPolicy {
  const { modelled, judged, teachable } = task;
  if (requested === 'teacher' && !(judged && teachable)) return judged && modelled ? 'remote-policy' : 'actions';
  return requested === 'remote-policy' && !modelled ? 'actions' : requested;
}
