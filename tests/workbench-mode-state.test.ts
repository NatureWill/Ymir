import { describe, expect, test } from 'bun:test';
import {
  composeAction,
  emptyReplay,
  initialMode,
  policyFor,
  resolvePolicy,
  sceneBuilderActive,
  scriptDebug,
  transition,
  type ModeState,
} from '../src/web/mode-state';
import type { WorkspaceMode } from '../src/web/protocol';

const start = Object.freeze({ ...initialMode });
const workspaces: WorkspaceMode[] = ['evaluation', 'teleop', 'agent', 'replay'];
const switchTo = (state: ModeState, workspace: WorkspaceMode) =>
  transition(state, { type: 'workspace', workspace, locked: false });
const session = (state: ModeState, workspace: WorkspaceMode, policyId: string) =>
  transition(state, { type: 'session', workspace, policyId });
const teacher = { type: 'selectPolicy', policy: 'teacher', teacherAvailable: true, locked: false } as const;
const model = { ...teacher, policy: 'remote-policy', teacherAvailable: false } as const;
const debug = { type: 'scriptDebug', enabled: true, locked: false } as const;
const exit = { ...debug, enabled: false };
const open = { type: 'openBuilder', locked: false } as const;
const close = { type: 'closeBuilder' } as const;
const compose = { type: 'compose', locked: false } as const;
const ended = { type: 'composeEnded' } as const;
const save = { type: 'save', objects: 1, locked: false } as const;
const failed = { type: 'saveFailed' } as const;

describe('Evaluation', () => {
  test('the operator can select an available teacher and switch back to the model', () => {
    expect(start.workspaceMode).toBe('evaluation');
    expect(start.policy).toBe('remote-policy');
    expect(scriptDebug(start)).toBe(false);
    expect(transition(start, model)).toBe(start);
    expect(transition(start, { ...teacher, teacherAvailable: false })).toBe(start);
    const teaching = transition(start, teacher);
    expect(teaching.policy).toBe('teacher');
    expect(transition(teaching, teacher)).toBe(teaching);
    expect(policyFor(teaching, 'task', true)).toBe('teacher');
    expect(transition(teaching, model)).toEqual(start);
  });

  test('automation can run a hidden teacher without selecting it for the next task', () => {
    const automated = session(start, 'evaluation', 'teacher');
    expect(automated.policy).toBe('teacher');
    expect(policyFor(automated, 'task', false)).toBe('remote-policy');
    expect(scriptDebug(automated)).toBe(false);
  });

  test('entering Script debug suppresses policy choices and leaving selects the model', () => {
    for (const previous of [start, transition(start, teacher)]) {
      const editing = transition(previous, debug);
      expect(scriptDebug(editing)).toBe(true);
      expect(policyFor(editing, 'task', true)).toBe('actions');
      expect(transition(editing, debug)).toBe(editing);
      expect(transition(editing, teacher)).toBe(editing);
      expect(transition(editing, model)).toBe(editing);
      expect(transition(editing, exit)).toEqual(start);
      expect(transition(previous, exit)).toBe(previous);
    }
  });

  test('hold and loaded joint targets both enter Script debug', () => {
    for (const id of ['hold', 'actions']) {
      const editing = session(start, 'evaluation', id);
      expect(scriptDebug(editing)).toBe(true);
      expect(session(editing, 'evaluation', 'remote-policy')).toEqual(start);
    }
    expect(policyFor(start, 'sceneFile', true)).toBe('actions');
    expect(policyFor(start, 'task', true)).toBe('remote-policy');
  });

  test('lock prevents an operator from changing the policy or entering or leaving debug', () => {
    for (const choice of [teacher, debug, open]) expect(transition(start, { ...choice, locked: true })).toBe(start);
    const editing = transition(start, debug);
    expect(transition(editing, { ...exit, locked: true })).toBe(editing);
    const teaching = transition(start, teacher);
    expect(transition(teaching, { ...model, locked: true })).toBe(teaching);
  });

  test('load fallback respects the station controller, success rule and registered teacher', () => {
    const task = { modelled: true, judged: true, teachable: true };
    expect(resolvePolicy('teacher', task)).toBe('teacher');
    expect(resolvePolicy('teacher', { ...task, modelled: false })).toBe('teacher');
    expect(resolvePolicy('teacher', { ...task, teachable: false })).toBe('remote-policy');
    expect(resolvePolicy('teacher', { ...task, judged: false })).toBe('actions');
    expect(resolvePolicy('teacher', { ...task, teachable: false, modelled: false })).toBe('actions');
    expect(resolvePolicy('remote-policy', { ...task, modelled: false })).toBe('actions');
    for (const policy of ['actions', 'teleop'] as const) expect(resolvePolicy(policy, task)).toBe(policy);
  });
});

describe('workspaces and recordings', () => {
  test('all workspace pairs are reachable when unlocked and refused while locked', () => {
    for (const from of workspaces) {
      const previous = switchTo(start, from);
      for (const to of workspaces) {
        expect(switchTo(previous, to).workspaceMode).toBe(to);
        expect(transition(previous, { type: 'workspace', workspace: to, locked: true })).toBe(previous);
      }
      expect(switchTo(previous, from)).toBe(previous);
    }
  });

  test('empty replay, loading a recording and returning to it preserve the evaluation', () => {
    for (const prior of [start, transition(start, debug), transition(start, teacher)]) {
      const empty = switchTo(prior, 'replay');
      expect(emptyReplay(empty)).toBe(true);
      expect(scriptDebug(empty)).toBe(false);
      expect(switchTo(empty, 'evaluation')).toEqual(prior);
      for (const id of ['teacher', 'actions', 'teleop', 'remote-policy']) {
        const replay = session(empty, 'replay', id);
        expect(emptyReplay(replay)).toBe(false);
        expect(scriptDebug(replay)).toBe(false);
        const restored = switchTo(replay, 'evaluation');
        expect(restored).toEqual({ ...prior, hasRecording: true });
        expect(emptyReplay(switchTo(restored, 'replay'))).toBe(false);
      }
    }
  });

  test('only Evaluation accepts policy choices or Script debug', () => {
    for (const workspace of ['teleop', 'agent', 'replay'] as const) {
      const state = switchTo(start, workspace);
      for (const event of [debug, teacher, model]) expect(transition(state, event)).toBe(state);
    }
  });

  test('manual workspaces keep the teleop driver for task imports, scene files and builder saves', () => {
    for (const workspace of ['teleop', 'agent'] as const) {
      const manual = session(transition(start, debug), workspace, 'teleop');
      expect(scriptDebug(manual)).toBe(false);
      const editing = transition(manual, open);
      expect(sceneBuilderActive(editing)).toBe(true);
      for (const source of ['task', 'builder', 'sceneFile'] as const)
        expect(policyFor(editing, source, true)).toBe('teleop');
      expect(scriptDebug(switchTo(manual, 'evaluation'))).toBe(true);
    }
  });
});

describe('Scene Builder', () => {
  test('composition needs an instruction or picked assets and a configured model, but stopping does not', () => {
    const empty = { locked: false, instruction: '  ', picked: 0, configured: false };
    const ready = { ...empty, instruction: 'Arrange the blocks', configured: true };
    expect(composeAction('editing', empty)).toBe('focusPrompt');
    expect(composeAction('editing', { ...empty, picked: 1 })).toBe('settings');
    expect(composeAction('editing', { ...ready, configured: false })).toBe('settings');
    expect(composeAction('editing', { ...empty, configured: true, picked: 1 })).toBe('start');
    expect(composeAction('editing', ready)).toBe('start');
    expect(composeAction('editing', { ...ready, locked: true })).toBe('ignore');
    expect(composeAction('composing', empty)).toBe('stop');
    expect(composeAction('closed', ready)).toBe('ignore');
    expect(composeAction('saving', ready)).toBe('ignore');
  });

  test('live edits and saves without a success rule use the model unless debugging', () => {
    const custom = { modelled: true, judged: false, teachable: false };
    for (const prior of [start, transition(start, teacher), transition(start, debug)]) {
      const expected = scriptDebug(prior) ? 'actions' : 'remote-policy';
      let state = transition(prior, open);
      for (const phase of ['editing', 'saving'] as const) {
        if (phase === 'saving') state = transition(state, save);
        const policy = resolvePolicy(policyFor(state, 'builder', true), custom);
        expect(policy).toBe(expected);
        state = session(state, 'evaluation', policy);
        expect(state.builder).toBe(phase);
      }
      const saved = transition(state, close);
      expect(sceneBuilderActive(saved)).toBe(false);
      expect(saved.policy).toBe(expected);
      expect(transition(transition(saved, debug), exit)).toEqual(start);
    }
  });

  test('closed, locked and empty states gate saves and AI composition', () => {
    for (const event of [save, compose, close, ended, failed]) expect(transition(start, event)).toBe(start);
    const editing = transition(start, open);
    expect(transition(editing, open)).toBe(editing);
    expect(transition(editing, { ...save, objects: 0 })).toBe(editing);
    expect(transition(editing, { ...save, locked: true })).toBe(editing);
    expect(transition(editing, { ...compose, locked: true })).toBe(editing);
    const composing = transition(editing, compose);
    expect(composing.builder).toBe('composing');
    expect(transition(composing, compose)).toBe(composing);
    expect(transition(composing, ended)).toEqual(editing);
  });

  test('saving interrupts composition, excludes new work and permits retry after failure', () => {
    const editing = transition(start, open);
    const saving = transition(transition(editing, compose), save);
    expect(saving.builder).toBe('saving');
    for (const event of [ended, compose, save, open]) expect(transition(saving, event)).toBe(saving);
    const retry = transition(saving, failed);
    expect(retry).toEqual(editing);
    expect(transition(retry, save)).toEqual(saving);
    expect(transition(saving, close)).toEqual(start);
  });

  test('replay closes the builder and late completions cannot reopen it', () => {
    const editing = transition(start, open);
    for (const state of [editing, transition(editing, compose), transition(editing, save)]) {
      for (const replay of [switchTo(state, 'replay'), session(state, 'replay', 'teacher')]) {
        expect(sceneBuilderActive(replay)).toBe(false);
        for (const event of [open, compose, save, failed, ended]) expect(transition(replay, event)).toBe(replay);
      }
    }
  });
});
