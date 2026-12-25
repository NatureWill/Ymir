// The page's copy of who controls it. The host decides. The page shows it and refuses input by it.

export interface ControlSnapshot {
  state: 'free' | 'agent' | 'operator';
  holder?: { kind: 'mcp' | 'pi'; name: string };
  calls: number;
  goalMet: boolean;
}

/** Control of a page that has no bridge to the host. */
export const FREE: ControlSnapshot = { state: 'free', calls: 0, goalMet: false };

let current = FREE;

export function control(): ControlSnapshot {
  return current;
}

export function setControl(next: ControlSnapshot): void {
  current = next;
}

export function operatorBlocked(): boolean {
  return current.state === 'agent';
}

export function externalAgentHolds(): boolean {
  return current.state === 'agent' && current.holder?.kind === 'mcp';
}

/**
 * The controls that stay live while an agent holds control. They do not change the simulation.
 * `settings-open`, `settings-close`, `agent-tabs`, `agent-vision-cams` and `teleop-camera-bar` do not go
 * through `operatorMay`; they are listed here for the record, and removing one does not lock its control.
 */
export const liveWhileAgent: ReadonlySet<string> = new Set([
  // The view.
  'orbit',
  'head',
  'fit',
  'teleop-camera-bar',
  'capture',
  'viewport-renderer',
  'ghost',
  'housing',
  'inspect',
  'close-panel',
  'joint',
  'sound',
  // The page.
  'sidebar-close',
  'sidebar-open',
  'control-close',
  'control-open',
  'language',
  'settings-open',
  'settings-close',
  // The Agent panel.
  'agent-tabs',
  'agent-vision-toggle',
  'agent-vision-cams',
  'agent-vision-stage',
  'agent-ctx-copy',
  'agent-mcp-copy',
  'agent-skill-copy',
  'agent-skill-url-copy',
  // The recording.
  'export',
  'teleop-export',
  'agent-export',
  // Control itself.
  'control-take-over',
]);

/** Whether the operator may use the control with this id now. A control that is not listed is locked. */
export function operatorMay(id: string): boolean {
  return !operatorBlocked() || liveWhileAgent.has(id);
}
