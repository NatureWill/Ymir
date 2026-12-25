// The message that starts a run, shared by the page, Pi and the MCP prompt.

export function runPrompt(goal: string): string {
  return (
    `Task: ${goal}\n` +
    'Start by calling observe({ frames: 1 }) to inspect the live workspace, ' +
    'then compose short guarded ymir-ir@1 micro-programs via compile/exec until goalMet is true.'
  );
}
