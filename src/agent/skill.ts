/// <reference path="./md.d.ts" />
// The text an agent is given: the skill file, the MCP instructions and the message that starts a run.
import manipulationSkill from './manipulation-skill.md' with { type: 'text' };
import { manipulationGuide } from './teleop-tools';

export const controlRules = [
  '- Call `release` when you are done, so the operator and other agents get the robot back.',
  '- On `operator_holds_control`, stop and tell the user. Only the operator can hand control back.',
  '- On `agent_busy`, do not retry in a loop. Another agent holds control: tell the user.',
  '- On `control_lapsed`, call `observe` before acting: the task, seed or episode may have changed.',
  '- Do not assume a `define` name is free. Skills defined earlier stay in the session.',
].join('\n');

/** Where the host that serves MCP at `mcpUrl` also serves the skill. */
export function skillUrl(mcpUrl: string): string {
  return new URL('/agent/skill.md', mcpUrl).href;
}

export function agentSkill(mcpUrl: string): string {
  return [
    '---',
    'name: ymir-manipulation',
    'description: Drive the dual-arm Ymir robot in simulation through MCP tools and complete its manipulation task.',
    '---',
    '',
    '## Connect',
    '',
    `Add \`${mcpUrl}\` to your MCP configuration as a Streamable HTTP server.`,
    `This document is served at the same origin, at \`${skillUrl(mcpUrl)}\`.`,
    '',
    '## Loop',
    '',
    'Call `status` to read the task, then `observe` to look, then `exec` repeatedly until `goalMet` is true.',
    '',
    '## Control',
    '',
    controlRules,
    '',
    manipulationSkill,
  ].join('\n');
}

export function mcpInstructions(): string {
  return [manipulationGuide, '', '## Control', controlRules].join('\n');
}

export { runPrompt } from './run-prompt';
