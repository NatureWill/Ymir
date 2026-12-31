import { Client, StreamableHTTPClientTransport } from '@modelcontextprotocol/client';
import { $ } from 'bun';
import { afterAll, afterEach, beforeAll, describe, expect, spyOn, test } from 'bun:test';
import { join } from 'node:path';
import { BackendRefusal, Lease, PI, withLease, type Holder, type LeaseSnapshot } from '../src/agent/lease';
import { createMcpHandler, toClientSchema, type AgentBackend, type AgentStatus } from '../src/agent/mcp';
import { agentSkill } from '../src/agent/skill';
import { receiptToContent } from '../src/agent/teleop-client';
import { teleopTools } from '../src/agent/teleop-tools';
import ymirTeleopExtension from '../src/agent/ymir-pi-extension';
import { createAgentHost, type AgentWsData } from '../src/host/agent-host';
import { createSandboxSession, detectSandboxKind } from '../src/host/agent-sandbox';
import { localManifest, localPhysics, root } from '../src/host/local';
import { serve } from '../src/host/serve';
import { serveTeleopDaemon, TeleopSession } from '../src/host/teleop-daemon';
import { ManipulationIRSchema } from '../src/ir/schema';
import type { Physics } from '../src/physics/mujoco';
import type { Workcell } from '../src/sim/contract';
import type { RuntimeReceipt, SampledFrame } from '../src/task/manipulation/runtime';
import { resolveTask, seedsOf } from '../src/task/task';

function headFrame(index: number): SampledFrame {
  return {
    index,
    tick: 600,
    simTimeS: 1,
    relS: 0,
    camera: 'head',
    events: [],
    mimeType: 'image/jpeg',
    base64: 'aGVhZA==',
  };
}

function wristFrame(index: number, camera: 'left_wrist' | 'right_wrist'): SampledFrame {
  return { ...headFrame(index), camera, base64: 'd3Jpc3Q=' };
}

function receiptWith(frames: SampledFrame[]): RuntimeReceipt {
  return { simTimeS: 1, goalMet: false, frames } as RuntimeReceipt;
}

test('receiptToContent: summary, then a caption and an image for each frame', () => {
  const content = receiptToContent(receiptWith([headFrame(0), wristFrame(1, 'left_wrist')]));
  expect(content.map((c) => c.type)).toEqual(['text', 'text', 'image', 'text', 'image']);
  expect(JSON.parse((content[0] as { text: string }).text).frames).toBeUndefined();
  expect((content[1] as { text: string }).text).toStartWith('Frame 1/2 (head): t=');
  expect((content[3] as { text: string }).text).toStartWith('Wrist (left_wrist) close-up');
  expect(content[2]).toMatchObject({ mimeType: 'image/jpeg' });
});

test('receiptToContent skips a frame without pixels', () => {
  expect(receiptToContent(receiptWith([{ ...headFrame(0), base64: '' }]))).toHaveLength(1);
});

test('agentSkill carries the manipulation skill byte for byte', async () => {
  const md = await Bun.file('src/agent/manipulation-skill.md').text();
  const skill = agentSkill('http://127.0.0.1:4317/mcp');
  expect(skill.endsWith(md)).toBe(true);
  expect(skill).toStartWith('---\nname: ymir-manipulation\n');
  expect(skill).toContain('http://127.0.0.1:4317/mcp');
  for (const code of ['operator_holds_control', 'agent_busy', 'control_lapsed'])
    expect(skill).toContain(code);
});

test('agentSkill says where it is served and still ends with the manipulation skill', async () => {
  const skill = agentSkill('http://127.0.0.1:4317/mcp');
  expect(skill).toContain('http://127.0.0.1:4317/agent/skill.md');
  expect(skill.endsWith(await Bun.file('src/agent/manipulation-skill.md').text())).toBe(true);
});

test('sim teleop skill prints the skill as text', async () => {
  const out = await $`bun src/host/cli.ts teleop skill --url http://127.0.0.1:9999/mcp`.text();
  expect(out).toStartWith('---\nname: ymir-manipulation\n');
  expect(out).toContain('http://127.0.0.1:9999/mcp');
});

const ALICE: Holder = { kind: 'mcp', id: 'session-a', name: 'alice' };
const BOB: Holder = { kind: 'mcp', id: 'session-b', name: 'bob' };

function lease(options: Partial<ConstructorParameters<typeof Lease>[0]> = {}): Lease {
  return new Lease({ operator: true, idleMs: 40, ...options });
}

function refusal(run: () => unknown): string | undefined {
  try {
    run();
  } catch (error) {
    if (error instanceof BackendRefusal) return error.code;
    throw error;
  }
  return undefined;
}

test('lease: the first call takes it and the next one renews it', () => {
  const control = lease();
  expect(control.snapshot()).toEqual({ state: 'free', calls: 0 });
  expect(control.begin(ALICE, 'observe').took).toBe(true);
  expect(control.begin(ALICE, 'exec').took).toBe(false);
  expect(control.snapshot()).toEqual({ state: 'agent', holder: { kind: 'mcp', name: 'alice' }, calls: 2 });
  control.dispose();
});

test('lease: a second holder is refused with agent_busy', () => {
  const control = lease();
  control.begin(ALICE, 'observe').end();
  expect(() => control.begin(BOB, 'observe')).toThrow('alice holds control');
  expect(refusal(() => control.begin(BOB, 'control'))).toBe('agent_busy');
  expect(refusal(() => control.begin(PI, 'observe'))).toBe('agent_busy');
  expect(control.snapshot().calls).toBe(1);
  control.dispose();
});

test('lease: idle release after the last end, and none while a call is in flight', async () => {
  const control = lease();
  const first = control.begin(ALICE, 'exec');
  const second = control.begin(ALICE, 'observe');
  second.end();
  second.end();
  await Bun.sleep(120);
  expect(control.snapshot().state).toBe('agent');
  first.end();
  await Bun.sleep(80);
  expect(control.snapshot()).toEqual({ state: 'free', calls: 0 });
});

test('lease: after an idle release, exec and a motion control need an observe first', async () => {
  const control = lease();
  control.begin(ALICE, 'exec').end();
  await Bun.sleep(80);
  expect(refusal(() => control.begin(ALICE, 'exec'))).toBe('control_lapsed');
  expect(refusal(() => control.begin(ALICE, 'control', { motion: true }))).toBe('control_lapsed');
  expect(control.snapshot().state).toBe('free');
  control.begin(ALICE, 'control').end();
  expect(refusal(() => control.begin(ALICE, 'exec'))).toBe('control_lapsed');
  expect(refusal(() => control.begin(ALICE, 'control', { motion: true }))).toBe('control_lapsed');
  await expect(withLease(control, ALICE, 'control', async () => 'ran', { motion: true })).rejects.toThrow(
    'control_lapsed'
  );
  control.begin(ALICE, 'observe').end();
  control.begin(ALICE, 'control', { motion: true }).end();
  expect(await withLease(control, ALICE, 'control', async () => 'ran', { motion: true })).toBe('ran');
  control.begin(ALICE, 'exec').end();
  control.dispose();
});

test('lease: after its own release the holder runs exec with no observe', () => {
  const control = lease();
  control.begin(ALICE, 'exec').end();
  control.release(ALICE.id);
  expect(control.snapshot().state).toBe('free');
  expect(control.begin(ALICE, 'exec').took).toBe(true);
  control.dispose();
});

test('lease: release by a session that is not the holder changes nothing', () => {
  const control = lease();
  control.begin(ALICE, 'exec').end();
  const before = control.snapshot();
  control.release(BOB.id);
  expect(control.snapshot()).toEqual(before);
  control.dispose();
});

test('lease: an ended session frees the lease and forgets its lapse', async () => {
  const lapsed = new Set<string>();
  const control = lease({ lapsed });
  control.begin(ALICE, 'exec').end();
  control.sessionEnded(ALICE.id);
  expect(control.snapshot().state).toBe('free');
  expect(lapsed.size).toBe(0);
  control.begin(BOB, 'exec').end();
  await Bun.sleep(80);
  expect(lapsed.has(BOB.id)).toBe(true);
  control.sessionEnded(BOB.id);
  expect(lapsed.size).toBe(0);
});

test('lease: a take-over during a call', () => {
  const control = lease();
  const call = control.begin(ALICE, 'exec');
  control.takeOver();
  expect(control.snapshot()).toEqual({ state: 'operator', calls: 0 });
  expect(() => call.end()).not.toThrow();
  expect(refusal(() => control.begin(ALICE, 'exec'))).toBe('operator_holds_control');
  control.handBack();
  expect(control.snapshot().state).toBe('free');
  expect(refusal(() => control.begin(ALICE, 'exec'))).toBe('control_lapsed');
});

test('lease: the end of a call from a lost lease does not count for the next holder', async () => {
  const control = lease();
  const stale = control.begin(ALICE, 'exec');
  control.takeOver();
  control.handBack();
  const call = control.begin(BOB, 'exec');
  stale.end();
  await Bun.sleep(80);
  expect(control.snapshot().state).toBe('agent');
  call.end();
  control.dispose();
});

test('lease: the operator holds agents off and allows them again', () => {
  const control = lease();
  control.holdAgents();
  expect(control.snapshot().state).toBe('operator');
  expect(refusal(() => control.begin(ALICE, 'observe'))).toBe('operator_holds_control');
  control.allowAgents();
  expect(control.snapshot().state).toBe('free');
  control.begin(ALICE, 'exec').end();
  control.dispose();
});

test('lease: a running Pi turn holds past the idle time', async () => {
  const control = lease();
  control.holdAgents();
  control.setRunning(true);
  expect(control.snapshot()).toEqual({ state: 'agent', holder: { kind: 'pi', name: 'pi' }, calls: 0 });
  control.begin(PI, 'exec').end();
  await Bun.sleep(120);
  expect(control.snapshot().state).toBe('agent');
  control.setRunning(false);
  expect(control.snapshot()).toEqual({ state: 'free', calls: 0 });
});

test('lease: the end of a Pi turn waits for the calls in flight', () => {
  const control = lease();
  control.setRunning(true);
  const first = control.begin(PI, 'exec');
  const second = control.begin(PI, 'observe');
  control.setRunning(false);
  control.setRunning(false);
  first.end();
  expect(control.snapshot().state).toBe('agent');
  second.end();
  expect(control.snapshot().state).toBe('free');
});

test('lease: a Pi turn that starts while the last one drains keeps control', () => {
  const control = lease();
  control.setRunning(true);
  const call = control.begin(PI, 'exec');
  control.setRunning(false);
  control.setRunning(true);
  call.end();
  expect(control.snapshot().state).toBe('agent');
  control.setRunning(false);
  expect(control.snapshot().state).toBe('free');
});

test('lease: the end of a Pi turn after a take-over leaves the operator in control', () => {
  const control = lease();
  control.setRunning(true);
  const call = control.begin(PI, 'exec');
  control.takeOver();
  control.setRunning(false);
  call.end();
  expect(control.snapshot().state).toBe('operator');
});

test('lease: a Pi call outside a turn idles out', async () => {
  const control = lease();
  control.begin(PI, 'exec').end();
  expect(control.snapshot().state).toBe('agent');
  await Bun.sleep(80);
  expect(control.snapshot().state).toBe('free');
});

test('lease: a Pi turn that began while another agent held is kept once Pi calls', async () => {
  const control = lease();
  control.begin(ALICE, 'exec').end();
  control.setRunning(true);
  control.release(ALICE.id);
  control.begin(PI, 'observe').end();
  await Bun.sleep(80);
  expect(control.snapshot().holder?.kind).toBe('pi');
  control.dispose();
});

test('lease: operator routes are refused only while an MCP session holds', () => {
  const control = lease();
  expect(control.operatorRouteRefused()).toBe(false);
  control.begin(ALICE, 'exec').end();
  expect(control.operatorRouteRefused()).toBe(true);
  control.takeOver();
  expect(control.operatorRouteRefused()).toBe(false);
  control.setRunning(true);
  expect(control.operatorRouteRefused()).toBe(false);
  control.dispose();
});

test('lease: onChange reports every transition', async () => {
  const seen: LeaseSnapshot[] = [];
  const control = lease({ onChange: (s) => seen.push(s) });
  control.begin(ALICE, 'exec').end();
  control.begin(ALICE, 'exec').end();
  await Bun.sleep(80);
  control.holdAgents();
  control.allowAgents();
  control.setRunning(true);
  control.takeOver();
  control.handBack();
  const alice = { kind: 'mcp', name: 'alice' } as const;
  expect(seen).toEqual([
    { state: 'agent', holder: alice, calls: 1 },
    { state: 'agent', holder: alice, calls: 2 },
    { state: 'free', calls: 0 },
    { state: 'operator', calls: 0 },
    { state: 'free', calls: 0 },
    { state: 'agent', holder: { kind: 'pi', name: 'pi' }, calls: 0 },
    { state: 'operator', calls: 0 },
    { state: 'free', calls: 0 },
  ]);
});

test('lease: without an operator surface there is no operator state', () => {
  const control = lease({ operator: false });
  for (const act of ['takeOver', 'handBack', 'holdAgents', 'allowAgents'] as const) {
    expect(() => control[act]()).toThrow('no operator');
  }
  expect(control.snapshot().state).toBe('free');
});

test('withLease: a refused take leaves the lease free and marks nothing lapsed', async () => {
  const lapsed = new Set<string>();
  const control = lease({ lapsed });
  const refused = withLease(control, ALICE, 'exec', async (took) => {
    expect(took).toBe(true);
    throw new BackendRefusal('workbench_busy', 'an evaluation is running');
  });
  await expect(refused).rejects.toThrow('workbench_busy');
  expect(control.snapshot().state).toBe('free');
  expect(lapsed.size).toBe(0);
});

test('withLease: ends the call, and a later refusal keeps the lease', async () => {
  const control = lease();
  expect(await withLease(control, ALICE, 'exec', async () => 'done')).toBe('done');
  const refused = withLease(control, ALICE, 'exec', async () => {
    throw new BackendRefusal('workbench_busy', 'an evaluation is running');
  });
  await expect(refused).rejects.toThrow('workbench_busy');
  expect(control.snapshot().state).toBe('agent');
  await Bun.sleep(80);
  expect(control.snapshot().state).toBe('free');
});

test('lease: a lapse follows the session across leases that share the set', () => {
  const lapsed = new Set<string>();
  const closed = lease({ lapsed });
  const next = lease({ lapsed });
  closed.begin(ALICE, 'exec');
  closed.dispose();
  expect(refusal(() => next.begin(ALICE, 'exec'))).toBe('control_lapsed');
});

test('lease: a Pi turn does not displace an MCP holder', () => {
  const control = lease();
  control.begin(ALICE, 'exec').end();
  const before = control.snapshot();
  control.setRunning(true);
  control.setRunning(false);
  expect(control.snapshot()).toEqual(before);
  control.dispose();
});

test('lease: a failed observe leaves the lapse in place', async () => {
  const control = lease();
  control.begin(ALICE, 'exec').end();
  await Bun.sleep(80);
  const failed = withLease(control, ALICE, 'observe', async () => {
    throw new Error('no frame');
  });
  await expect(failed).rejects.toThrow('no frame');
  expect(refusal(() => control.begin(ALICE, 'exec'))).toBe('control_lapsed');
  control.dispose();
});

test('lease: an observe that succeeds clears the lapse', async () => {
  const control = lease();
  control.begin(ALICE, 'exec').end();
  await Bun.sleep(80);
  const look = control.begin(ALICE, 'observe');
  expect(refusal(() => control.begin(ALICE, 'exec'))).toBe('control_lapsed');
  look.end();
  control.begin(ALICE, 'exec').end();
  control.dispose();
});

test('lease: an observe that outlives the lease does not clear the lapse', () => {
  const control = lease();
  const look = control.begin(ALICE, 'observe');
  control.takeOver();
  look.end();
  control.handBack();
  expect(refusal(() => control.begin(ALICE, 'exec'))).toBe('control_lapsed');
});

test('withLease: an observe that resolves clears the lapse', async () => {
  const control = lease();
  control.begin(ALICE, 'exec').end();
  await Bun.sleep(80);
  await withLease(control, ALICE, 'observe', async () => 'seen');
  expect(await withLease(control, ALICE, 'exec', async () => 'done')).toBe('done');
  control.dispose();
});

const STATUS: AgentStatus = {
  taskName: 'stack',
  prompt: 'Stack the red block on the blue one',
  goalMet: false,
  paused: false,
  driftPolicy: 'abort',
  tableTopM: 0.75,
  control: { state: 'free', calls: 0 },
};

type BackendCall = { holder: Holder; tool: string; args: Record<string, unknown> };

function fakeBackend(overrides: Partial<AgentBackend> = {}) {
  const calls: BackendCall[] = [];
  const released: Holder[] = [];
  const ended: Holder[] = [];
  const backend: AgentBackend = {
    capabilities: () => ({ reset: true, pause: true }),
    status: async () => STATUS,
    call: async (holder, tool, args) => {
      calls.push({ holder, tool, args });
      return receiptWith([headFrame(0), wristFrame(1, 'left_wrist')]);
    },
    release: (holder) => void released.push(holder),
    sessionEnded: (holder) => void ended.push(holder),
    ...overrides,
  };
  return { backend, calls, released, ended };
}

const cleanups: (() => unknown)[] = [];
afterEach(async () => {
  for (const cleanup of cleanups.splice(0).reverse()) await cleanup();
});

function serveMcp(backend: AgentBackend, sessionIdleMs?: number): URL {
  const handler = createMcpHandler(backend, {
    version: '1.2.3',
    mcpUrl: () => 'http://127.0.0.1:4317/mcp',
    sessionIdleMs,
  });
  const server = Bun.serve({ port: 0, hostname: '127.0.0.1', fetch: handler.fetch });
  cleanups.push(() => server.stop(true), handler.close);
  return new URL('/mcp', server.url);
}

async function connect(url: URL, name = 'carol') {
  const client = new Client({ name, version: '0' });
  const transport = new StreamableHTTPClientTransport(url);
  await client.connect(transport);
  cleanups.push(() => client.close());
  return { client, transport };
}

async function mcpPair(backend: AgentBackend, sessionIdleMs?: number) {
  const url = serveMcp(backend, sessionIdleMs);
  return { url, ...(await connect(url)) };
}

type ToolResult = Awaited<ReturnType<Client['callTool']>>;

function firstText(result: ToolResult): string {
  return (result.content[0] as { text: string }).text;
}

function rawPost(url: URL, headers: Record<string, string>): Promise<Response> {
  return fetch(url, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json, text/event-stream',
      ...headers,
    },
    body: JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/list' }),
  });
}

test('mcp: tools/list offers the teleop tools with their own schemas and the lease tools', async () => {
  const { client } = await mcpPair(fakeBackend().backend);
  expect(client.getServerVersion()).toMatchObject({ name: 'ymir', version: '1.2.3' });
  const { tools } = await client.listTools();
  expect(tools.map((tool) => tool.name)).toEqual([
    'observe',
    'compile',
    'exec',
    'control',
    'reset',
    'pause',
    'play',
    'status',
    'release',
  ]);
  for (const [index, tool] of teleopTools.entries()) {
    expect(tools[index]!.description).toBe(tool.description);
    expect(tools[index]!.inputSchema).toEqual(JSON.parse(JSON.stringify(toClientSchema(tool.parameters))));
  }
});

test('toClientSchema: a tuple of equal members becomes one items schema, on a copy', () => {
  const member = { type: 'number', minimum: 0 };
  const tuple = () => ({
    type: 'array',
    items: [member, { ...member }, { ...member }, { ...member }],
    additionalItems: false,
    minItems: 4,
    maxItems: 4,
  });
  const input = tuple();
  expect(toClientSchema(input)).toStrictEqual({ type: 'array', items: member, minItems: 4, maxItems: 4 });
  expect(input).toStrictEqual(tuple());
});

test('toClientSchema: different members become anyOf, and missing bounds are the tuple length', () => {
  const [a, b] = [{ type: 'number' }, { type: 'string' }];
  const items = [a, b, a];
  expect(toClientSchema({ type: 'array', items, minItems: 2, maxItems: 3 })).toStrictEqual({
    type: 'array',
    items: { anyOf: [a, b] },
    minItems: 2,
    maxItems: 3,
  });
  expect(toClientSchema({ type: 'array', items })).toStrictEqual({
    type: 'array',
    items: { anyOf: [a, b] },
    minItems: 3,
    maxItems: 3,
  });
});

test('toClientSchema: a tuple at depth is rewritten', () => {
  const number = { type: 'number' };
  const nest = (leaf: object) => ({
    type: 'object',
    properties: {
      modes: { patternProperties: { '^(.*)$': { type: 'array', items: { anyOf: [leaf] } } } },
    },
  });
  const tuple = { type: 'array', items: [number, number], additionalItems: false, minItems: 2, maxItems: 2 };
  expect(toClientSchema(nest(tuple))).toStrictEqual(
    nest({ type: 'array', items: number, minItems: 2, maxItems: 2 })
  );
});

/** The places where a schema still uses the draft-07 tuple form. */
function tupleSites(node: unknown, path = ''): string[] {
  if (typeof node !== 'object' || node === null) return [];
  return Object.entries(node).flatMap(([key, value]) => [
    ...(key === 'additionalItems' || (key === 'items' && Array.isArray(value)) ? [`${path}/${key}`] : []),
    ...tupleSites(value, `${path}/${key}`),
  ]);
}

test('mcp: no listed schema uses the tuple form that strict clients reject', async () => {
  const { client } = await mcpPair(fakeBackend().backend);
  const { tools } = await client.listTools();
  expect(tools.flatMap((tool) => tupleSites(tool.inputSchema, tool.name))).toEqual([]);
  const observe = teleopTools.find((tool) => tool.name === 'observe')!;
  const crop = JSON.parse(JSON.stringify(observe.parameters)).properties.crop;
  expect(tools[0]!.inputSchema.properties!.crop).toStrictEqual({
    type: 'array',
    items: crop.items[0],
    minItems: 4,
    maxItems: 4,
    description: crop.description,
  });
});

test('mcp: a rewritten tuple is still checked against the original schema', async () => {
  const { backend, calls } = fakeBackend();
  const { client } = await mcpPair(backend);
  const crop = [0, 0, 500, 500];
  expect((await client.callTool({ name: 'observe', arguments: { crop } })).isError).toBeFalsy();
  const short = await client.callTool({ name: 'observe', arguments: { crop: crop.slice(1) } });
  expect(short.isError).toBe(true);
  expect(firstText(short)).toStartWith('invalid_arguments: ');
  expect(calls.map((call) => call.args)).toEqual([{ crop }]);
});

test('mcp: a tool the backend cannot do is neither listed nor callable', async () => {
  const { backend, calls } = fakeBackend({ capabilities: () => ({ reset: false, pause: true }) });
  const { client } = await mcpPair(backend);
  const names = (await client.listTools()).tools.map((tool) => tool.name);
  expect(names).not.toContain('reset');
  expect(names).toContain('pause');
  await expect(client.callTool({ name: 'reset' })).rejects.toThrow('Unknown tool: reset');
  expect(calls).toEqual([]);
});

test('mcp: observe returns the receipt as content and names the client as the holder', async () => {
  const { backend, calls } = fakeBackend();
  const { client, transport } = await mcpPair(backend);
  const result = await client.callTool({ name: 'observe', arguments: { frames: 2 } });
  expect(result.content.map((block) => block.type)).toEqual(['text', 'text', 'image', 'text', 'image']);
  expect(calls).toEqual([
    {
      holder: { kind: 'mcp', id: transport.sessionId!, name: 'carol' },
      tool: 'observe',
      args: { frames: 2 },
    },
  ]);
});

test('mcp: the name of a holder is one short line', async () => {
  const { backend, calls } = fakeBackend();
  const url = serveMcp(backend);
  for (const name of [`  car\nol${'x'.repeat(493)}`, ' \n\u0007 '])
    await (await connect(url, name)).client.callTool({ name: 'observe' });
  expect(calls.map((call) => call.holder.name)).toEqual([`carol${'x'.repeat(59)}`, 'agent']);
});

test('mcp: arguments that fail the schema do not reach the backend', async () => {
  const { backend, calls } = fakeBackend();
  const { client } = await mcpPair(backend);
  const tooMany = await client.callTool({ name: 'exec', arguments: { frames: 99 } });
  expect(tooMany.isError).toBe(true);
  expect(firstText(tooMany)).toStartWith('invalid_arguments: /frames ');
  const unknownKey = await client.callTool({ name: 'observe', arguments: { zoom: 2 } });
  expect(unknownKey.isError).toBe(true);
  expect(firstText(unknownKey)).toStartWith('invalid_arguments: /zoom ');
  expect(calls).toEqual([]);
});

test('mcp: a refusal and a failure are error results', async () => {
  const errors = [new BackendRefusal('agent_busy', 'pi holds control'), new Error('the page went away')];
  const { backend } = fakeBackend({
    call: async () => {
      throw errors.shift();
    },
  });
  const { client } = await mcpPair(backend);
  const refused = await client.callTool({ name: 'observe' });
  expect(refused.isError).toBe(true);
  expect(firstText(refused)).toBe('agent_busy: pi holds control');
  const failed = await client.callTool({ name: 'observe' });
  expect(failed.isError).toBe(true);
  expect(firstText(failed)).toBe('the page went away');
});

test('mcp: a result without frames is one JSON text block', async () => {
  const { backend } = fakeBackend({
    call: async (_holder, tool) => (tool === 'compile' ? { ok: false } : undefined),
  });
  const { client } = await mcpPair(backend);
  const compiled = await client.callTool({ name: 'compile', arguments: { code: 'return 1' } });
  expect(compiled.isError).toBeFalsy();
  expect(compiled.content).toEqual([{ type: 'text', text: '{"ok":false}' }]);
  expect((await client.callTool({ name: 'pause' })).content).toEqual([{ type: 'text', text: 'null' }]);
});

test('mcp: status and release', async () => {
  const { backend, calls, released } = fakeBackend();
  const { client, transport } = await mcpPair(backend);
  const status = await client.callTool({ name: 'status' });
  expect(status.content).toHaveLength(1);
  expect(JSON.parse(firstText(status))).toEqual(STATUS);
  expect(JSON.parse(firstText(await client.callTool({ name: 'release' })))).toEqual({ released: true });
  expect(released.map((holder) => holder.id)).toEqual([transport.sessionId!]);
  expect(calls).toEqual([]);
});

test('mcp: instructions, resources and the run prompt', async () => {
  const { client } = await mcpPair(fakeBackend().backend);
  expect(client.getInstructions()).toContain('operator_holds_control');
  expect(client.getInstructions()).toEndWith('\nFull skill: http://127.0.0.1:4317/agent/skill.md');
  const { resources } = await client.listResources();
  expect(resources.map((resource) => resource.uri)).toEqual(['ymir://skill', 'ymir://schema/ymir-ir@1']);
  expect(await client.listResourceTemplates()).toEqual({ resourceTemplates: [] });
  const [skill] = (await client.readResource({ uri: 'ymir://skill' })).contents;
  const md = await Bun.file('src/agent/manipulation-skill.md').text();
  expect(skill!.mimeType).toBe('text/markdown');
  expect((skill as { text: string }).text.endsWith(md)).toBe(true);
  expect((skill as { text: string }).text).toContain('http://127.0.0.1:4317/mcp');
  const [schema] = (await client.readResource({ uri: 'ymir://schema/ymir-ir@1' })).contents;
  expect(schema!.mimeType).toBe('application/json');
  expect(tupleSites(ManipulationIRSchema)).not.toEqual([]);
  expect(tupleSites(JSON.parse((schema as { text: string }).text))).toEqual([]);
  await expect(client.readResource({ uri: 'ymir://nope' })).rejects.toThrow('ymir://nope');
  expect((await client.listPrompts()).prompts.map((prompt) => prompt.name)).toEqual(['run']);
  const { messages } = await client.getPrompt({ name: 'run' });
  expect(messages).toHaveLength(1);
  expect(messages[0]!.role).toBe('user');
  expect((messages[0]!.content as { text: string }).text).toContain(STATUS.prompt);
  await expect(client.getPrompt({ name: 'nope' })).rejects.toThrow('nope');
});

test('mcp: with no workbench only the tools are refused', async () => {
  const refuse = async () => {
    throw new BackendRefusal('no_workbench', 'open http://127.0.0.1:4317');
  };
  const { client } = await mcpPair(fakeBackend({ status: refuse, call: refuse }).backend);
  expect((await client.listTools()).tools).not.toBeEmpty();
  expect((await client.listResources()).resources).not.toBeEmpty();
  const { messages } = await client.getPrompt({ name: 'run' });
  expect((messages[0]!.content as { text: string }).text).toContain('`status`');
  for (const name of ['status', 'observe']) {
    const refused = await client.callTool({ name });
    expect(refused.isError).toBe(true);
    expect(firstText(refused)).toBe('no_workbench: open http://127.0.0.1:4317');
  }
});

test('mcp: a foreign Origin or Host gets 403', async () => {
  const url = serveMcp(fakeBackend().backend);
  expect((await rawPost(url, { Origin: 'https://example.com' })).status).toBe(403);
  expect((await rawPost(url, { Host: 'evil.test' })).status).toBe(403);
});

test('mcp: an unknown session id gets 404 and a new client connects', async () => {
  const url = serveMcp(fakeBackend().backend);
  expect((await rawPost(url, { 'Mcp-Session-Id': 'nope' })).status).toBe(404);
  expect((await rawPost(url, {})).status).toBe(400);
  const { client } = await connect(url);
  expect((await client.listTools()).tools).toHaveLength(9);
});

test('mcp: a DELETE ends the session once', async () => {
  const { backend, ended } = fakeBackend();
  const { url, transport } = await mcpPair(backend, 1000);
  const id = transport.sessionId!;
  await transport.terminateSession();
  expect(ended).toEqual([{ kind: 'mcp', id, name: 'carol' }]);
  expect((await rawPost(url, { 'Mcp-Session-Id': id })).status).toBe(404);
  await Bun.sleep(1500);
  expect(ended).toHaveLength(1);
});

test('mcp: an abandoned session ends after the idle time', async () => {
  const { backend, ended } = fakeBackend();
  const { client } = await mcpPair(backend, 300);
  await client.close();
  expect(ended).toHaveLength(0);
  await Bun.sleep(900);
  expect(ended).toHaveLength(1);
});

test('mcp: a session does not idle out during a call', async () => {
  const { backend, ended } = fakeBackend({
    call: async () => {
      await Bun.sleep(1200);
      return { ok: true };
    },
  });
  const { client } = await mcpPair(backend, 600);
  expect(firstText(await client.callTool({ name: 'exec' }))).toBe('{"ok":true}');
  expect(ended).toHaveLength(0);
  await client.close();
  await Bun.sleep(1800);
  expect(ended).toHaveLength(1);
});

describe('teleop daemon', () => {
  let spec: Workcell;
  let world: Physics;

  beforeAll(async () => {
    spec = await localManifest();
    world = await localPhysics(spec);
  });

  afterAll(() => {
    world?.close();
  });

  async function daemon(options: { headless?: boolean; mcp?: boolean }, render = false) {
    const task = resolveTask(await Bun.file(join(root, 'examples/push.json')).json(), spec);
    const session = new TeleopSession(world, {
      task,
      taskName: 'push',
      seed: seedsOf(task)[0]!,
      realtime: false,
      render,
    });
    const server = serveTeleopDaemon(session, 0, options);
    cleanups.push(() => server.close());
    return { session, server };
  }

  const json = (result: ToolResult) => JSON.parse(firstText(result));

  test('serves the tools without reset and observes the session', async () => {
    const { server } = await daemon({ headless: true });
    expect(server.mcpUrl).toBe(`${server.url}/mcp`);
    const { client } = await connect(new URL(server.mcpUrl!));
    const { version } = await Bun.file('package.json').json();
    expect(client.getServerVersion()).toMatchObject({ name: 'ymir', version });
    expect((await client.listTools()).tools.map((tool) => tool.name)).toEqual([
      'observe',
      'compile',
      'exec',
      'control',
      'pause',
      'play',
      'status',
      'release',
    ]);
    const seen = await client.callTool({ name: 'observe', arguments: { frames: 1 } });
    expect(seen.isError).toBeFalsy();
    expect(json(seen).goalMet).toBe(false);
    const [skill] = (await client.readResource({ uri: 'ymir://skill' })).contents;
    expect((skill as { text: string }).text).toContain(server.mcpUrl!);
  });

  test('observe returns the rendered frame as a PNG image', async () => {
    const { server } = await daemon({ headless: true }, true);
    const { client } = await connect(new URL(server.mcpUrl!));
    const seen = await client.callTool({ name: 'observe', arguments: { frames: 1 } });
    expect(seen.content.find((block) => block.type === 'image')).toMatchObject({ mimeType: 'image/png' });
  }, 120000);

  test('pause and play are what status reports', async () => {
    const { session, server } = await daemon({ headless: true });
    const { client } = await connect(new URL(server.mcpUrl!));
    const status = async () => json(await client.callTool({ name: 'status' }));
    expect(await status()).toEqual({
      taskName: 'push',
      prompt: session.prompt,
      goalMet: false,
      paused: false,
      driftPolicy: 'continue',
      tableTopM: session.tableTopM,
      control: { state: 'free', calls: 0 },
    });
    expect(json(await client.callTool({ name: 'pause' }))).toEqual({ paused: true });
    expect((await status()).paused).toBe(true);
    expect(json(await client.callTool({ name: 'play' }))).toEqual({ paused: false });
    expect((await status()).paused).toBe(false);
  });

  test('compile, exec and control reach the session', async () => {
    const { server } = await daemon({ headless: true });
    const { client } = await connect(new URL(server.mcpUrl!));
    const call = async (name: string, args: Record<string, unknown>) => {
      const result = await client.callTool({ name, arguments: args });
      expect(result.isError).toBeFalsy();
      return json(result);
    };
    const program = {
      format: 'ymir-ir@1',
      name: 'hover',
      entry: 'hover',
      modes: {
        hover: {
          arms: [
            {
              side: 'left',
              anchor: 'grasp',
              move: { pixel: [450, 580], heightAboveTableM: 0.08, path: 'arc' },
              profile: 'fast',
            },
          ],
          on: [{ when: { kind: 'reached' }, to: { done: true } }],
        },
      },
    };
    expect((await call('compile', { program })).ok).toBe(true);
    expect((await call('exec', { program, wait: 'done' })).execution.status).toBe('done');
    expect((await call('control', { action: 'stop', frames: 1 })).executed).toBe(true);
  });

  test('a second agent waits for release, and the HTTP routes take no lease', async () => {
    const { server } = await daemon({ headless: true });
    const first = (await connect(new URL(server.mcpUrl!))).client;
    const second = (await connect(new URL(server.mcpUrl!))).client;
    expect((await first.callTool({ name: 'observe' })).isError).toBeFalsy();
    const refused = await second.callTool({ name: 'observe' });
    expect(refused.isError).toBe(true);
    expect(firstText(refused)).toStartWith('agent_busy: ');
    const http = await fetch(`${server.url}/api/teleop/observe`, { method: 'POST', body: '{}' });
    expect(http.status).toBe(200);
    await first.callTool({ name: 'release' });
    expect((await second.callTool({ name: 'observe' })).isError).toBeFalsy();
  });

  test('serves the skill with its own MCP URL, to a loopback Host and GET only', async () => {
    const { server } = await daemon({ headless: true });
    expect(server.skillUrl).toBe(`${server.url}/agent/skill.md`);
    const response = await fetch(server.skillUrl!);
    expect(response.status).toBe(200);
    expect(response.headers.get('content-type')).toBe('text/markdown; charset=utf-8');
    expect(response.headers.get('cache-control')).toBe('no-store');
    const skill = await response.text();
    expect(skill).toStartWith('---\nname: ymir-manipulation\n');
    expect(skill).toContain(server.mcpUrl!);
    expect((await fetch(server.skillUrl!, { method: 'POST' })).status).toBe(405);
    expect((await fetch(server.skillUrl!, { headers: { Host: 'evil.test' } })).status).toBe(403);
  });

  test('mounts nothing at /mcp when mcp is off', async () => {
    const { server } = await daemon({ headless: true, mcp: false });
    expect(server.mcpUrl).toBeUndefined();
    expect((await rawPost(new URL('/mcp', server.url), {})).status).toBe(404);
    expect(server.skillUrl).toBeUndefined();
    expect((await fetch(new URL('/agent/skill.md', server.url))).status).toBe(404);
  });

  test('tells the Workbench page that /mcp belongs to the session', async () => {
    const open = async (mcp?: boolean) => {
      const { server } = await daemon({ mcp });
      const config = (await (await fetch(`${server.url}/agent/config`)).json()) as { mcp: string };
      return { server, config };
    };
    const { server, config } = await open();
    expect(config.mcp).toBe('session');
    expect(await (await fetch(server.skillUrl!)).text()).toContain(server.mcpUrl!);
    const { client } = await connect(new URL(server.mcpUrl!));
    expect(json(await client.callTool({ name: 'status' })).taskName).toBe('push');
    const withoutMcp = await open(false);
    expect(withoutMcp.config.mcp).toBe('none');
    expect((await fetch(new URL('/agent/skill.md', withoutMcp.server.url))).status).toBe(404);
  });

  test('headless routes reject a foreign Host or Origin and accept loopback without Origin', async () => {
    const { server } = await daemon({ headless: true });
    expect((await fetch(`${server.url}/api/teleop/status`, { headers: { Host: 'evil.test' } })).status).toBe(
      403
    );
    expect(
      (
        await fetch(`${server.url}/api/teleop/observe`, {
          method: 'POST',
          headers: { Origin: 'https://example.com' },
          body: '{}',
        })
      ).status
    ).toBe(403);
    expect((await fetch(`${server.url}/api/teleop/status`)).status).toBe(200);
  });

  test('sim teleop serve --headless prints mcpUrl and skillUrl and serves the skill', async () => {
    const probe = Bun.serve({ port: 0, hostname: '127.0.0.1', fetch: () => new Response() });
    const freePort = probe.port!;
    probe.stop(true);
    const proc = Bun.spawn(
      [
        process.execPath,
        'src/host/cli.ts',
        'teleop',
        'serve',
        'examples/push.json',
        '--headless',
        '--port',
        String(freePort),
      ],
      { cwd: root, stdout: 'pipe', stderr: 'pipe' }
    );
    cleanups.push(async () => {
      try {
        proc.kill('SIGTERM');
      } catch {}
      const exited = await Promise.race([proc.exited.then(() => true), Bun.sleep(5_000).then(() => false)]);
      if (!exited) {
        try {
          proc.kill('SIGKILL');
        } catch {}
        await proc.exited;
      }
    });
    const reader = proc.stdout.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    while (!buf.includes('\n')) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
    }
    reader.releaseLock();
    const line = JSON.parse(buf.split('\n')[0]!) as { mcpUrl: string; skillUrl: string };
    expect(line.mcpUrl).toBe(`http://127.0.0.1:${freePort}/mcp`);
    expect(line.skillUrl).toBe(`http://127.0.0.1:${freePort}/agent/skill.md`);
    const res = await fetch(line.skillUrl);
    expect(res.status).toBe(200);
    expect(await res.text()).toContain(line.mcpUrl);
    proc.kill('SIGTERM');
    await proc.exited;
  }, 120000);
});

describe('workbench', () => {
  type Message = Record<string, unknown>;
  type Reply = (params: unknown) => unknown;

  const LIVE = {
    taskName: 'stack',
    prompt: 'Stack the red block on the blue one',
    goalMet: false,
    paused: false,
    driftPolicy: 'abort',
    tableTopM: 0.5,
  };
  const FREE = { state: 'free', calls: 0, goalMet: false };
  const heldByCarol = (calls: number, goalMet = false) => ({
    state: 'agent',
    holder: { kind: 'mcp', name: 'carol' },
    calls,
    goalMet,
  });

  const bridgeTokens = new Map<string, string[]>();
  const idlePtySandbox: typeof createSandboxSession = () => ({
    kind: 'seatbelt',
    command: [process.execPath, '-e', 'setInterval(() => {}, 60000)'],
    cwd: root,
    env: {},
    workspaceDir: root,
    metaDir: root,
    piAgentDir: root,
    repoRoot: root,
    writeModelsConfig() {},
    cleanup() {},
  });

  function workbench(options: Parameters<typeof createAgentHost>[1] = {}): URL {
    const tokens: string[] = [];
    const host = createAgentHost(() => server.port!, {
      mcp: 'workbench',
      bridgeToken: () => {
        const token = `${crypto.randomUUID()}-${crypto.randomUUID()}`;
        tokens.push(token);
        return token;
      },
      sandbox: idlePtySandbox,
      ...options,
    });
    const server: Bun.Server<AgentWsData> = Bun.serve<AgentWsData>({
      port: 0,
      hostname: '127.0.0.1',
      websocket: host.ws,
      async fetch(request, server) {
        const url = new URL(request.url);
        if (options.mcp !== 'none' && url.pathname === '/mcp') return host.mcp.fetch(request);
        const reply = await host.handleHttp(request, url, url.host, (r, data) => server.upgrade(r, { data }));
        return reply === 'upgraded' ? undefined : (reply ?? new Response('Not found', { status: 404 }));
      },
    });
    const base = new URL(server.url);
    bridgeTokens.set(base.origin, tokens);
    cleanups.push(() => {
      bridgeTokens.delete(base.origin);
      host.closeAll();
      server.stop(true);
    });
    return base;
  }

  async function until(done: () => boolean, what: string) {
    for (const deadline = Date.now() + 8000; !done(); await Bun.sleep(2))
      if (Date.now() > deadline) throw new Error(`Timed out waiting for ${what}`);
  }

  const HostSocket = WebSocket as unknown as new (
    url: string,
    options: { headers: Record<string, string> }
  ) => WebSocket;

  async function hostSocket(base: URL, path: string, query: Record<string, string> = {}) {
    const { token } = (await (await fetch(new URL('/agent/config', base))).json()) as { token: string };
    const url = `ws://${base.host}${path}?${new URLSearchParams({ token, ...query })}`;
    const ws = new HostSocket(url, { headers: { Origin: base.origin } });
    ws.binaryType = 'arraybuffer';
    cleanups.push(() => ws.close());
    return ws;
  }

  /** The page's side of the bridge, answering from a table that a test may change. */
  async function scriptedTab(base: URL) {
    const ws = await hostSocket(base, '/agent/bridge');
    const receipt = () => receiptWith([headFrame(0)]);
    const tab = {
      ws,
      id: '',
      token: '',
      calls: [] as string[],
      control: [] as Message[],
      events: [] as Message[],
      answers: {
        observe: receipt,
        exec: receipt,
        control: receipt,
        compile: () => ({ ok: true }),
        status: () => LIVE,
        take: () => null,
        pause: () => ({ paused: true }),
        play: () => ({ paused: false }),
        reset: () => ({ reset: true }),
      } as Record<string, Reply>,
      send: (type: string) => ws.send(JSON.stringify({ type })),
      /** Sends a message and waits for the control state it leads to. */
      async sendFor(type: string, state: string) {
        tab.send(type);
        await until(() => tab.control.at(-1)?.state === state, state);
      },
      reached: (method: string) => until(() => tab.calls.includes(method), method),
      async openPty() {
        const pty = await hostSocket(base, '/agent/pty', { bridge: tab.id });
        let ready = false;
        pty.onmessage = (ev) => {
          if (typeof ev.data === 'string' && JSON.parse(ev.data).type === 'ready') ready = true;
        };
        await until(() => ready, 'pty ready');
        return pty;
      },
      async post(path: string, body: unknown = {}) {
        const response = await fetch(new URL(`/agent/teleop/${tab.id}${path}`, base), {
          method: 'POST',
          headers: { Authorization: `Bearer ${tab.token}` },
          body: JSON.stringify(body),
        });
        return { status: response.status, body: (await response.json()) as Message };
      },
    };
    ws.onmessage = async (event) => {
      const msg = JSON.parse(String(event.data)) as Message;
      const { type, ...rest } = msg;
      if (type === 'hello') tab.id = msg.bridgeId as string;
      if (type === 'control_state') tab.control.push(rest);
      if (type === 'agent_event') tab.events.push(msg.event as Message);
      if (type !== 'rpc_req') return;
      tab.calls.push(msg.method as string);
      const answer = async () => tab.answers[msg.method as string]!(msg.params);
      const reply = await answer().then(
        (result) => ({ ok: true, result }),
        (error: Error) => ({ ok: false, error: error.message })
      );
      if (ws.readyState === WebSocket.OPEN)
        ws.send(JSON.stringify({ type: 'rpc_res', id: msg.id, ...reply }));
    };
    await until(() => tab.id !== '', 'hello');
    tab.token = bridgeTokens.get(base.origin)!.shift()!;
    return tab;
  }

  /** An answer the test gives when it is ready to. */
  function held(value: unknown) {
    const { promise, resolve, reject } = Promise.withResolvers<unknown>();
    return { answer: () => promise, resolve: () => resolve(value), reject };
  }

  const agent = async (base: URL, name?: string) => {
    const { client, transport } = await connect(new URL('/mcp', base), name);
    const call = async (tool: string, args: Record<string, unknown> = {}) => {
      const result = await client.callTool({ name: tool, arguments: args });
      return { error: result.isError ? firstText(result) : undefined, result };
    };
    return { client, transport, call };
  };

  /** Waits until the holder has made this many calls. The page is not told of them before it is taken. */
  async function counted(call: Awaited<ReturnType<typeof agent>>['call'], calls: number) {
    for (const deadline = Date.now() + 8000; ; await Bun.sleep(2)) {
      const { control } = JSON.parse(firstText((await call('status')).result)) as AgentStatus;
      if (control.calls === calls) return;
      if (Date.now() > deadline) throw new Error(`Timed out waiting for ${calls} calls`);
    }
  }

  test('with no tab the endpoint answers and a tool call says which page to open', async () => {
    const base = workbench();
    const { client, call } = await agent(base);
    expect((await client.listTools()).tools.map((tool) => tool.name)).toContain('reset');
    expect((await call('observe')).error).toBe(`no_workbench: Open ${base.origin}/ in a browser`);
    expect((await call('status')).error).toStartWith('no_workbench: ');
  });

  test('the first call takes the page and then runs', async () => {
    const base = workbench();
    const tab = await scriptedTab(base);
    const { call } = await agent(base);
    const { result } = await call('observe', { frames: 1 });
    expect(result.content.map((block) => block.type)).toEqual(['text', 'text', 'image']);
    expect(tab.calls).toEqual(['take', 'observe']);
    expect(tab.control.at(-1)).toEqual(heldByCarol(1));
    for (const tool of ['pause', 'play', 'reset']) expect((await call(tool)).error).toBeUndefined();
    expect(tab.calls).toEqual(['take', 'observe', 'pause', 'play', 'reset']);
    expect(tab.events.at(-1)).toEqual({
      type: 'status',
      running: true,
      toolCalls: 4,
      goalMet: false,
      turns: 0,
    });
    await call('release');
    await until(() => tab.events.at(-1)?.running === false, 'the end of the run');
    expect(tab.control.at(-1)).toEqual(FREE);
    expect(tab.events.at(-1)).toMatchObject({ toolCalls: 4 });
  });

  test('a page that cannot be taken refuses and stays free', async () => {
    const base = workbench();
    const tab = await scriptedTab(base);
    tab.answers.take = () => {
      throw new Error('an evaluation is in progress');
    };
    const { call } = await agent(base);
    expect((await call('exec')).error).toBe('workbench_busy: an evaluation is in progress');
    expect(tab.calls).toEqual(['take']);
    await tab.sendFor('hold_agents', 'operator');
    expect(tab.control).toEqual([FREE, { ...FREE, state: 'operator' }]);
    expect(tab.events).toEqual([]);
  });

  test('a take that is never answered leaves the page free', async () => {
    const base = workbench({ rpcTimeoutMs: 100 });
    const tab = await scriptedTab(base);
    tab.answers.take = held(null).answer;
    const { call } = await agent(base);
    expect((await call('exec')).error).toBe('workbench_busy: Browser teleop RPC "take" timed out');
    // The page locked itself when it accepted, and only the host can tell it that the take came to nothing.
    await until(() => tab.control.length > 0, 'the control state');
    expect(tab.control).toEqual([FREE]);
    expect(tab.events).toEqual([]);
  });

  test('the page hears of an agent once it is taken, and before the first call', async () => {
    const base = workbench();
    const tab = await scriptedTab(base);
    const take = held(null);
    tab.answers.take = (params) => {
      expect(params).toEqual({ holder: { kind: 'mcp', name: 'carol' } });
      return take.answer();
    };
    let atCall: Message[] = [];
    tab.answers.observe = () => {
      atCall = [...tab.control];
      return receiptWith([]);
    };
    const { call } = await agent(base);
    const pending = call('observe');
    await tab.reached('take');
    await Bun.sleep(30);
    expect(tab.control).toEqual([]);
    expect(tab.events).toEqual([]);
    take.resolve();
    expect((await pending).error).toBeUndefined();
    expect(atCall).toEqual([heldByCarol(1)]);
  });

  test('a hold that crosses a take on the wire stops the agent', async () => {
    const base = workbench();
    const tab = await scriptedTab(base);
    const take = held(null);
    tab.answers.take = take.answer;
    const { call } = await agent(base);
    const pending = call('exec');
    await tab.reached('take');
    await tab.sendFor('hold_agents', 'operator');
    take.resolve();
    expect((await pending).error).toStartWith('operator_holds_control: ');
    expect(tab.calls).toEqual(['take']);
  });

  test('a session that ends during its take leaves the page free', async () => {
    const base = workbench();
    const tab = await scriptedTab(base);
    const take = held(null);
    tab.answers.take = take.answer;
    const { call } = await agent(base);
    const pending = call('exec');
    await tab.reached('take');
    await call('release');
    take.resolve();
    expect((await pending).error).toStartWith('control_lapsed: ');
    await until(() => tab.control.length > 0, 'free');
    expect(tab.control).toEqual([FREE]);
  });

  test('parallel calls wait for one take', async () => {
    const base = workbench();
    const tab = await scriptedTab(base);
    const take = held(null);
    tab.answers.take = take.answer;
    const { call } = await agent(base);
    const nonStatus = () => tab.calls.filter((method) => method !== 'status');
    const calls = [call('observe'), call('compile', { code: 'return 1' })];
    await counted(call, 2);
    await Bun.sleep(30);
    expect(nonStatus()).toEqual(['take']);
    take.resolve();
    for (const { error } of await Promise.all(calls)) expect(error).toBeUndefined();
    expect(nonStatus()[0]).toBe('take');
    expect(nonStatus().slice(1).sort()).toEqual(['compile', 'observe']);
  });

  test('parallel calls are all refused when their take is, and the next call takes again', async () => {
    const base = workbench();
    const tab = await scriptedTab(base);
    const take = held(null);
    const { take: takes } = tab.answers;
    tab.answers.take = take.answer;
    const { call } = await agent(base);
    const nonStatus = () => tab.calls.filter((method) => method !== 'status');
    const calls = [call('observe'), call('exec')];
    await counted(call, 2);
    expect(nonStatus()).toEqual(['take']);
    take.reject(new Error('the Scene Builder is open'));
    for (const { error } of await Promise.all(calls))
      expect(error).toBe('workbench_busy: the Scene Builder is open');
    expect(nonStatus()).toEqual(['take']);
    await until(() => tab.control.length > 0, 'the control state');
    expect(tab.control).toEqual([FREE]);
    tab.answers.take = takes!;
    expect((await call('exec')).error).toBeUndefined();
    expect(nonStatus()).toEqual(['take', 'take', 'exec']);
  });

  test('a call does not reach the page once the operator took over during its take', async () => {
    const base = workbench();
    const tab = await scriptedTab(base);
    const take = held(null);
    tab.answers.take = take.answer;
    const { call } = await agent(base);
    const pending = call('exec');
    await tab.reached('take');
    await tab.sendFor('take_control', 'operator');
    take.resolve();
    expect((await pending).error).toStartWith('operator_holds_control: ');
    expect(tab.calls).toEqual(['take']);
    expect(tab.control.at(-1)?.state).toBe('operator');
  });

  test('a take from a lost lease does not end the one that followed', async () => {
    const base = workbench();
    const tab = await scriptedTab(base);
    const take = held(null);
    const { take: takes } = tab.answers;
    tab.answers.take = take.answer;
    const { call } = await agent(base);
    const pending = call('exec');
    await tab.reached('take');
    await tab.sendFor('take_control', 'operator');
    await tab.sendFor('hand_back', 'free');
    tab.answers.take = takes!;
    expect((await call('observe')).error).toBeUndefined();
    take.reject(new Error('an evaluation is in progress'));
    expect((await pending).error).toStartWith('workbench_busy: ');
    expect((await call('exec')).error).toBeUndefined();
    expect(tab.calls).toEqual(['take', 'take', 'observe', 'exec']);
  });

  test('status asks the page and takes no lease', async () => {
    const base = workbench();
    const tab = await scriptedTab(base);
    const { call } = await agent(base);
    const status = async () => JSON.parse(firstText((await call('status')).result));
    expect(await status()).toEqual({ ...LIVE, control: { state: 'free', calls: 0 } });
    expect(tab.calls).toEqual(['status']);
    expect(tab.control).toEqual([]);
    tab.answers.exec = () => ({ ...receiptWith([]), goalMet: true });
    tab.answers.status = () => ({ ...LIVE, goalMet: true });
    await call('exec');
    expect(await status()).toMatchObject({
      goalMet: true,
      control: { state: 'agent', holder: { kind: 'mcp', name: 'carol' }, calls: 1 },
    });
    expect(tab.control.at(-1)).toEqual(heldByCarol(1, true));
    expect(tab.events.at(-1)).toMatchObject({ running: true, goalMet: true });
  });

  test('a page that refuses take in operator state surfaces its refusal code', async () => {
    const base = workbench();
    const tab = await scriptedTab(base);
    tab.answers.take = () => {
      throw new Error('operator_holds_control: the operator holds control');
    };
    const { call } = await agent(base);
    expect((await call('exec')).error).toBe('operator_holds_control: the operator holds control');
  });

  test('the operator takes over, hands back, and the agent looks before it acts', async () => {
    const base = workbench();
    const tab = await scriptedTab(base);
    const { call } = await agent(base);
    await call('exec');
    await tab.sendFor('take_control', 'operator');
    expect((await call('exec')).error).toStartWith('operator_holds_control: ');
    expect((await call('status')).error).toBeUndefined();
    await tab.sendFor('hand_back', 'free');
    expect((await call('exec')).error).toStartWith('control_lapsed: ');
    expect((await call('control', { action: 'home' })).error).toStartWith('control_lapsed: ');
    expect((await call('control', { action: 'stop' })).error).toBeUndefined();
    expect((await call('control', { action: 'home' })).error).toStartWith('control_lapsed: ');
    expect((await call('observe')).error).toBeUndefined();
    expect((await call('control', { action: 'home' })).error).toBeUndefined();
    expect((await call('exec')).error).toBeUndefined();
  });

  test('the operator holds agents off and allows them', async () => {
    const base = workbench();
    const tab = await scriptedTab(base);
    const { call } = await agent(base);
    await tab.sendFor('hold_agents', 'operator');
    expect((await call('observe')).error).toStartWith('operator_holds_control: ');
    await tab.sendFor('allow_agents', 'free');
    expect((await call('observe')).error).toBeUndefined();
  });

  test('a call in flight at a take-over still returns its receipt', async () => {
    const base = workbench();
    const tab = await scriptedTab(base);
    const receipt = held(receiptWith([headFrame(0)]));
    tab.answers.exec = receipt.answer;
    const { call } = await agent(base);
    const pending = call('exec');
    await tab.reached('exec');
    await tab.sendFor('take_control', 'operator');
    receipt.resolve();
    expect((await pending).result.content).toHaveLength(3);
    expect((await call('exec')).error).toStartWith('operator_holds_control: ');
  });

  test('a tab that closes during a call fails it, and the lapse follows to the next tab', async () => {
    const base = workbench();
    const tab = await scriptedTab(base);
    tab.answers.exec = held(null).answer;
    const { call } = await agent(base);
    const pending = call('exec');
    await tab.reached('exec');
    tab.ws.close();
    expect((await pending).error).toBe('Browser bridge disconnected');
    expect((await call('exec')).error).toStartWith('no_workbench: ');
    const next = await scriptedTab(base);
    expect((await call('exec')).error).toStartWith('control_lapsed: ');
    expect((await call('observe')).error).toBeUndefined();
    expect((await call('exec')).error).toBeUndefined();
    expect(next.calls).toEqual(['take', 'observe', 'exec']);
  });

  test('a tab that closes during a take fails the call', async () => {
    const base = workbench();
    const tab = await scriptedTab(base);
    tab.answers.take = held(null).answer;
    const { call } = await agent(base);
    const pending = call('observe');
    await tab.reached('take');
    tab.ws.close();
    expect((await pending).error).toBe('Browser bridge disconnected');
  });

  test('an agent stays on the tab it holds, and a free call goes to the tab focused last', async () => {
    const base = workbench();
    const a = await scriptedTab(base);
    const b = await scriptedTab(base);
    const { call } = await agent(base);
    // Nothing answers a focus. A hold and its release sent after it on the same socket show it arrived.
    const focus = async (tab: typeof a) => {
      tab.send('focus');
      await tab.sendFor('hold_agents', 'operator');
      await tab.sendFor('allow_agents', 'free');
    };
    await call('status');
    expect(b.calls).toEqual(['status']);
    await focus(a);
    await call('observe');
    expect(a.calls).toEqual(['take', 'observe']);
    await focus(b);
    await call('observe');
    expect(a.calls).toEqual(['take', 'observe', 'observe']);
    // Pi's turn on the focused tab does not hide the tab this session holds.
    await b.openPty();
    expect((await b.post('/event', { type: 'status', running: true })).status).toBe(200);
    expect((await call('observe')).error).toBeUndefined();
    expect(a.calls).toHaveLength(4);
    await b.post('/event', { type: 'status', running: false });
  });

  test('two sessions: the second waits for a release or an ended session', async () => {
    const base = workbench();
    await scriptedTab(base);
    const first = await agent(base);
    const second = await agent(base, 'dave');
    await first.call('observe');
    expect((await second.call('observe')).error).toBe('agent_busy: carol holds control');
    await first.call('release');
    expect((await second.call('observe')).error).toBeUndefined();
    expect((await first.call('observe')).error).toBe('agent_busy: dave holds control');
    await second.transport.terminateSession();
    expect((await first.call('observe')).error).toBeUndefined();
  });

  test('a session that goes quiet frees the page, but not during a call', async () => {
    const base = workbench({ leaseIdleMs: 150 });
    const tab = await scriptedTab(base);
    const receipt = held(receiptWith([]));
    tab.answers.exec = receipt.answer;
    const { client, call } = await agent(base);
    const pending = call('exec');
    await tab.reached('exec');
    await Bun.sleep(400);
    expect(tab.control.at(-1)?.state).toBe('agent');
    receipt.resolve();
    expect((await pending).error).toBeUndefined();
    await client.close();
    await until(() => tab.control.at(-1)?.state === 'free', 'the idle release');
  });

  test('Pi is refused while an MCP session holds, on its tools and on the operator routes', async () => {
    const base = workbench();
    const tab = await scriptedTab(base);
    const { call } = await agent(base);
    await call('observe');
    const busy = { status: 409, body: { error: 'agent_busy: carol holds control' } };
    for (const path of ['/observe', '/compile', '/exec', '/control'])
      expect(await tab.post(path)).toEqual(busy);
    for (const path of ['/pause', '/resume', '/reset', '/home', '/stop_arms', '/set_policy'])
      expect(await tab.post(path)).toEqual(busy);
    expect(tab.calls).toEqual(['take', 'observe']);
    await tab.openPty();
    const events = tab.events.length;
    await tab.post('/event', { type: 'status', running: false, toolCalls: 9 });
    await tab.post('/event', { type: 'model_select', model: 'm' });
    await until(() => tab.events.length > events, 'the forwarded event');
    expect(tab.events.slice(events)).toEqual([{ type: 'model_select', model: 'm' }]);
  });

  test('Pi takes the lease with a tool or a turn, and its operator routes take none', async () => {
    const base = workbench();
    const tab = await scriptedTab(base);
    const { call } = await agent(base);
    expect(await tab.post('/pause')).toEqual({ status: 200, body: { paused: true } });
    expect(tab.control).toEqual([]);
    expect((await tab.post('/observe')).status).toBe(200);
    expect(tab.calls).toEqual(['pause', 'observe']);
    expect(tab.control.at(-1)).toEqual({
      state: 'agent',
      holder: { kind: 'pi', name: 'pi' },
      calls: 1,
      goalMet: false,
    });
    expect(tab.events).toEqual([]);
    expect((await call('observe')).error).toBe('agent_busy: pi holds control');
    expect((await tab.post('/pause')).status).toBe(200);
  });

  test('a Pi turn holds a free tab, and its late reports do not undo a take-over', async () => {
    const base = workbench();
    const tab = await scriptedTab(base);
    await tab.openPty();
    const { call } = await agent(base);
    const report = (running: boolean) => tab.post('/event', { type: 'status', running });
    await report(true);
    expect((await call('observe')).error).toStartWith('agent_busy: ');
    expect(tab.events).toEqual([{ type: 'status', running: true }]);
    await tab.sendFor('take_control', 'operator');
    await report(true);
    expect((await tab.post('/exec')).body).toEqual({
      error: 'operator_holds_control: the operator holds control',
    });
    await report(false);
    expect(tab.control.at(-1)?.state).toBe('operator');
    // The operator starts Pi: control goes to it with no free state in between.
    await report(true);
    await until(() => tab.control.at(-1)?.state === 'agent', 'the new turn');
    expect(tab.control.slice(-2).map((control) => control.state)).toEqual(['operator', 'agent']);
  });

  test("a report of Pi's that a later one overtook is ignored", async () => {
    const base = workbench();
    const tab = await scriptedTab(base);
    await tab.openPty();
    const report = (running: boolean, seq: number) => tab.post('/event', { type: 'status', running, seq });
    await report(true, 3);
    await until(() => tab.control.at(-1)?.state === 'agent', 'the turn');
    await report(false, 5);
    await report(true, 4);
    // A hold and its release sent now are answered after anything the late report led to.
    await tab.sendFor('hold_agents', 'operator');
    await tab.sendFor('allow_agents', 'free');
    expect(tab.control.map((control) => control.state)).toEqual(['agent', 'free', 'operator', 'free']);
    expect(tab.events.map((event) => event.seq)).toEqual([3, 5]);
    // Pi's next session counts on from the time it began.
    const next = Date.now();
    await report(true, next);
    await until(() => tab.control.at(-1)?.state === 'agent', 'the turn of the next session');
    expect(tab.events.at(-1)?.seq).toBe(next);
  });

  test("Pi's next session in the same process reports with a higher seq than the last one", async () => {
    const posted: number[] = [];
    const fetched = spyOn(globalThis, 'fetch').mockImplementation((async (
      _url: string,
      init: RequestInit
    ) => {
      posted.push(JSON.parse(String(init.body)).seq);
      return Response.json({ ok: true });
    }) as unknown as typeof fetch);
    cleanups.push(() => fetched.mockRestore());
    /** Loads the extension as Pi does at its start and again on `/new`, and returns a way to report. */
    const load = () => {
      const handlers = new Map<string, (event: unknown, ctx: unknown) => void>();
      const pi = {
        on: (name: string, handler: (event: unknown, ctx: unknown) => void) => handlers.set(name, handler),
        registerTool() {},
        registerCommand() {},
        registerProvider() {},
      };
      ymirTeleopExtension(pi as unknown as Parameters<typeof ymirTeleopExtension>[0]);
      return () => handlers.get('agent_start')!({}, {});
    };
    const first = load();
    for (let i = 0; i < 3; i++) first();
    await Bun.sleep(20);
    load()();
    expect(posted).toHaveLength(4);
    expect(posted[3]!).toBeGreaterThan(Math.max(...posted.slice(0, 3)));
  });

  describe.if(detectSandboxKind() !== 'unsupported')('with Pi running', () => {
    test('a Pi that stops without reporting it gives control back, unless another one runs', async () => {
      const base = workbench({ sandbox: createSandboxSession });
      const tab = await scriptedTab(base);
      const startPi = async () => {
        const started = tab.events.length;
        const pty = await hostSocket(base, '/agent/pty', { bridge: tab.id });
        await until(() => tab.events.slice(started).some((event) => event.type === 'status'), 'Pi');
        return pty;
      };
      const first = await startPi();
      const second = await startPi();
      await tab.post('/event', { type: 'status', running: true });
      first.close();
      await Bun.sleep(500);
      expect(tab.control.at(-1)?.state).toBe('agent');
      second.close();
      await until(() => tab.control.at(-1)?.state === 'free', 'control back');
    }, 30_000);
  });

  test('a PTY socket or bridge that closes while Pi is starting spawns nothing', async () => {
    let gate: ReturnType<typeof held> | undefined;
    let entered = 0;
    let spawned = 0;
    const base = workbench({
      vlm: { baseUrl: 'http://127.0.0.1:9', model: 'm', startup: true },
      fetcher: (async () => {
        entered++;
        if (gate) await gate.answer();
        return Response.json({ data: [] });
      }) as unknown as typeof fetch,
      sandbox: (opts) => {
        spawned++;
        return idlePtySandbox(opts);
      },
    });
    const tab = await scriptedTab(base);
    const first = await tab.openPty();
    expect(spawned).toBe(1);
    await tab.post('/event', { type: 'status', running: true });
    await until(() => tab.control.at(-1)?.state === 'agent', 'Pi turn');

    // A second PTY socket closes while `startPtyForWs` awaits the VLM models.
    gate = held(null);
    const beforeSecond = entered;
    const second = await hostSocket(base, '/agent/pty', { bridge: tab.id });
    await until(() => entered > beforeSecond, 'VLM fetch for second PTY');
    second.close();
    await Bun.sleep(25);
    gate.resolve();
    await Bun.sleep(25);
    expect(spawned).toBe(1);
    // Closing the first PTY must now free the tab, proving no orphan remained in `bridge.ptys`.
    first.close();
    await until(() => tab.control.at(-1)?.state === 'free', 'control back');

    // A bridge that closes while its PTY awaits the VLM models also spawns nothing.
    const tab2 = await scriptedTab(base);
    gate = held(null);
    const beforeThird = entered;
    await hostSocket(base, '/agent/pty', { bridge: tab2.id });
    await until(() => entered > beforeThird, 'VLM fetch for third PTY');
    tab2.ws.close();
    await Bun.sleep(25);
    gate.resolve();
    await Bun.sleep(25);
    expect(spawned).toBe(1);
  });

  test('with no Pi PTY on the bridge, a status event leaves operator and free tabs unchanged', async () => {
    const base = workbench();
    const tab = await scriptedTab(base);
    await tab.post('/event', { type: 'status', running: true, seq: Date.now() + 10_000 });
    expect(tab.events).toEqual([]);
    const { call } = await agent(base);
    expect((await call('status')).error).toBeUndefined();
    expect(JSON.parse(firstText((await call('status')).result)).control.state).toBe('free');
    await tab.sendFor('hold_agents', 'operator');
    await tab.post('/event', { type: 'status', running: true, seq: Date.now() + 20_000 });
    expect(tab.control.at(-1)?.state).toBe('operator');
    expect((await call('observe')).error).toStartWith('operator_holds_control: ');
  });

  test('serves the skill, says /mcp is the Workbench, and 404s without /mcp', async () => {
    const server = serve(0);
    cleanups.push(() => server.stop(true));
    const base = new URL(server.url);
    const response = await fetch(new URL('/agent/skill.md', base));
    expect(response.headers.get('content-type')).toStartWith('text/markdown');
    expect(response.headers.get('cache-control')).toBe('no-store');
    expect(await response.text()).toBe(agentSkill(`${base.origin}/mcp`));
    const config = (await (await fetch(new URL('/agent/config', base))).json()) as { mcp: string };
    expect(config.mcp).toBe('workbench');
    const noMcp = workbench({ mcp: 'none' });
    expect((await fetch(new URL('/agent/skill.md', noMcp))).status).toBe(404);
  });
});

/** The page's panel behind a socket that the test holds, for what crosses on the wire at a take-over. */
describe('page at a take-over', () => {
  type Message = Record<string, unknown>;
  const program = {
    format: 'ymir-ir@1',
    name: 'lift',
    entry: 'lift',
    modes: { lift: { arms: [{ side: 'left', move: { delta: [0, 0, 0.03] } }] } },
  };

  async function page(options?: {
    fetchConfig?: () => Promise<Response>;
    goalMet?: () => boolean;
    onReset?: () => void;
    succeedExec?: boolean;
  }) {
    const sent: Message[] = [];
    const ptySent: Message[] = [];
    const done: string[] = [];
    const statuses: Message[] = [];
    const sockets: Socket[] = [];
    const stop = Promise.withResolvers<void>();
    const compiled = Promise.withResolvers<void>();
    class Socket {
      static readonly OPEN = 1;
      readonly url: string;
      readyState = 1;
      binaryType = 'blob';
      onmessage: (event: { data: string }) => void = () => {};
      onclose: () => void = () => {};
      constructor(url: string) {
        this.url = url;
        sockets.push(this);
      }
      send(data: string) {
        (this.url.includes('/agent/pty') ? ptySent : sent).push(JSON.parse(data));
      }
    }
    const canvasCtx = {
      save() {},
      restore() {},
      beginPath() {},
      moveTo() {},
      lineTo() {},
      stroke() {},
      fillRect() {},
      fillText() {},
      arc() {},
      drawImage() {},
      setLineDash() {},
      measureText: () => ({ width: 0 }),
    };
    const globals: Record<string, unknown> = {
      WebSocket: Socket,
      Image: class {
        onload?: () => void;
        set src(_value: string) {
          this.onload?.();
        }
      },
      requestAnimationFrame: () => 0,
      localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
      location: { protocol: 'http:', host: '127.0.0.1' },
      window: { addEventListener() {} },
      document: {
        addEventListener() {},
        hasFocus: () => false,
        createElement: () => ({
          width: 0,
          height: 0,
          getContext: () => canvasCtx,
          toDataURL: () => 'data:image/jpeg;base64,',
        }),
      },
      fetch:
        options?.fetchConfig ??
        (async () => Response.json({ available: false, token: 't', mcp: 'workbench' })),
    };
    const { AgentPanel } = await import('../src/web/agent-panel');
    for (const [name, value] of Object.entries(globals)) {
      const before = Object.getOwnPropertyDescriptor(globalThis, name);
      Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
      cleanups.push(() => {
        if (before) Object.defineProperty(globalThis, name, before);
        else Reflect.deleteProperty(globalThis, name);
      });
    }
    const teleopSide = {
      active: false,
      actual: [0.5, 0.1, 0.6],
      target: [0.5, 0.1, 0.6],
      measured: [0.5, 0.1, 0.6],
      measuredAxes: [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
      ],
      palmDir: [0, 0, -1],
      jawDir: [1, 0, 0],
      closure: 0,
      apertureM: 0.08,
      approach: 'top',
      mode: 'pinch',
      force: 'gentle',
      reachable: true,
      stopReason: 'idle',
      held: false,
      contact: false,
      slipCount: 0,
    };
    const frame = () => ({
      sample: { tick: 600 },
      playing: false,
      result: { success: options?.goalMet?.() ?? false },
      teleop: {
        left: teleopSide,
        right: teleopSide,
        execution: { id: 1, status: 'done', reason: 'reached', modeHistory: [] },
      },
    });
    const hooks = {
      getSpec: () => ({ physicsHz: 600, camera: { width: 640, height: 360, verticalFovDeg: 60 } }),
      getFrame: () => (options?.goalMet || options?.succeedExec ? frame() : undefined),
      getTableTopM: () => 0.5,
      getTaskInfo: () => ({ taskName: 'stack', prompt: 'Stack' }),
      headExposure: () => ({ jpeg: '', camera: Array(16).fill(0) }),
      play: async () => void done.push('play'),
      pause: async () => void done.push('pause'),
      reset: async () => {
        done.push('reset');
        options?.onReset?.();
      },
      sendTeleop: async () => {
        await stop.promise;
        done.push('stop');
      },
      compileIR: async () => {
        done.push('compile');
        await compiled.promise;
        return {
          ok: true,
          diagnostics: [],
          sides: ['left'],
          estimatedDurationS: 0.1,
          previewHands: {},
          resolvedCenters: {},
        };
      },
      execIR: async (_ir: unknown, _camera: unknown, _play: unknown, admit?: () => void) => {
        admit?.();
        done.push('exec');
        if (options?.succeedExec) return frame();
        throw new Error('ran');
      },
      onStatus: (st: Message) => void statuses.push(st),
      onControl() {},
      takeForAgent: async () => {},
    } as unknown as ConstructorParameters<typeof AgentPanel>[1];
    const panel = new AgentPanel({} as HTMLElement, hooks);
    const receive = (message: Message) => sockets[0]!.onmessage({ data: JSON.stringify(message) });
    let id = 0;
    const ask = async (method: string, params: unknown = {}) => {
      const mine = `call-${id++}`;
      receive({ type: 'rpc_req', id: mine, method, params });
      for (const deadline = Date.now() + 4000; Date.now() < deadline; await Bun.sleep(1)) {
        const reply = sent.find((message) => message.id === mine);
        if (reply) return reply;
      }
      throw new Error(`No reply to ${method}`);
    };
    const agentHolds = () =>
      receive({ type: 'control_state', state: 'agent', holder: { kind: 'mcp', name: 'carol' }, calls: 1 });
    const piHolds = () =>
      receive({ type: 'control_state', state: 'agent', holder: { kind: 'pi', name: 'pi' }, calls: 1 });
    const operatorHolds = () => receive({ type: 'control_state', state: 'operator', calls: 0 });
    if (!options?.fetchConfig) {
      await panel.start();
      receive({ type: 'hello', bridgeId: 'b' });
      cleanups.push(() => receive({ type: 'control_state', state: 'free', calls: 0 }));
      agentHolds();
    }
    return {
      panel,
      sockets,
      sent,
      ptySent,
      done,
      statuses,
      stop,
      compiled,
      receive,
      ask,
      agentHolds,
      piHolds,
      operatorHolds,
    };
  }

  test('refuses every call but status until the host confirms, and runs calls of a later holder', async () => {
    const { panel, sent, done, stop, compiled, ask, agentHolds, operatorHolds } = await page();
    compiled.resolve();
    const over = panel.takeOver();
    const refused = { ok: false, error: 'operator_holds_control: the operator took control of this tab' };
    expect(await ask('exec', { program })).toMatchObject(refused);
    expect(sent.some((message) => message.type === 'take_control')).toBe(false);
    stop.resolve();
    await over;
    expect(sent.at(-1)).toEqual({ type: 'take_control' });
    // The host sent this before the take-over reached it.
    agentHolds();
    for (const method of ['exec', 'control', 'play', 'reset', 'take'])
      expect(await ask(method, { program })).toMatchObject(refused);
    expect(await ask('status')).toMatchObject({ ok: true, result: { taskName: 'stack' } });
    operatorHolds();
    expect(await ask('exec', { program })).toMatchObject(refused);
    agentHolds();
    expect(await ask('exec', { program })).toMatchObject({ ok: false, error: 'ran' });
    expect(done).toEqual(['stop', 'compile', 'play', 'exec']);
  });

  test('an exec that was still compiling at the stop does not run after it', async () => {
    const { panel, done, stop, compiled, ask } = await page();
    const pending = ask('exec', { program });
    while (!done.includes('compile')) await Bun.sleep(1);
    stop.resolve();
    await panel.takeOver();
    compiled.resolve();
    expect((await pending).error).toStartWith('operator_holds_control: ');
    expect(done).toEqual(['compile', 'stop']);
  });

  test("only exec calls the page's play hook, and only after it has compiled", async () => {
    const { done, compiled, ask } = await page();
    compiled.resolve();
    for (const action of ['stop', 'home']) {
      expect(await ask('control', { action })).toMatchObject({ ok: false, error: 'ran' });
      expect(done.splice(0)).toEqual(['compile', 'exec']);
    }
    const stopProgram = { ...program, modes: { lift: { law: { kind: 'stop', side: 'both' } } } };
    expect(await ask('exec', { program: stopProgram })).toMatchObject({ ok: false, error: 'ran' });
    expect(done.splice(0)).toEqual(['compile', 'exec']);
    expect(await ask('exec', { program })).toMatchObject({ ok: false, error: 'ran' });
    expect(done).toEqual(['compile', 'play', 'exec']);
  });

  test('a stop that was still compiling at the take-over does not resume the simulation', async () => {
    const stopProgram = { ...program, modes: { lift: { law: { kind: 'stop', side: 'both' } } } };
    for (const [method, params] of [
      ['control', { action: 'stop' }],
      ['exec', { program: stopProgram }],
    ] as const) {
      const { panel, done, stop, compiled, ask } = await page();
      const pending = ask(method, params);
      while (!done.includes('compile')) await Bun.sleep(1);
      stop.resolve();
      await panel.takeOver();
      compiled.resolve();
      expect((await pending).error).toBe('ran');
      expect(done).toEqual(['compile', 'stop', 'exec']);
    }
  });

  test('a second click neither stops twice nor hands back', async () => {
    const { panel, sent, done, stop, operatorHolds } = await page();
    const said = () => sent.map(({ type }) => type).filter((type) => /control|hand|allow/.test(String(type)));
    stop.resolve();
    await Promise.all([panel.takeOver(), panel.takeOver()]);
    operatorHolds();
    await panel.takeOver();
    panel.handBack();
    panel.allowAgents();
    expect(done).toEqual(['stop']);
    expect(said()).toEqual(['take_control']);
    await Bun.sleep(1050);
    panel.handBack();
    expect(said()).toEqual(['take_control', 'hand_back']);
  });

  test('an activation during the load-time config fetch still opens the bridge', async () => {
    const configGate = Promise.withResolvers<void>();
    const { panel, sockets } = await page({
      fetchConfig: async () => {
        await configGate.promise;
        return Response.json({ available: false, token: 't', mcp: 'session' });
      },
    });
    (panel as unknown as { mounted: Promise<void> }).mounted = Promise.resolve();
    const starting = panel.start();
    const activating = panel.activate();
    configGate.resolve();
    await Promise.all([starting, activating]);
    expect(sockets.map((s) => s.url)).toEqual(['ws://127.0.0.1/agent/bridge?token=t']);
  });

  test('takeOver interrupts Pi once, Pi exit keeps MCP running, and reset clears goalMet', async () => {
    let met = true;
    const {
      panel,
      sockets,
      ptySent,
      statuses,
      stop,
      compiled,
      receive,
      ask,
      agentHolds,
      piHolds,
      operatorHolds,
    } = await page({
      goalMet: () => met,
      onReset: () => {
        met = false;
      },
      succeedExec: true,
    });
    compiled.resolve();
    stop.resolve();

    // Seed a fake PTY socket on the panel, then have Pi hold and verify double takeOver interrupts once.
    (panel as unknown as { openPty(token: string, bridgeId: string): void }).openPty!('t', 'b');
    const pty = sockets.find((s) => s.url.includes('/agent/pty'))!;
    expect(pty).toBeDefined();
    pty.onmessage({ data: JSON.stringify({ type: 'ready', sandbox: 'seatbelt' }) });
    piHolds();
    await Promise.all([panel.takeOver(), panel.takeOver()]);
    expect(ptySent).toEqual([{ type: 'signal', signal: 'SIGINT' }]);

    // External agent holds and sets running: true; Pi ending leaves running as the external agent set it.
    operatorHolds();
    agentHolds();
    receive!({ type: 'agent_event', event: { type: 'status', running: true, toolCalls: 1 } });
    expect(statuses.at(-1)?.running).toBe(true);
    pty.onmessage({ data: JSON.stringify({ type: 'exit', code: 0 }) });
    pty.onclose();
    expect(statuses.at(-1)?.running).toBe(true);

    // An exec receipt with goalMet: true sets goalMet, and reset replies with goalMet: false.
    const execReply = (await ask!('exec', { program, frames: 1 })) as {
      ok: boolean;
      error?: string;
      result: { goalMet: boolean };
    };
    expect(execReply).toMatchObject({ ok: true, result: { goalMet: true } });
    expect(statuses.at(-1)?.goalMet).toBe(true);
    expect(await ask!('reset')).toMatchObject({ ok: true, result: { reset: true, goalMet: false } });
    expect(statuses.at(-1)?.goalMet).toBe(false);
  });
});
