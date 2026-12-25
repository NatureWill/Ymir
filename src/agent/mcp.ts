// The teleop tools as an MCP server over Streamable HTTP. What answers them is behind `AgentBackend`.
import {
  hostHeaderValidationResponse,
  localhostAllowedHostnames,
  localhostAllowedOrigins,
  originValidationResponse,
  ProtocolError,
  ProtocolErrorCode,
  ResourceNotFoundError,
  Server,
  WebStandardStreamableHTTPServerTransport,
  type CallToolResult,
  type Tool,
} from '@modelcontextprotocol/server';
import { Value } from '@sinclair/typebox/value';
import { ManipulationIRSchema } from '../ir/schema';
import type { DriftPolicy, RuntimeReceipt } from '../task/manipulation/runtime';
import { BackendRefusal, type Holder, type LeaseSnapshot, type LeaseTool } from './lease';
import { agentSkill, mcpInstructions, runPrompt, skillUrl } from './skill';
import { receiptToContent } from './teleop-client';
import { teleopTools } from './teleop-tools';

const SESSION_IDLE_MS = 30 * 60_000;
const MAX_NAME_LENGTH = 64;
const SKILL_URI = 'ymir://skill';
const SCHEMA_URI = 'ymir://schema/ymir-ir@1';

export interface AgentStatus {
  taskName: string;
  prompt: string;
  goalMet: boolean;
  paused: boolean;
  driftPolicy: DriftPolicy;
  tableTopM: number;
  control: LeaseSnapshot;
}

export interface AgentBackend {
  capabilities(): { reset: boolean; pause: boolean };
  /** Never takes a lease. Throws `BackendRefusal` with `no_workbench` when there is nothing to ask. */
  status(): Promise<AgentStatus>;
  /** Throws `BackendRefusal` when the holder may not make this call now. */
  call(holder: Holder, tool: LeaseTool, args: Record<string, unknown>): Promise<unknown>;
  release(holder: Holder): void;
  sessionEnded(holder: Holder): void;
}

const noArguments: Tool['inputSchema'] = { type: 'object', properties: {} };

/**
 * A copy of a JSON Schema in the dialect of MCP, 2020-12, where `items` is one schema. TypeBox writes a
 * tuple in the draft-07 form, an array of schemas, and a strict client drops a tool that uses it.
 */
export function toClientSchema(schema: unknown): unknown {
  if (Array.isArray(schema)) return schema.map(toClientSchema);
  if (typeof schema !== 'object' || schema === null) return schema;
  const copy: Record<string, unknown> = Object.fromEntries(
    Object.entries(schema).map(([key, value]) => [key, toClientSchema(value)])
  );
  const members = copy.items;
  if (!Array.isArray(members)) return copy;
  const distinct = members.filter(
    (member, index) => members.findIndex((other) => Value.Equal(other, member)) === index
  );
  copy.items = distinct.length === 1 ? distinct[0] : { anyOf: distinct };
  delete copy.additionalItems;
  copy.minItems ??= members.length;
  copy.maxItems ??= members.length;
  return copy;
}

const teleopToolList: Tool[] = teleopTools.map(({ name, description, parameters }) => ({
  name,
  description,
  inputSchema: toClientSchema(parameters) as Tool['inputSchema'],
}));

function listTools(backend: AgentBackend): Tool[] {
  const can = backend.capabilities();
  const tools = [...teleopToolList];
  const add = (name: string, description: string) =>
    tools.push({ name, description, inputSchema: noArguments });
  if (can.reset) add('reset', 'Start the episode over from its initial state.');
  if (can.pause) {
    add('pause', 'Pause the simulation.');
    add('play', 'Resume the simulation.');
  }
  add(
    'status',
    'Read the task, its prompt, whether the goal is met and who holds control. Never takes control.'
  );
  add('release', 'Give control back. Call it when you are done.');
  return tools;
}

const textResult = (text: string, isError?: true): CallToolResult => ({
  content: [{ type: 'text', text }],
  ...(isError && { isError }),
});

const jsonResult = (value: unknown) => textResult(JSON.stringify(value ?? null));

/** The client's own name for itself, as one short line. */
function holderName(name = ''): string {
  const line = name.replace(/\p{Cc}/gu, '').trim();
  return [...line].slice(0, MAX_NAME_LENGTH).join('') || 'agent';
}

function hasFrames(result: unknown): result is RuntimeReceipt {
  return Array.isArray((result as RuntimeReceipt | undefined)?.frames);
}

async function callTool(
  backend: AgentBackend,
  holder: Holder,
  name: string,
  args: Record<string, unknown>
): Promise<CallToolResult> {
  if (!listTools(backend).some((tool) => tool.name === name)) {
    throw new ProtocolError(ProtocolErrorCode.InvalidParams, `Unknown tool: ${name}`);
  }
  const schema = teleopTools.find((tool) => tool.name === name)?.parameters;
  if (schema && !Value.Check(schema, args)) {
    const error = Value.Errors(schema, args).First();
    return textResult(`invalid_arguments: ${error?.path} ${error?.message}`, true);
  }
  try {
    if (name === 'status') return jsonResult(await backend.status());
    if (name === 'release') {
      backend.release(holder);
      return jsonResult({ released: true });
    }
    const result = await backend.call(holder, name as LeaseTool, args);
    return hasFrames(result) ? { content: receiptToContent(result) } : jsonResult(result);
  } catch (error) {
    // The message of a BackendRefusal is `<code>: <detail>`.
    return textResult(error instanceof Error ? error.message : String(error), true);
  }
}

async function currentGoal(backend: AgentBackend): Promise<string> {
  try {
    const status = await backend.status();
    return status.prompt || status.taskName;
  } catch (error) {
    // The prompt answers before a page is open, so that an agent can be set up first.
    if (error instanceof BackendRefusal) return 'the one that `status` reports.';
    throw error;
  }
}

export function createMcpHandler(
  backend: AgentBackend,
  options: { version: string; mcpUrl: () => string; sessionIdleMs?: number }
): { fetch(request: Request): Promise<Response>; close(): void } {
  const idleMs = options.sessionIdleMs ?? SESSION_IDLE_MS;
  const sessions = new Map<string, { handle(request: Request): Promise<Response>; close(): void }>();

  /** One agent's protocol session. It enters `sessions` when its `initialize` arrives. */
  async function openSession() {
    let idleTimer: ReturnType<typeof setTimeout> | undefined;
    let callsInFlight = 0;

    const transport = new WebStandardStreamableHTTPServerTransport({
      sessionIdGenerator: () => crypto.randomUUID(),
      onsessioninitialized: (id) => {
        sessions.set(id, session);
        restartIdleTimer();
      },
    });
    const instructions = `${mcpInstructions()}\nFull skill: ${skillUrl(options.mcpUrl())}`;
    const server = new Server(
      { name: 'ymir', version: options.version },
      { capabilities: { tools: {}, resources: {}, prompts: {} }, instructions }
    );
    const holder = (): Holder => ({
      kind: 'mcp',
      id: transport.sessionId!,
      name: holderName(server.getClientVersion()?.name),
    });
    const close = () => void server.close();
    const restartIdleTimer = () => {
      clearTimeout(idleTimer);
      if (callsInFlight === 0 && sessions.has(transport.sessionId!)) idleTimer = setTimeout(close, idleMs);
    };
    const session = {
      handle(request: Request) {
        restartIdleTimer();
        return transport.handleRequest(request);
      },
      close,
    };

    // A DELETE, idleness and `close` all end here.
    server.onclose = () => {
      clearTimeout(idleTimer);
      if (sessions.delete(transport.sessionId!)) backend.sessionEnded(holder());
    };

    server.setRequestHandler('tools/list', () => ({ tools: listTools(backend) }));
    server.setRequestHandler('tools/call', async ({ params }) => {
      callsInFlight++;
      clearTimeout(idleTimer);
      try {
        return await callTool(backend, holder(), params.name, params.arguments ?? {});
      } finally {
        callsInFlight--;
        restartIdleTimer();
      }
    });
    server.setRequestHandler('resources/list', () => ({
      resources: [
        { uri: SKILL_URI, name: 'Ymir manipulation skill', mimeType: 'text/markdown' },
        { uri: SCHEMA_URI, name: 'ymir-ir@1 JSON Schema', mimeType: 'application/json' },
      ],
    }));
    server.setRequestHandler('resources/templates/list', () => ({ resourceTemplates: [] }));
    server.setRequestHandler('resources/read', ({ params: { uri } }) => {
      if (uri === SKILL_URI) {
        return { contents: [{ uri, mimeType: 'text/markdown', text: agentSkill(options.mcpUrl()) }] };
      }
      if (uri === SCHEMA_URI) {
        const text = JSON.stringify(toClientSchema(ManipulationIRSchema));
        return { contents: [{ uri, mimeType: 'application/json', text }] };
      }
      throw new ResourceNotFoundError(uri);
    });
    server.setRequestHandler('prompts/list', () => ({
      prompts: [{ name: 'run', description: 'Carry out the current task.' }],
    }));
    server.setRequestHandler('prompts/get', async ({ params }) => {
      if (params.name !== 'run') {
        throw new ProtocolError(ProtocolErrorCode.InvalidParams, `Unknown prompt: ${params.name}`);
      }
      const text = runPrompt(await currentGoal(backend));
      return { messages: [{ role: 'user', content: { type: 'text', text } }] };
    });

    await server.connect(transport);
    return session;
  }

  return {
    async fetch(request) {
      const rejected =
        hostHeaderValidationResponse(request, localhostAllowedHostnames()) ??
        originValidationResponse(request, localhostAllowedOrigins());
      if (rejected) return rejected;
      const id = request.headers.get('mcp-session-id');
      if (id === null) return (await openSession()).handle(request);
      const session = sessions.get(id);
      if (session) return session.handle(request);
      return Response.json(
        { jsonrpc: '2.0', error: { code: -32001, message: 'Session not found' }, id: null },
        { status: 404 }
      );
    },
    close() {
      for (const session of [...sessions.values()]) session.close();
    },
  };
}
