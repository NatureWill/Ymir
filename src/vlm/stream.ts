export interface AgentToolCall {
  id: string;
  name: string;
  arguments: string;
}

export interface AgentTurnOutput {
  content: string;
  reasoning?: string;
  toolCalls: AgentToolCall[];
}

// Parses either an OpenAI-compatible SSE stream (`text/event-stream`) or a non-streaming JSON
// chat-completion response into a unified turn output with reasoning, text, and tool calls.
export async function readOpenAiChatStream(
  response: Response,
  callbacks?: { onReasoning?: (delta: string) => void; onText?: (delta: string) => void },
): Promise<AgentTurnOutput> {
  const ct = (response.headers.get('content-type') ?? '').toLowerCase();
  if (!ct.includes('text/event-stream')) {
    const data = (await response.json()) as {
      choices?: {
        message?: {
          content?: string | { text?: string }[] | null;
          reasoning_content?: string;
          tool_calls?: { id?: string; function?: { name?: string; arguments?: string } }[];
        };
      }[];
      error?: { message?: string } | string;
    };
    if (data.error) {
      throw new Error(typeof data.error === 'string' ? data.error : data.error.message || 'VLM error');
    }
    const msg = data.choices?.[0]?.message;
    const rawContent = msg?.content;
    const content =
      typeof rawContent === 'string'
        ? rawContent
        : Array.isArray(rawContent)
          ? rawContent.map((p) => p?.text ?? '').join('')
          : '';
    if (msg?.reasoning_content) callbacks?.onReasoning?.(msg.reasoning_content);
    if (content) callbacks?.onText?.(content);
    const toolCalls: AgentToolCall[] = (msg?.tool_calls ?? [])
      .filter((tc) => tc.function?.name)
      .map((tc, i) => ({
        id: tc.id || `call_${i}`,
        name: tc.function!.name!,
        arguments: tc.function!.arguments ?? '{}',
      }));
    return { content, ...(msg?.reasoning_content && { reasoning: msg.reasoning_content }), toolCalls };
  }

  if (!response.body) throw new Error('Empty response stream');
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let content = '';
  let reasoning = '';
  const callsByIndex = new Map<number, { id: string; name: string; arguments: string }>();

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let nl = buffer.indexOf('\n');
    while (nl >= 0) {
      const line = buffer.slice(0, nl).trim();
      buffer = buffer.slice(nl + 1);
      nl = buffer.indexOf('\n');
      if (!line.startsWith('data:')) continue;
      const payload = line.slice(5).trim();
      if (!payload || payload === '[DONE]') continue;
      let chunk: {
        choices?: {
          delta?: {
            content?: string | null;
            reasoning_content?: string | null;
            reasoning?: string | null;
            tool_calls?: { index?: number; id?: string; function?: { name?: string; arguments?: string } }[];
          };
        }[];
        error?: { message?: string } | string;
      };
      try {
        chunk = JSON.parse(payload);
      } catch {
        continue;
      }
      if (chunk.error) {
        throw new Error(typeof chunk.error === 'string' ? chunk.error : chunk.error.message || 'VLM stream error');
      }
      const delta = chunk.choices?.[0]?.delta;
      if (!delta) continue;
      const rChunk = delta.reasoning_content ?? delta.reasoning;
      if (typeof rChunk === 'string' && rChunk) {
        reasoning += rChunk;
        callbacks?.onReasoning?.(rChunk);
      }
      if (typeof delta.content === 'string' && delta.content) {
        content += delta.content;
        callbacks?.onText?.(delta.content);
      }
      if (Array.isArray(delta.tool_calls)) {
        for (const tc of delta.tool_calls) {
          const idx = tc.index ?? 0;
          const cur = callsByIndex.get(idx) ?? { id: tc.id || `call_${idx}`, name: '', arguments: '' };
          if (tc.id) cur.id = tc.id;
          if (tc.function?.name) cur.name += tc.function.name;
          if (tc.function?.arguments) cur.arguments += tc.function.arguments;
          callsByIndex.set(idx, cur);
        }
      }
    }
  }

  const toolCalls = [...callsByIndex.entries()]
    .sort(([a], [b]) => a - b)
    .map(([, call]) => call)
    .filter((c) => c.name);
  return { content, ...(reasoning && { reasoning }), toolCalls };
}
