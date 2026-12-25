import { describe, expect, test } from 'bun:test';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { root } from '../src/host/local';
import {
  buildPromptRewriteMessages,
  runPromptRewriteAgent,
  type PromptRewriteEvent,
} from '../src/vlm/prompt-rewrite';
import { readOpenAiChatStream } from '../src/vlm/stream';

// Minimal 1x1 valid PNG pixel for offline vision payload tests.
const ONE_PIXEL_PNG_B64 =
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO7Z0s0AAAAASUVORK5CYII=';

async function runCli(args: string[]) {
  const proc = Bun.spawn(['bun', 'src/host/cli.ts', ...args], {
    cwd: root,
    stdout: 'pipe',
    stderr: 'pipe',
  });
  const [stdout, stderr, code] = await Promise.all([
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
    proc.exited,
  ]);
  return { code, stdout, stderr };
}

describe('First-frame vision Prompt Rewriter core', () => {
  test('builds multimodal messages with data URL image and runs multi-turn tool loop', async () => {
    const msgs = buildPromptRewriteMessages({
      prompt: '把红苹果放进左边的篮子里',
      imageBase64: ONE_PIXEL_PNG_B64,
      mimeType: 'image/png',
      style: 'concise',
      sceneObjects: [
        { name: 'apple', positionM: [0.52, 0.05, 0.54], isContainer: false },
        { name: 'basket', positionM: [0.55, 0.18, 0.55], isContainer: true },
      ],
    });
    expect(msgs.length).toBe(2);
    expect(Array.isArray(msgs[1].content)).toBe(true);

    const events: PromptRewriteEvent[] = [];
    let calls = 0;
    const sse = (chunks: unknown[]) =>
      new Response(
        new ReadableStream({
          start(c) {
            const enc = new TextEncoder();
            for (const ch of chunks) c.enqueue(enc.encode(`data: ${JSON.stringify(ch)}\n\n`));
            c.enqueue(enc.encode('data: [DONE]\n\n'));
            c.close();
          },
        }),
        { headers: { 'Content-Type': 'text/event-stream' } },
      );

    const result = await runPromptRewriteAgent(
      {
        prompt: '把红苹果放进左边的篮子里',
        imageBase64: ONE_PIXEL_PNG_B64,
        mimeType: 'image/png',
        style: 'concise',
        sceneObjects: [
          { name: 'apple', positionM: [0.52, 0.05, 0.54], isContainer: false },
          { name: 'basket', positionM: [0.55, 0.18, 0.55], isContainer: true },
        ],
        model: 'mock-vision',
      },
      async (_messages, _tools, callbacks) => {
        calls++;
        if (calls === 1) {
          return await readOpenAiChatStream(
            sse([
              { choices: [{ delta: { reasoning_content: 'Checking visible objects...' } }] },
              {
                choices: [
                  {
                    delta: {
                      tool_calls: [{ index: 0, id: 'tc1', function: { name: 'inspect_scene_objects', arguments: '{}' } }],
                    },
                  },
                ],
              },
            ]),
            callbacks,
          );
        }
        return await readOpenAiChatStream(
          sse([
            {
              choices: [
                {
                  delta: {
                    tool_calls: [
                      {
                        index: 0,
                        id: 'tc2',
                        function: {
                          name: 'submit_rewrite',
                          arguments: JSON.stringify({
                            status: 'ready',
                            prompt: 'Pick up the red apple and place it into the woven basket on the left, then release it.',
                            initial_scene_description: 'A red apple sits near the center and a woven basket rests on the left side of the table.',
                            primary_action_and_object: 'Place the red apple into the woven basket.',
                            left_hand_activity: 'Unspecified.',
                            right_hand_activity: 'Unspecified.',
                          }),
                        },
                      },
                    ],
                  },
                },
              ],
            },
          ]),
          callbacks,
        );
      },
      { onEvent: (ev) => events.push(ev) },
    );

    expect(calls).toBe(2);
    expect(result.status).toBe('ready');
    expect(result.prompt).toBe('Pick up the red apple and place it into the woven basket on the left, then release it.');
    expect(result.fields.initial_scene_description).toContain('red apple');
    expect(events.some((e) => e.type === 'tool_call' && e.name === 'inspect_scene_objects')).toBe(true);
    expect(events.some((e) => e.type === 'tool_call' && e.name === 'submit_rewrite')).toBe(true);
  });

  test('falls back cleanly when a model replies with raw JSON instead of tool calls', async () => {
    const result = await runPromptRewriteAgent(
      { prompt: 'Push the block', imageBase64: ONE_PIXEL_PNG_B64, style: 'dense' },
      async () => ({
        content:
          '```json\n{"status":"ready","prompt":"Approach the blue block on the tabletop and push it forward until it comes to rest.","initial_scene_description":"A single blue block rests on the tabletop.","primary_action_and_object":"Push the blue block forward."}\n```',
        toolCalls: [],
      }),
    );
    expect(result.status).toBe('ready');
    expect(result.style).toBe('dense');
    expect(result.prompt).toContain('blue block');
  });
});

describe('CLI `prompt rewrite`', () => {
  test('rewrites a task prompt using --image and writes updated task JSON with --out', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'ymir-prompt-rewrite-'));
    const imgFile = join(dir, 'head.png');
    const outFile = join(dir, 'rewritten-task.json');
    await Bun.write(imgFile, Buffer.from(ONE_PIXEL_PNG_B64, 'base64'));

    const mockServer = Bun.serve({
      port: 0,
      hostname: '127.0.0.1',
      fetch() {
        return Response.json({
          choices: [
            {
              message: {
                tool_calls: [
                  {
                    id: 'call_submit',
                    type: 'function',
                    function: {
                      name: 'submit_rewrite',
                      arguments: JSON.stringify({
                        status: 'ready',
                        prompt: 'Push the blue block at least five centimeters across the tabletop and leave it at rest.',
                        initial_scene_description: 'A blue block rests near the center of the tabletop.',
                        primary_action_and_object: 'Push the blue block across the tabletop.',
                      }),
                    },
                  },
                ],
              },
            },
          ],
        });
      },
    });

    try {
      const res = await runCli([
        'prompt',
        'rewrite',
        join(root, 'examples', 'push.json'),
        '--image',
        imgFile,
        '--prompt',
        '把蓝色方块往前推一下',
        '--style',
        'concise',
        '--base-url',
        mockServer.url.href.replace(/\/$/, ''),
        '--model',
        'mock-rewriter',
        '--out',
        outFile,
      ]);
      expect(res.code).toBe(0);
      const data = JSON.parse(res.stdout);
      expect(data.status).toBe('ready');
      expect(data.prompt).toContain('blue block');
      expect(data.out).toBe(outFile);

      const savedTask = await Bun.file(outFile).json();
      expect(savedTask.prompt).toBe(data.prompt);
      const val = await runCli(['validate', outFile]);
      expect(val.code).toBe(0);
    } finally {
      mockServer.stop(true);
      await rm(dir, { recursive: true, force: true });
    }
  });
});
