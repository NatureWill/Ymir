import { describe, expect, test } from 'bun:test';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { localManifest, root, sceneLoader } from '../src/host/local';
import { resolveScene, sceneGround } from '../src/sim/scene';
import {
  buildSandboxTask,
  findContainerUnder,
  findFreeSpot,
  listCatalogObjects,
  placeInsideContainer,
  validateSandboxObjects,
  type SandboxObject,
} from '../src/scene/builder';
import { composeSceneWithVlm, parseSceneComposePlan, readOpenAiChatStream, runSceneAgent, type SceneAgentEvent } from '../src/scene/compose';
import type { Workcell } from '../src/sim/contract';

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

describe('Scene Builder core & VLM composer', () => {
  test('lists catalog objects and places them collision-free on the tabletop', async () => {
    const spec = await localManifest();
    const found = sceneLoader(root)('workstation');
    expect(found).toBeDefined();
    const ground = sceneGround(resolveScene(found!.scene, found!.load));

    const catalog = listCatalogObjects(spec);
    expect(catalog.length).toBeGreaterThanOrEqual(3);
    expect(listCatalogObjects(spec, { search: 'blue' }).map((o) => o.name)).toContain('blue_block');

    const placed: SandboxObject[] = [];
    for (const name of ['blue_block', 'red_block', 'green_block']) {
      const entry = spec.objects.find((o) => o.name === name)!;
      const spot = findFreeSpot(entry, placed, spec, ground, [0.54, 0]);
      expect(spot).toBeDefined();
      placed.push(spot!);
    }
    expect(validateSandboxObjects(placed, spec, ground)).toEqual({ ok: true });

    const task = buildSandboxTask(ground, placed, spec, { id: 'Test Scene!', prompt: 'Stack the blocks' });
    expect(task.id).toBe('Test-Scene');
    expect(task.scene.objects.length).toBe(3);
    expect(task.prompt).toBe('Stack the blocks');
  });

  test('detects containers under cursor and places items inside shallow & deep containers', async () => {
    const baseSpec = await localManifest();
    const found = sceneLoader(root)('workstation')!;
    const ground = sceneGround(resolveScene(found.scene, found.load));

    // Synthesize a bowl-like container alongside the workcell blocks to verify generic container logic.
    const spec: Workcell = {
      ...baseSpec,
      objects: [
        ...baseSpec.objects,
        {
          name: 'test_bowl',
          massKg: 0.25,
          color: '#e5e7eb',
          boundsM: [
            [-0.08, -0.08, -0.03],
            [0.08, 0.08, 0.03],
          ],
          interiorM: [
            [-0.06, -0.06, -0.025],
            [0.06, 0.06, 0.025],
          ],
          interiorRadiusM: 0.06,
        },
      ],
    };

    expect(listCatalogObjects(spec, { category: 'container' }).map((o) => o.name)).toEqual(['test_bowl']);
    const bowl: SandboxObject = { name: 'test_bowl', positionM: [0.55, 0.0, 0.5305], yawRad: 0 };
    expect(findContainerUnder('blue_block', 0.56, 0.01, [bowl], spec)).toBe('test_bowl');
    expect(findContainerUnder('blue_block', 0.72, 0.25, [bowl], spec)).toBeUndefined();

    const placed = placeInsideContainer('blue_block', 'test_bowl', [bowl], spec, ground);
    expect(placed.ok).toBe(true);
    if (placed.ok) {
      expect(placed.objects.map((o) => o.name)).toEqual(['test_bowl', 'blue_block']);
      expect(validateSandboxObjects(placed.objects, spec, ground)).toEqual({ ok: true });
    }
  });

  test('parses VLM scene JSON, auto-repairs overlaps, and ignores hallucinated names', async () => {
    const spec = await localManifest();
    const found = sceneLoader(root)('workstation')!;
    const ground = sceneGround(resolveScene(found.scene, found.load));

    const plan = parseSceneComposePlan(
      '```json\n{"id":"pair","prompt":"Move red block beside blue block","placements":[{"name":"blue_block","x":0.54,"y":0},{"name":"red_block","x":0.54,"y":0,"yawDeg":30},{"name":"nonexistent_obj","x":0.6,"y":0.1}]}\n```',
    );
    expect(plan.placements.length).toBe(3);

    const composed = await composeSceneWithVlm(
      {
        instruction: 'Put blue and red block in the middle',
        selectedAssets: ['blue_block', 'red_block'],
        spec,
        ground,
      },
      async () =>
        JSON.stringify({
          id: 'pair-blocks',
          prompt: 'Pick up the red block and stack it onto the blue block.',
          notes: 'Centered in reach zone',
          placements: [
            { name: 'blue_block', x: 0.54, y: 0 },
            // Intentionally overlapping coordinates to verify deterministic auto-repair.
            { name: 'red_block', x: 0.54, y: 0, yawDeg: 45 },
            { name: 'hallucinated_cup', x: 0.6, y: 0.1 },
          ],
        }),
    );

    expect(composed.objects.map((o) => o.name)).toEqual(['blue_block', 'red_block']);
    expect(composed.repaired.length).toBe(1);
    expect(composed.skipped).toEqual([{ name: 'hallucinated_cup', reason: 'unknown catalog object' }]);
    expect(validateSandboxObjects(composed.objects, spec, ground)).toEqual({ ok: true });
  });

  test('runs multi-turn streaming scene agent with search_catalog and set_scene tool calls', async () => {
    const spec = await localManifest();
    const found = sceneLoader(root)('workstation')!;
    const ground = sceneGround(resolveScene(found.scene, found.load));

    const events: SceneAgentEvent[] = [];
    const liveUpdates: number[] = [];
    let callCount = 0;

    const sseResponse = (chunks: unknown[]) =>
      new Response(
        new ReadableStream({
          start(controller) {
            const enc = new TextEncoder();
            for (const c of chunks) controller.enqueue(enc.encode(`data: ${JSON.stringify(c)}\n\n`));
            controller.enqueue(enc.encode('data: [DONE]\n\n'));
            controller.close();
          },
        }),
        { headers: { 'Content-Type': 'text/event-stream' } },
      );

    const res = await runSceneAgent(
      { instruction: 'Find blocks and arrange blue and green blocks', spec, ground, model: 'mock-agent' },
      async (_messages, _tools, callbacks) => {
        callCount++;
        if (callCount === 1) {
          return await readOpenAiChatStream(
            sseResponse([
              { choices: [{ delta: { reasoning_content: 'Searching for blocks...' } }] },
              {
                choices: [
                  {
                    delta: {
                      tool_calls: [{ index: 0, id: 'c1', function: { name: 'search_catalog', arguments: '{"query":"block"}' } }],
                    },
                  },
                ],
              },
            ]),
            callbacks,
          );
        }
        if (callCount === 2) {
          return await readOpenAiChatStream(
            sseResponse([
              {
                choices: [
                  {
                    delta: {
                      tool_calls: [
                        {
                          index: 0,
                          id: 'c2',
                          function: {
                            name: 'set_scene',
                            arguments: JSON.stringify({
                              id: 'two-blocks',
                              prompt: 'Swap the blue and green blocks.',
                              notes: 'Spaced cleanly in front of robot',
                              placements: [
                                { name: 'blue_block', x: 0.52, y: 0.1 },
                                { name: 'green_block', x: 0.52, y: -0.1, yawDeg: 25 },
                              ],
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
        }
        return await readOpenAiChatStream(
          sseResponse([{ choices: [{ delta: { content: 'Done! Placed blue and green blocks.' } }] }]),
          callbacks,
        );
      },
      {
        onEvent: (ev) => events.push(ev),
        onSceneUpdate: (objs) => {
          liveUpdates.push(objs.length);
        },
      },
    );

    expect(callCount).toBe(3);
    expect(res.task.id).toBe('two-blocks');
    expect(res.prompt).toBe('Swap the blue and green blocks.');
    expect(res.objects.map((o) => o.name)).toEqual(['blue_block', 'green_block']);
    expect(liveUpdates).toEqual([2]);
    expect(events.some((e) => e.type === 'tool_call' && e.name === 'search_catalog')).toBe(true);
    expect(events.some((e) => e.type === 'tool_call' && e.name === 'set_scene')).toBe(true);
    expect(events.some((e) => e.type === 'reasoning')).toBe(true);
    expect(events.some((e) => e.type === 'done')).toBe(true);
  });
});

describe('CLI `object list` and `scene build`', () => {
  test('lists catalog objects and builds valid deterministic & VLM-composed task files', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'ymir-scene-build-'));
    const mockServer = Bun.serve({
      port: 0,
      hostname: '127.0.0.1',
      fetch() {
        return Response.json({
          choices: [
            {
              message: {
                content: JSON.stringify({
                  id: 'vlm-built',
                  prompt: 'Push the green block toward the blue block.',
                  notes: 'Placed left and right of center',
                  placements: [
                    { name: 'blue_block', x: 0.52, y: 0.08, yawDeg: 0 },
                    { name: 'green_block', x: 0.52, y: -0.08, yawDeg: 15 },
                  ],
                }),
              },
            },
          ],
        });
      },
    });
    try {
      const listRes = await runCli(['object', 'list', '--category', 'props']);
      expect(listRes.code).toBe(0);
      const listData = JSON.parse(listRes.stdout);
      expect(listData.count).toBeGreaterThanOrEqual(3);

      const detOut = join(dir, 'det-scene.json');
      const detRes = await runCli([
        'scene',
        'build',
        '--place',
        'blue_block@0.52,0.10,20',
        '--place',
        'red_block@0.58,-0.08',
        '--id',
        'det-scene',
        '--task-prompt',
        'Touch the red block',
        '--out',
        detOut,
      ]);
      expect(detRes.code).toBe(0);
      const detData = JSON.parse(detRes.stdout);
      expect(detData.valid).toBe(true);
      expect(detData.objects.length).toBe(2);

      // Generated task file must pass `sim validate`.
      const valRes = await runCli(['validate', detOut]);
      expect(valRes.code).toBe(0);

      // VLM-composed scene build via local mock OpenAI-compatible server.
      const vlmOut = join(dir, 'vlm-scene.json');
      const vlmRes = await runCli([
        'scene',
        'build',
        '--prompt',
        'Place blue and green blocks apart',
        '--objects',
        'blue_block,green_block',
        '--base-url',
        mockServer.url.href.replace(/\/$/, ''),
        '--model',
        'mock-scene-vlm',
        '--out',
        vlmOut,
      ]);
      expect(vlmRes.code).toBe(0);
      const vlmData = JSON.parse(vlmRes.stdout);
      expect(vlmData.valid).toBe(true);
      expect(vlmData.id).toBe('vlm-built');
      expect(vlmData.objects.map((o: SandboxObject) => o.name)).toEqual(['blue_block', 'green_block']);
      const vlmVal = await runCli(['validate', vlmOut]);
      expect(vlmVal.code).toBe(0);
    } finally {
      mockServer.stop(true);
      await rm(dir, { recursive: true, force: true });
    }
  });
});
