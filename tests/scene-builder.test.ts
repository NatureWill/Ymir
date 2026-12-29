import { describe, expect, test } from 'bun:test';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { groundOf, localManifest, root, sceneLoader, workcellDir } from '../src/host/local';
import { instantiate, resolveTask } from '../src/task/task';
import { resolveScene, sceneGround } from '../src/sim/scene';
import {
  buildSandboxTask,
  extractSandboxObjects,
  findContainerUnder,
  findFreeSpot,
  findFreeSpotForExisting,
  listCatalogObjects,
  moveSandboxObject,
  placeInsideContainer,
  restingZ,
  rotateSandboxObject,
  toPlacement,
  validateSandboxObjects,
  type SandboxObject,
  type WorkcellObjectEntry,
} from '../src/scene/builder';
import { composeSceneWithVlm, parseSceneComposePlan, readOpenAiChatStream, runSceneAgent, type SceneAgentEvent } from '../src/scene/compose';
import type { Pose, Workcell } from '../src/sim/contract';

async function runCli(args: string[], env?: Record<string, string>) {
  const proc = Bun.spawn(['bun', 'src/host/cli.ts', ...args], {
    cwd: root,
    env: { ...Bun.env, ...env },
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

// Separated extrema of a tilted compound tool. Neither the upright minimum nor the
// lowest corner of the rotated box represents its actual point of support.
const tool: WorkcellObjectEntry = {
  name: 'test_tool',
  massKg: 0.6,
  color: '#112233',
  boundsM: [[-0.2042, -0.0653, 0.0003], [0.189, 0.0653, 0.0707]],
  joints: [{ name: 'hinge', kind: 'hinge', range: [-1, 1] }],
};
const tilted: SandboxObject = {
  name: tool.name,
  positionM: [0.52456789, -0.11234567, 0.5471],
  yawRad: 1.570212345,
  rollRad: -1.5744,
  pitchRad: 0.1305,
  joints: { hinge: 0.123456789 },
};

describe('Scene Builder pose editing', () => {
  const ground = groundOf();

  test('uses signed local minimum height, including explicit zero tilt', () => {
    expect(restingZ(tool, 0.5)).toBe(0.5002);
    expect(restingZ(tool, 0.5, 1, 0, 0)).toBe(0.5002);
    expect(restingZ(tool, 0.5, 1, 0.001, 0)).toBe(0.5003);
    expect(restingZ(tool, 0.5, tilted.yawRad, tilted.rollRad, tilted.pitchRad)).toBe(0.5901);
  });

  test('moves, rotates and repairs a tilted tool without changing its support height or joint state', async () => {
    const base = await localManifest();
    const spec = { ...base, objects: [...base.objects, tool] };
    const block: SandboxObject = { name: 'blue_block', positionM: [0.7, 0, 0.525], yawRad: 0 };
    const objects = [tilted, block];
    const moved = moveSandboxObject(objects, tool.name, [0.45, 0.1], spec, ground)!;
    expect(moved.objects).toEqual([{ ...tilted, positionM: [0.45, 0.1, 0.5471] }, block]);
    const rotated = rotateSandboxObject(objects, tool.name, 0.4567891, spec, ground, { clampXY: true })!;
    expect(rotated.objects).toEqual([{ ...tilted, yawRad: 0.4567891 }, block]);
    const repaired = findFreeSpotForExisting(objects, tool.name, [0.7, 0], spec, ground)!;
    expect(repaired[0].positionM).not.toEqual([0.7, 0, 0.5471]);
    const [x, y] = repaired[0].positionM;
    expect(repaired).toEqual([{ ...tilted, positionM: [x, y, 0.5471] }, block]);
    expect(validateSandboxObjects(repaired, spec, ground).ok).toBe(true);
    const edge = moveSandboxObject(objects, tool.name, [0, 0], spec, ground)!;
    expect(validateSandboxObjects(edge.objects, spec, ground).ok).toBe(true);
    const turn = rotateSandboxObject(edge.objects, tool.name, 0, spec, ground, { clampXY: true })!;
    expect(turn.rotated.positionM[0]).toBeGreaterThan(edge.moved.positionM[0]);
    expect(validateSandboxObjects(turn.objects, spec, ground).ok).toBe(true);
    expect(tilted.positionM).toEqual([0.52456789, -0.11234567, 0.5471]);
  });

  test('CLI --from --place and agent place_object retain the same tilted group with optional yaw', async () => {
    const base = await localManifest();
    const spec = { ...base, objects: [...base.objects, tool] };
    const follower: SandboxObject = {
      name: 'blue_block', positionM: [0.55, -0.09, 0.55555555], yawRad: 0.01234567, jitterWith: tool.name,
    };
    const objects = [tilted, follower];
    const dir = await mkdtemp(join(tmpdir(), 'ymir-tool-'));
    try {
      // Scene build only reads the catalog. Add the synthetic entry to a private copy of the registry.
      const libraries = await Bun.file(join(workcellDir, 'libraries.json')).json();
      libraries.objects.objects.push(tool);
      libraries.objects.objectParts[tool.name] = '0'.repeat(64);
      await Bun.write(join(dir, 'libraries.json'), JSON.stringify(libraries));
      await Bun.write(join(dir, 'stations.json'), Bun.file(join(workcellDir, 'stations.json')));
      const from = join(dir, 'task.json');
      await Bun.write(from, JSON.stringify(buildSandboxTask(ground, objects, spec)));
      for (const yawDeg of [undefined, 30]) {
        const yawRad = yawDeg === undefined ? tilted.yawRad : Math.PI / 6;
        const expected = moveSandboxObject(objects, tool.name, [0.6, 0.1], spec, ground, { yawRad })!.objects;
        expect(expected[0]).toEqual({ ...tilted, positionM: [0.6, 0.1, 0.5471], yawRad });
        const place = tool.name + '@0.6,0.1' + (yawDeg === undefined ? '' : ',' + yawDeg);
        const cli = await runCli(['scene', 'build', '--from', from, '--place', place], { YMIR_WORKCELL_DIR: dir });
        expect(cli.stderr).toBe('');
        expect(cli.code).toBe(0);
        expect(JSON.parse(cli.stdout).task.scene.objects).toEqual(expected);
        const updates: SandboxObject[][] = [];
        const agent = await runSceneAgent(
          { instruction: 'Move the tool', spec, ground, currentObjects: objects },
          async () => ({
            content: '',
            toolCalls: [
              { id: 'move', name: 'place_object', arguments: JSON.stringify({ name: tool.name, x: 0.6, y: 0.1, yawDeg }) },
              { id: 'remove', name: 'remove_object', arguments: JSON.stringify({ name: tool.name }) },
            ],
          }),
          { maxTurns: 1, onSceneUpdate: (next) => { updates.push(next); } },
        );
        expect(updates[0]).toEqual(expected);
        expect(agent.objects).toEqual([{ ...expected[1], jitterWith: undefined }]);
        expect(validateSandboxObjects(agent.objects, spec, ground).ok).toBe(true);
      }
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });

  test('carries followers rigidly and checks the entire group when repairing a drop', async () => {
    const spec = await localManifest();
    const leader: SandboxObject = { name: 'blue_block', positionM: [0.5, 0, 0.525], yawRad: 0 };
    const follower: SandboxObject = {
      name: 'red_block', positionM: [0.6, 0.02, 0.54], yawRad: 0.21234567, rollRad: 0.02, jitterWith: leader.name,
    };
    const obstacle: SandboxObject = { name: 'green_block', positionM: [0.8, 0.12, 0.525], yawRad: 0 };
    const objects = [follower, obstacle, leader];
    const moved = moveSandboxObject(objects, leader.name, [0.7, 0.1], spec, ground)!;
    expect(moved.objects[0].positionM[0]).toBeCloseTo(0.8, 12);
    expect(moved.objects[0].positionM[1]).toBeCloseTo(0.12, 12);
    expect(validateSandboxObjects(moved.objects, spec, ground).ok).toBe(false);
    const repaired = findFreeSpotForExisting(objects, leader.name, [0.7, 0.1], spec, ground)!;
    expect(validateSandboxObjects(repaired, spec, ground).ok).toBe(true);
    expect(repaired[0].positionM[0] - repaired[2].positionM[0]).toBeCloseTo(0.1, 12);
    expect(repaired[0].positionM[1] - repaired[2].positionM[1]).toBeCloseTo(0.02, 12);
    const rotated = rotateSandboxObject(objects, leader.name, Math.PI / 2, spec, ground)!;
    const [turned, still, pivot] = rotated.objects;
    expect(still).toBe(obstacle);
    expect(pivot).toEqual({ ...leader, yawRad: Math.PI / 2 });
    expect(turned.positionM[0]).toBeCloseTo(0.48, 12);
    expect(turned.positionM[1]).toBeCloseTo(0.1, 12);
    expect(turned.positionM[2]).toBe(0.54);
    expect(turned).toMatchObject({ jitterWith: leader.name, rollRad: 0.02, yawRad: follower.yawRad + Math.PI / 2 });
    expect(rotateSandboxObject(objects, follower.name, 1, spec, ground)!.rotated.jitterWith).toBe(leader.name);
  });

  test('detaches followers, re-seating only upright objects with neutral joints', async () => {
    const base = await localManifest();
    const spec = { ...base, objects: [...base.objects, tool] };
    const leader: SandboxObject = { name: 'blue_block', positionM: [0.5, 0, 0.525], yawRad: 0 };
    const lid: SandboxObject = { name: 'red_block', positionM: [0.5, 0, 0.575], yawRad: 0, jitterWith: leader.name };
    const detach = (obj: SandboxObject) =>
      moveSandboxObject([leader, obj], obj.name, [0.51, 0], spec, ground, { detachFromGroup: true })!;
    const upright = detach(lid);
    expect(upright.moved.jitterWith).toBeUndefined();
    expect(upright.moved.positionM[2]).toBe(0.5255);
    expect(validateSandboxObjects(upright.objects, spec, ground).ok).toBe(false);
    const leaning = detach({ ...lid, pitchRad: 0.00002 });
    expect(leaning.moved.positionM[2]).toBe(0.575);
    expect(leaning.moved.jitterWith).toBeUndefined();
    const articulated = { ...tilted, rollRad: 0, pitchRad: 0, jitterWith: leader.name };
    expect(detach(articulated).moved.positionM[2]).toBe(0.5471);
    expect(detach({ ...articulated, joints: { hinge: 0 } }).moved.positionM[2]).toBe(0.5002);
  });

  test('extracts the exact seeded start, replaces episode angles and preserves precision on export', async () => {
    const base = await localManifest();
    const spec = { ...base, objects: [...base.objects, tool] };
    const leader = { ...tilted, rollRad: 2e-8, pitchRad: -0.000023456, jitterXYM: 0.01, jitterYawRad: 0.2 };
    const follower = { name: 'blue_block', positionM: [0.51, 0.05, 0.525], jitterWith: tool.name };
    const pose: Pose = { positionM: [0.64567891, 0.01234567, 0.561234567], joints: { hinge: -0.123456789 } };
    const task = resolveTask({
      ...buildSandboxTask(ground, [], spec),
      scene: { ...ground, objects: [leader, follower] },
      episodes: [{ seed: 42 }, { seed: 43, poses: { [tool.name]: pose } }],
    }, spec);
    const extracted = extractSandboxObjects(task, 42);
    const actual = instantiate(task, 42).scene.objects;
    for (const [i, obj] of extracted.entries()) {
      expect(obj.positionM).toEqual(actual[i].positionM);
      expect(obj.yawRad).toBe(actual[i].yawRad ?? 0);
    }
    expect(extracted[0].positionM).not.toEqual(leader.positionM);
    expect(extracted[1].jitterWith).toBe(tool.name);
    expect(extractSandboxObjects(task, 43)[0]).toEqual({ name: tool.name, ...pose, yawRad: 0 });
    expect(extractSandboxObjects(task, 99)[0]).toEqual({ ...tilted, rollRad: leader.rollRad, pitchRad: leader.pitchRad });
    expect(toPlacement(extracted[0])).toEqual(extracted[0]);
    expect(toPlacement({ ...tilted, yawRad: 1e-8 }).yawRad).toBe(1e-8);
    expect(toPlacement({ ...tilted, yawRad: 1e-9 }).yawRad).toBeUndefined();
    expect(extractSandboxObjects(buildSandboxTask(ground, extracted, spec), 0)).toEqual(extracted);
  });

  test('keeps a sub-micrometer gap valid at the checkStart boundary', async () => {
    const spec = await localManifest();
    const objects: SandboxObject[] = [
      { name: 'blue_block', positionM: [0.5, 0, 0.525], yawRad: 0 },
      { name: 'red_block', positionM: [0.55002499, 0, 0.525], yawRad: 0.001 },
    ];
    expect(validateSandboxObjects(objects, spec, ground).ok).toBe(true);
    const rounded: SandboxObject = { ...objects[1], positionM: [0.55, 0, 0.525] };
    expect(validateSandboxObjects([objects[0], rounded], spec, ground).ok).toBe(false);
  });

  test('checks rotated spans in shallow trays and preserves unrelated overlapping groups', async () => {
    const base = await localManifest();
    const tray: WorkcellObjectEntry = {
      name: 'tray', massKg: 0.1, color: '#123456',
      boundsM: [[-0.05, -0.05, 0], [0.05, 0.05, 0.02]],
      interiorM: [[-0.03, -0.03, 0.005], [0.03, 0.03, 0.02]],
    };
    const spec = { ...base, objects: [...base.objects, tray] };
    const objects: SandboxObject[] = [
      { name: tray.name, positionM: [0.5, 0, 0.5], yawRad: 0 },
      { name: 'blue_block', positionM: [0.7, 0, 0.525], yawRad: Math.PI / 4 },
    ];
    expect(placeInsideContainer('blue_block', tray.name, objects, spec, ground).ok).toBe(false);
    objects[1].yawRad = 0;
    objects.push(
      { name: 'red_block', positionM: [0.8, 0, 0.525], yawRad: 0 },
      { name: 'green_block', positionM: [0.8, 0, 0.56], yawRad: 0, jitterWith: 'red_block' },
    );
    const result = placeInsideContainer('blue_block', tray.name, objects, spec, ground);
    expect(result.ok && result.objects[1].jitterWith).toBe(tray.name);
    expect(result.ok && result.objects[3].jitterWith).toBe('red_block');

    // A leader placed into a deep tray also carries its followers to the new floor.
    tray.boundsM[1][2] = 0.12;
    tray.interiorM![1][2] = 0.12;
    const group = placeInsideContainer('red_block', tray.name, objects, spec, ground);
    expect(group.ok && group.objects[3].positionM[0]).toBe(0.5);
    expect(group.ok && group.objects[3].positionM[2]).toBeCloseTo(0.5655, 12);
  });
});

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
