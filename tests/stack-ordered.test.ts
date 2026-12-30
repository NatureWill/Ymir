import { afterAll, beforeAll, expect, test } from 'bun:test';
import { localManifest, localPhysics } from '../src/host/local';
import { readTrace } from '../src/policy/remote-policy/recording';
import type { Workcell } from '../src/sim/contract';
import { openEpisode, replayEpisode } from '../src/task/open';
import { resolveTask } from '../src/task/task';
import type { Physics } from '../src/physics/mujoco';
import { compareRecording, readRecording } from '../src/sim/recording';
import orderedInput from '../examples/stack-ordered.json';

let spec: Workcell, world: Physics;
beforeAll(async () => {
  spec = await localManifest();
  world = await localPhysics(spec);
});
afterAll(() => world?.close());

const at = (y: number, z: number) => [0.52, y, z];
// Blue, red and green in the example's declaration order, with their positions replaced. The goal asks
// for green at the bottom, red in the middle and blue on top.
const place = (...positions: number[][]) =>
  orderedInput.scene.objects.map((object, i) => ({ ...object, positionM: positions[i] }));
// Each block is released 1 mm above the block below it.
const tower = (blue: number, red: number, green: number) => ({
  ...orderedInput,
  horizonTicks: 600,
  scene: { ...orderedInput.scene, objects: place(at(0, blue), at(0, red), at(0, green)) },
});
function run(input: unknown, capture = false) {
  const episode = openEpisode(world, resolveTask(input, spec), 42, { capture });
  episode.advance(600);
  return episode;
}

test('a tower in the requested order is stacked at rest and its recording replays', () => {
  const input = tower(0.627, 0.576, 0.525),
    task = resolveTask(input, spec);
  expect(task.success).toEqual({
    type: 'stack@1',
    objects: ['green_block', 'red_block', 'blue_block'],
    ordered: true,
    anytime: true,
  });
  const episode = run(input, true),
    r = episode.result();
  expect(r).toMatchObject({ success: true, reason: 'stacked_at_rest', orderedLevels: 3, robotGeoms: [] });
  expect(r.stableTicks).toBeGreaterThanOrEqual(60);

  const recording = readRecording(JSON.parse(JSON.stringify(episode.recording())), spec, readTrace);
  expect(recording.result.orderedLevels).toBe(3);
  const replay = replayEpisode(world, recording);
  replay.advance(600);
  expect(compareRecording(recording, replay.recording())).toMatchObject({ matches: true });
  for (const orderedLevels of [-1, 1.5, 4])
    expect(() =>
      readRecording({ ...recording, result: { ...recording.result, orderedLevels } }, spec, readTrace)
    ).toThrow('/result');
});

test('a complete tower in another order is stacked in the wrong order', () => {
  // Green, blue, red from the bottom: only the bottom level follows the goal.
  // Blue, red, green from the bottom: not even the bottom level does.
  for (const [input, levels] of [
    [tower(0.576, 0.627, 0.525), 1],
    [tower(0.525, 0.576, 0.627), 0],
  ] as const) {
    expect(run(input).result()).toMatchObject({
      success: false,
      reason: 'stacked_wrong_order',
      orderedLevels: levels,
      stableTicks: 0,
    });
    // Without `ordered`, the same tower passes in any order and reports no order.
    const { ordered: _, ...anyOrder } = input.success;
    const r = run({ ...input, success: anyOrder }).result();
    expect(r).toMatchObject({ success: true, reason: 'stacked_at_rest' });
    expect('orderedLevels' in r).toBe(false);
  }
});

test('two levels in order with the top block apart is not a tower and reports two levels', () => {
  const input = {
    ...orderedInput,
    horizonTicks: 600,
    scene: { ...orderedInput.scene, objects: place(at(-0.16, 0.525), at(0, 0.576), at(0, 0.525)) },
  };
  const episode = run(input);
  expect(episode.result()).toMatchObject({ success: false, reason: 'not_stacked', orderedLevels: 2 });
  // Red rests on green, and blue stands apart on the table.
  expect(episode.measured.objects).toMatchObject([
    { table: true, touching: [] },
    { table: false, touching: [2] },
    { table: true, touching: [1] },
  ]);
});

test('an ordered stack needs two distinct objects', () => {
  const [, , green] = orderedInput.scene.objects,
    order = (...objects: string[]) => ({
      ...orderedInput,
      success: { type: 'stack@1', objects, ordered: true },
    });
  expect(() =>
    resolveTask(
      { ...orderedInput, scene: { ...orderedInput.scene, objects: [green] }, success: { type: 'stack@1', ordered: true } },
      spec
    )
  ).toThrow('/scene/objects');
  expect(() => resolveTask(order('green_block'), spec)).toThrow('/success');
  expect(() => resolveTask(order('green_block', 'red_block', 'green_block'), spec)).toThrow('/success');
  expect(() => resolveTask(order('green_block', 'red_block'), spec)).not.toThrow();
});
