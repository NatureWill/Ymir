import { afterAll, expect, test } from 'bun:test';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { runBatch } from '../src/host/batch';
import { localManifest } from '../src/host/local';
import pushInput from '../examples/push.json';
import pushBlock from '../assets/scenes/push-block.json';
import '../examples';

const directory = mkdtempSync(join(tmpdir(), 'ymir-batch-test-'));
afterAll(() => rmSync(directory, { recursive: true, force: true }));

test('a batch over several engines runs every episode on each and compares the others with the first', async () => {
  const spec = await localManifest();
  const file = join(directory, 'engines.json');
  const push = { ...pushInput, scene: { extends: 'workstation', objects: pushBlock.objects } };
  await Bun.write(file, JSON.stringify({ ...push, episodes: { seeds: [42, 43] } }));
  const physics = ['mujoco-native', 'mujoco-wasm'];
  const options = { run: ['--policy', 'teacher'], jobs: 4, physics, repeat: 2 };
  const summary = await runBatch([file], spec, { ...options, out: join(directory, 'engines') });
  // The engines are not a setting the runs share: each stands with its own counts.
  expect('physics' in summary).toBe(false);
  expect(summary.engines!.map((engine) => (engine.physics as { id: string }).id)).toEqual(physics);
  const [native, wasm] = summary.tasks[0].engines!;
  expect(native).toMatchObject({ physics: 'mujoco-native', episodes: 2, successes: 2 });
  expect('agreement' in native).toBe(false);
  // MuJoCo repeats itself, so each of its episodes runs once. The two builds push the block alike within millimetres.
  expect(wasm).toMatchObject({ episodes: 2, successes: 2, agreement: { compared: 2, sameVerdict: 2 } });
  expect(wasm.agreement!.largestGaps.pushM).toBeLessThan(0.01);
  expect(summary.tasks[0].results.slice(0, 2).map((r) => [r.seed, r.physics, r.repeat, r.recording])).toEqual([
    [42, 'mujoco-native', undefined, 'push-block/mujoco-native/42.json'],
    [42, 'mujoco-wasm', undefined, 'push-block/mujoco-wasm/42.json'],
  ]);
  const refused = (changed: object, field: string) =>
    expect(runBatch([file], spec, { ...options, out: join(directory, 'refused'), ...changed })).rejects.toThrow(field);
  await refused({ physics: ['mujoco-native', 'mujoco-native'] }, '/physics');
  await refused({ physics: ['bullet'] }, '/physics');
  await refused({ repeat: 0 }, '/repeat');
}, 600_000);
