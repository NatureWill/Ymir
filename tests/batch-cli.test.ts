import { afterAll, expect, test } from 'bun:test';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const directory = mkdtempSync(join(tmpdir(), 'ymir-batch-test-'));
afterAll(() => rmSync(directory, { recursive: true, force: true }));
const cli = join(import.meta.dir, '../src/host/cli.ts');
const example = (name: string) => join(import.meta.dir, '../examples', name);

test('run and batch share stop-on-success seconds, policy defaults and complete-run validation', async () => {
  const invoke = (...args: string[]) => Bun.spawnSync([process.execPath, cli, ...args]);
  const result = (...args: string[]) => {
    const proc = invoke(...args);
    expect(proc.exitCode, proc.stderr.toString()).toBe(0);
    return JSON.parse(proc.stdout.toString());
  };
  const drop = example('drop.json');
  const run = (...args: string[]) => result('run', drop, ...args).episodes[0];
  const first = run('--end-after-success', '0');
  expect(first.success).toBe(true);
  expect(first.tick).toBeLessThan(600);
  expect(run('--end-after-success', '0.011').tick).toBe(first.tick + 7);
  expect(run().tick).toBe(600);
  expect(run('--end-after-success', 'off').tick).toBe(600);
  expect(result('run', example('push.json'), '--policy', 'teacher', '--end-after-success', '0').episodes[0].tick).toBe(900);
  const actions = result('run', example('push.json'), '--actions', example('push.actions.json'), '--end-after-success', '0');
  expect(actions.episodes[0].tick).toBeLessThan(900);
  const teleop = join(directory, 'hold.teleop.json');
  await Bun.write(teleop, JSON.stringify({ format: 'ymir-jog@1', steps: [] }));
  expect(run('--teleop', teleop, '--end-after-success', '0').tick).toBe(first.tick);
  const out = join(directory, 'early');
  const batch = result('batch', drop, '--out', out, '--end-after-success', '0.01');
  expect(batch.tasks[0].results[0].tick).toBe(first.tick + 6);
  const replay = result('replay', join(out, batch.tasks[0].results[0].recording));
  expect(replay.episodes[0].comparison.matches).toBe(true);
  // Check that the CLI preserves the field and exit status, and refuses invalid jobs before creating output.
  const invalid = join(directory, 'invalid');
  for (const [field, ...args] of [
    ['/jobs', 'batch', drop, '--out', invalid, '--jobs=0'],
    ['/end-after-success', 'run', drop, '--end-after-success=bad'],
    ['/end-after-success', 'run', drop, '--end-after-success=off', '--ticks', '1'],
    ['/end-after-success', 'run', drop, '--end-after-success=0', '--policy', 'natura-1', '--ticks', '1'],
  ]) {
    const proc = invoke(...args);
    expect(proc.exitCode).toBe(1);
    expect(proc.stdout.toString()).toBe('');
    expect(JSON.parse(proc.stderr.toString()).field).toBe(field);
  }
  expect(existsSync(invalid)).toBe(false);
}, 120_000);
