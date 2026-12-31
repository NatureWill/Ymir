import { readdirSync } from 'node:fs';

export async function prepareFixtures(suite: 'unit' | 'browser') {
  const libraries = ['objects:fixtures'];
  if (suite === 'unit') libraries.push('seams:seams', 'instances:instances');
  const code = await Bun.spawn(
    [
      'uv', 'run', '--locked', 'python', 'scripts/prepare_assets.py',
      ...libraries.flatMap((library) => ['--batch', 'tests/fixtures/' + library]),
    ],
    { stdout: 'inherit', stderr: 'inherit' }
  ).exited;
  if (code !== 0) throw new Error('Fixture preparation failed');
}

export async function runSuites(suites: Record<string, string[]>) {
  await Promise.all(
    Object.entries(suites).map(async ([name, command]) => {
      const start = performance.now();
      const code = await Bun.spawn(command, { stdout: 'inherit', stderr: 'inherit' }).exited;
      const elapsed = ((performance.now() - start) / 1000).toFixed(3);
      console.error(`[${name}] ${code === 0 ? 'passed' : 'failed'} in ${elapsed}s`);
      if (code !== 0) process.exitCode = 1;
    })
  );
}

export function testFiles() {
  return readdirSync('tests').filter((file) => file.endsWith('.test.ts')).sort().map((file) => './tests/' + file);
}

export async function runTests(files = testFiles(), python = true) {
  await prepareFixtures('unit');
  await runSuites({
    ...(files.length && { Bun: [process.execPath, 'test', '--parallel', '--timeout', '30000', ...files] }),
    ...(python && { Python: ['uv', 'run', '--locked', 'python', '-m', 'unittest', 'discover', '-s', 'tests', '-p', '*_test.py'] }),
  });
}

if (import.meta.main) await runTests();
