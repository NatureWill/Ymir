import { runTests, testFiles } from './run-tests';

function git(...args: string[]) {
  const result = Bun.spawnSync(['git', ...args]);
  if (result.exitCode !== 0) throw new Error(result.stderr.toString());
  return result.stdout.toString().split('\0').filter(Boolean);
}

function changedFiles() {
  const base = Bun.spawnSync(['git', 'merge-base', 'HEAD', 'main']);
  const revision = base.exitCode === 0 ? base.stdout.toString().trim() : 'HEAD';
  return [
    ...git('diff', '--name-only', '--no-renames', '-z', revision),
    ...git('ls-files', '--others', '--exclude-standard', '-z'),
  ];
}

// Keep narrow mappings for independent features. Shared code and unknown paths get the full suite.
const groups: [RegExp, string[]][] = [
  [/^src\/host\/(batch|motion)\.ts$/, ['batch', 'batch-engines', 'batch-cli', 'open-core', 'script']],
  [/^src\/host\/bench(-view)?\.ts$/, ['bench']],
  [/^src\/host\/e2e\.ts$|^tests\/e2e\//, ['e2e', 'bench']],
  [/^src\/host\/(build|browser|serve)\.ts$/, ['build', 'open-core', 'agent-mcp', 'remote-policy-orchestrator', 'vlm']],
  [/^src\/(policy\/remote-policy\/(?!recording|registry)|host\/(gateway|remote-policy))/, ['remote-policy', 'remote-policy-orchestrator', 'open-core']],
  [/^src\/(vlm\/|host\/vlm\.ts$)/, ['vlm', 'prompt-rewrite', 'remote-policy-orchestrator']],
  [/^src\/web\//, [
    'viewport', 'open-core', 'multi-instance', 'scene-builder', 'remote-policy', 'parts', 'playback', 'vlm', 'agent-mcp', 'build',
  ]],
  [/^src\/host\/agent-sandbox\.ts$/, ['agent-sandbox', 'agent-mcp']],
  [/^src\/scene\/builder\.ts$/, ['scene-builder', 'multi-instance']],
];

export function selectTests(paths: string[]) {
  const selected = new Set<string>();
  const available = testFiles();
  let full = false, python = false, browser = false;
  for (const path of paths) {
    if (/^(docs\/|README.*\.md$|AGENTS\.md$|LICENSE$)/.test(path)) continue;
    if (/^tests\/(.*-)?browser\.ts$/.test(path) || path === 'scripts/run-browser-tests.ts') {
      browser = true;
      continue;
    }
    if (
      /^src\/(web|render|agent|vlm|scene|policy)\//.test(path) ||
      /^src\/host\/(agent-|build|browser|serve|gateway|remote-policy|vlm|cli\.)/.test(path) ||
      path.startsWith('tests/fixtures/')
    ) browser = true;
    if (available.includes('./' + path)) selected.add('./' + path);
    else if (/^tests\/[^/]+_test\.py$/.test(path)) python = true;
    else {
      const group = groups.find(([pattern]) => pattern.test(path));
      if (!group) full = true;
      else for (const name of group[1]) selected.add(`./tests/${name}.test.ts`);
    }
  }
  return { full, files: full ? available : [...selected].sort(), python: full || python, browser };
}

if (import.meta.main) {
  const args = Bun.argv.slice(2);
  if (args.some((arg) => arg !== '--dry-run')) throw new Error('Usage: bun run test:changed [--dry-run]');
  const paths = changedFiles();
  const plan = selectTests(paths);
  console.log(JSON.stringify({ paths, ...plan }, null, 2));
  if (!args.includes('--dry-run')) {
    if (plan.files.length || plan.python) await runTests(plan.files, plan.python);
    if (plan.browser) {
      const code = await Bun.spawn([process.execPath, 'run', 'test:browser'], { stdout: 'inherit', stderr: 'inherit' }).exited;
      if (code !== 0) process.exitCode = 1;
    }
  }
}
