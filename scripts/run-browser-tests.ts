import { prepareFixtures, runSuites } from './run-tests';

const suites = ['browser', 'remote-policy-browser', 'features-browser', 'teleop-browser'];
const suite = Bun.argv[2];
if (suite) {
  if (!suites.includes(suite)) throw new Error(`Unknown browser suite: ${suite}`);
  // Each module awaits its assertions, browser shutdown and cleanup. Idle connections can otherwise
  // keep the child alive for minutes after the last scenario finishes.
  await import(`../tests/${suite}.ts`);
  process.exit();
} else {
  await prepareFixtures('browser');
  await runSuites(Object.fromEntries(suites.map((name) => [name, [process.execPath, import.meta.path, name]])));
}
