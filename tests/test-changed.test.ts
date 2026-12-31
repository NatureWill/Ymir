import { expect, test } from 'bun:test';
import { selectTests } from '../scripts/test-changed';

test('changed tests combine selections without running unrelated suites', () => {
  expect(selectTests(['README.md', 'docs/initial-design.md'])).toEqual({
    full: false, files: [], python: false, browser: false,
  });
  const plan = selectTests(['tests/arm.test.ts', 'src/host/batch.ts', 'tests/batch.test.ts', 'tests/catalog_test.py']);
  expect(plan.full).toBe(false);
  expect(plan.python).toBe(true);
  expect(plan.browser).toBe(false);
  expect(plan.files).toEqual([
    './tests/arm.test.ts', './tests/batch-cli.test.ts', './tests/batch-engines.test.ts',
    './tests/batch.test.ts', './tests/open-core.test.ts', './tests/script.test.ts',
  ]);
});

test('browser changes select acceptance tests and core or unknown changes run all default tests', () => {
  expect(selectTests(['tests/teleop-browser.ts']).browser).toBe(true);
  expect(selectTests(['src/web/style.css']).browser).toBe(true);
  for (const path of ['src/sim/contract.ts', 'package.json', 'src/new.ts']) {
    const plan = selectTests([path]);
    expect(plan.full && plan.python).toBe(true);
    expect(plan.files).toContain('./tests/test-changed.test.ts');
  }
});
