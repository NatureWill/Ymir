import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { inWorkbench } from '../src/host/browser';
import { root } from '../src/host/local';
import { configureRemotePolicyBrand, remotePolicyBrand } from '../src/policy/remote-policy/registry';
import push from '../examples/push.json';

// The workbench as a program that embeds it configures it: with the teacher's controls and a housing the operator
// may hide, and under a brand of its own. The module YMIR_WORKBENCH names states each in the page and its worker.
const directory = await mkdtemp(join(tmpdir(), 'ymir-features-'));
process.env.XDG_CONFIG_HOME = Bun.env.XDG_CONFIG_HOME = join(directory, 'config');
const source = (path: string) => JSON.stringify(join(root, path));
async function configured(name: string, text: string) {
  const module = join(directory, name);
  await Bun.write(module, text);
  process.env.YMIR_WORKBENCH = Bun.env.YMIR_WORKBENCH = module;
}
const pressed = (selector: string) => `${selector}[aria-pressed="true"]`;
const builtIn = ['stack-blocks', 'stack-three-blocks', 'stack-blocks-in-order'];

try {
  await configured(
    'teacher.ts',
    `import { configureWorkbench } from ${source('src/web/features.ts')};\nconfigureWorkbench({ teacher: true, housingMode: 'toggle' });\n`
  );
  await inWorkbench(async (page) => {
    const policy = () => page.evaluate(async () => (await window.ymir!.recording(undefined, { partial: true })).policy);
    const phase = (running: boolean) =>
      page.waitForFunction((r) => window.ymir!.state().sample.tick === 0 && Boolean(window.ymir!.state().phase) === r, running);
    // Evaluate offers the task's teacher beside the model policy, which stays the one it opens with.
    assert.deepEqual(
      await page.locator('#policy button').evaluateAll((choices) => choices.map((c) => (c as HTMLElement).dataset.value)),
      ['natura-1', 'teacher']
    );
    assert.equal(await page.locator('#policy').evaluate((group) => group.classList.contains('single')), false);
    await page.locator(pressed('#policy [data-value="natura-1"]')).waitFor();
    assert(await page.locator('#remote-policy-settings').isVisible());
    assert(await page.locator('#teacher-style-row').isHidden());
    // The teacher runs the task in the style the operator chooses, and the recording names the style.
    await page.locator('#policy [data-value="teacher"]').click();
    await phase(true);
    await page.locator(pressed('#policy [data-value="teacher"]')).waitFor();
    assert(await page.locator('#remote-policy-settings').isHidden());
    await page.locator(pressed('#teacher-style [data-style="baseline"]')).waitFor();
    await page.locator('#teacher-style [data-style="human"]').click();
    await page.locator(pressed('#teacher-style [data-style="human"]')).waitFor();
    await phase(true);
    await page.evaluate(() => window.ymir!.step(12));
    assert.deepEqual(await policy(), { id: 'teacher', version: 1, observation: 'privileged-state', decisionHz: 60, style: 'human' });
    await page.locator('#reset').click();
    await phase(true);
    // Another task keeps the teacher and its style, and the model policy takes the run back.
    await page.locator('#tasks [data-task="stack-three-blocks"]').click();
    await page.waitForFunction(() => window.ymir!.state().result.task === 'stack-three-blocks');
    await page.locator(pressed('#policy [data-value="teacher"]')).waitFor();
    await page.locator(pressed('#teacher-style [data-style="human"]')).waitFor();
    await page.locator('#teacher-style [data-style="baseline"]').click();
    await page.locator(pressed('#teacher-style [data-style="baseline"]')).waitFor();
    await page.evaluate(() => window.ymir!.step(12));
    assert.deepEqual(await policy(), { id: 'teacher', version: 1, observation: 'privileged-state', decisionHz: 60 });
    await page.locator('#reset').click();
    await page.locator('#policy [data-value="natura-1"]').click();
    await phase(false);
    await page.locator('#remote-policy-settings').waitFor();
    assert(await page.locator('#teacher-style-row').isHidden());
    // The task picker filters the tasks a teacher performs and marks each.
    await page.locator('#task-browse').click();
    await page.locator('#task-picker').waitFor();
    const picked = () =>
      page.locator('#task-picker-list [data-task]').evaluateAll((rows) => rows.map((r) => (r as HTMLElement).dataset.task));
    assert.equal(await page.locator('#task-picker .tpk-badge.teacher').count(), builtIn.length);
    await page.locator('#task-filters [data-filter="teacher"]').click();
    await page.locator(pressed('#task-filters [data-filter="teacher"]')).waitFor();
    assert.deepEqual((await picked()).sort(), [...builtIn].sort());
    await page.keyboard.press('Escape');
    await page.locator('#task-picker').waitFor({ state: 'hidden' });
    // A task without a teacher offers none, and one automation hands a teacher shows it chosen.
    await page.evaluate(async (task) => void (await window.ymir!.load({ ...task, id: 'untaught' }, undefined, 'natura-1')), push);
    assert(await page.locator('#policy [data-value="teacher"]').isDisabled());
    await page.evaluate(async (task) => void (await window.ymir!.load(task, undefined, 'teacher')), push);
    await phase(true);
    await page.locator(pressed('#policy [data-value="teacher"]')).waitFor();
    assert(await page.locator('#policy').isVisible());
    // The operator hides and shows the decorative housing of the Orbit view, and the choice stays in the browser.
    const orbit = () => page.evaluate(() => window.ymir!.capture('orbit').png);
    const housing = page.locator('#housing');
    assert.equal(await housing.getAttribute('aria-pressed'), 'true');
    const dressed = await orbit();
    await housing.click();
    assert.equal(await housing.getAttribute('aria-pressed'), 'false');
    assert.equal(await page.evaluate(() => localStorage.getItem('ymir-housing')), 'off');
    assert.notEqual(await orbit(), dressed);
    await housing.click();
    assert.equal(await housing.getAttribute('aria-pressed'), 'true');
    assert.equal(await orbit(), dressed);
  });

  // Another brand names the policy everywhere a person or a route meets it, on the server and in the page alike.
  const brand = { ...remotePolicyBrand() };
  const acme = { id: 'acme-1', label: 'Acme-1', aliases: ['acme-1', 'natura-1'], traceKey: 'acme1', routePrefix: '/acme-1' };
  await configured(
    'brand.ts',
    `import { configureRemotePolicyBrand } from ${source('src/policy/remote-policy/registry.ts')};\nconfigureRemotePolicyBrand(${JSON.stringify(acme)});\n`
  );
  try {
    configureRemotePolicyBrand(acme);
    await inWorkbench(async (page) => {
      const choice = page.locator('#model-policy');
      assert.deepEqual([await choice.innerText(), await choice.getAttribute('data-value')], ['Acme-1', 'acme-1']);
      // The workbench offers no teacher and always shows the housing, as it does under the default brand.
      assert.equal(await page.locator('#policy [data-value="teacher"]').count(), 0);
      assert.equal(await page.locator('#housing').count(), 0);
      // The gateway routes answer under the brand's prefix, its aliases and the neutral one.
      const config = (prefix: string) => page.evaluate(async (p) => (await fetch(p + '/config')).status, prefix);
      assert.deepEqual(await Promise.all(['/acme-1', '/natura-1', '/remote-policy', '/other'].map(config)), [200, 200, 200, 404]);
      // The page names the policy by the brand's label alone.
      await page.locator('#task-prompt').fill('');
      await page.locator('#setup-hint').waitFor();
      assert.equal(await page.locator('#setup-hint').innerText(), 'Enter a task prompt to run Acme-1.');
      const shown = await page.locator('body').innerText();
      assert(!shown.includes('Natura-1') && !shown.includes('{policy}'), 'The page names the policy by its brand');
      // Automation names the model policy by any id the brand accepts.
      for (const id of ['acme-1', 'natura-1', 'remote-policy']) {
        await page.evaluate(async ({ task, id }) => void (await window.ymir!.load(task, undefined, id)), { task: push, id });
        await page.locator('#remote-policy-settings').waitFor();
        await page.locator(pressed('#model-policy')).waitFor();
      }
    });
  } finally {
    configureRemotePolicyBrand(brand);
  }
  console.log(JSON.stringify({ features: ['teacher', 'housing toggle', 'brand'], matches: true }));
} finally {
  await rm(directory, { recursive: true, force: true });
}
