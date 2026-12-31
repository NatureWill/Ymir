import assert from 'node:assert/strict';
import { mkdir, mkdtemp, rm } from 'node:fs/promises';
import { join } from 'node:path';
import type { Page } from 'playwright-core';
import { inWorkbench, openWorkbenchSession } from '../src/host/browser';
import { groundOf, localManifest, localPhysics, root } from '../src/host/local';
import { isWithinReachZone, reachZoneOf } from '../src/scene/builder';
import { readTrace } from '../src/policy/remote-policy/recording';
import { canonical, policies } from '../src/sim/contract';
import type { Dynamics } from '../src/physics/backend';
import { compareRecording, readRecording } from '../src/sim/recording';
import { openEpisode } from '../src/task/open';
import { resolveTask, seedsOf } from '../src/task/task';
// The example tasks register their teachers.
import '../examples';

const directory = join(root, 'artifacts');
await mkdir(directory, { recursive: true });
const out = await mkdtemp(join(directory, 'workcell-acceptance-'));
process.env.XDG_CONFIG_HOME = Bun.env.XDG_CONFIG_HOME = join(out, 'config');
const spec = await localManifest();
const ground = groundOf();
async function cli(args: string[], ok = true) {
  const p = Bun.spawn([process.execPath, 'src/host/cli.ts', ...args], {
    cwd: root,
    stdout: 'pipe',
    stderr: 'pipe',
  });
  const [stdout, stderr, code] = await Promise.all([
    new Response(p.stdout).text(),
    new Response(p.stderr).text(),
    p.exited,
  ]);
  if (!ok) {
    assert.notEqual(code, 0);
    assert.equal(stdout, '');
    return JSON.parse(stderr);
  }
  assert.equal(code, 0, stderr);
  return JSON.parse(stdout);
}
// A recording from another engine. A second WebAssembly engine, named as the native host engine, integrates the push
// teacher, so the check needs no sidecar.
async function otherEngineRecording(path: string) {
  const [world, other] = await Promise.all([localPhysics(spec), localPhysics(spec)]);
  const dynamics = new Proxy(other, {
    get: (target, key) => {
      if (key === 'backend') return { ...target.backend, id: 'mujoco-native' };
      const value = Reflect.get(target, key, target);
      return typeof value === 'function' ? value.bind(target) : value;
    },
  }) as Dynamics;
  const task = resolveTask(await Bun.file(join(root, 'examples/push.json')).json(), spec);
  const episode = openEpisode(world, task, seedsOf(task)[0], {
    capture: true,
    policy: policies.teacher,
    horizonTicks: 3000,
    dynamics,
  });
  episode.advance(3000);
  const recording = episode.recording();
  world.close();
  other.close();
  await Bun.write(path, JSON.stringify(recording));
  return recording;
}
await using session = await openWorkbenchSession();
const results = await session.inPage(async (page) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  const sockets: string[] = [];
  // Every page opens the agent bridge as it loads.
  page.on('websocket', (socket) => {
    if (new URL(socket.url()).pathname !== '/agent/bridge') sockets.push(socket.url());
  });
  const network: string[] = [];
  page.context().on('request', (r) => network.push(r.url()));
  const origin = new URL(page.url()).origin;
  const initialResources = await page.evaluate(() =>
    performance.getEntriesByType('resource').map((e) => e.name)
  );
  assert(initialResources.every((url) => url.startsWith(origin) || url.startsWith('data:')));
  assert.equal(await page.locator('#inspector').isVisible(), false);
  await page.locator('#language').click();
  assert.equal(await page.locator('html').getAttribute('lang'), 'zh-CN');
  assert.equal(await page.locator('#tasks .task').count(), 3);
  // Evaluation runs the station's model policy, and the workbench offers no teacher. The policy row names the model
  // policy while it runs the evaluation, and Script debug puts its exit there instead.
  const modelPolicy = async () =>
    (await page.locator('#policy').isVisible()) && (await page.locator('#remote-policy-settings').isVisible());
  assert.deepEqual(
    await page
      .locator('#policy button')
      .evaluateAll((choices) => choices.map((c) => (c as HTMLElement).dataset.value)),
    ['natura-1']
  );
  assert.equal(await page.locator('#policy [data-value="teacher"]').count(), 0);
  assert(await modelPolicy());
  const editor = page.getByRole('textbox', { name: '任务指令（Prompt）' });
  const originalPrompt = (await Bun.file(join(root, 'examples/stack.json')).json()).prompt;
  assert.equal(await editor.inputValue(), originalPrompt);
  const tasks = page.locator('#tasks');
  const visibleTasks = () =>
    tasks.evaluate((list) => {
      const box = list.getBoundingClientRect();
      return [...list.querySelectorAll<HTMLButtonElement>('.task')]
        .filter((button) => {
          const row = button.getBoundingClientRect();
          return row.top >= box.top - 1 && row.bottom <= box.bottom + 1;
        })
        .map((button) => button.dataset.task);
    });
  // The workbench lists the stacking examples. The drop and the push stay examples of the CLI: neither the list nor
  // the task picker has them, and the picker names no teacher.
  const builtIn = ['stack-blocks', 'stack-three-blocks', 'stack-blocks-in-order'];
  assert.deepEqual(await visibleTasks(), builtIn);
  for (const absent of ['drop-block', 'push-block'])
    assert.equal(await page.locator(`#tasks [data-task="${absent}"]`).count(), 0);
  await page.locator('#task-browse').click();
  await page.locator('#task-picker').waitFor();
  const picked = () =>
    page.locator('#task-picker-list [data-task]').evaluateAll((rows) => rows.map((r) => (r as HTMLElement).dataset.task));
  assert.deepEqual(await picked(), builtIn);
  for (const absent of ['drop-block', 'push-block']) {
    assert.equal(await page.locator(`#task-picker [data-task="${absent}"]`).count(), 0);
    await page.locator('#task-search').fill(absent);
    await page.locator('#task-picker-empty').waitFor();
    assert.deepEqual(await picked(), []);
  }
  await page.locator('#task-search').fill('');
  await page.locator('#task-picker-list [data-task]').first().waitFor();
  assert.equal(await page.locator('#task-filters [data-filter="teacher"]').count(), 0);
  assert.equal(await page.locator('#task-picker .tpk-badge.teacher').count(), 0);
  assert(!(await page.locator('#task-picker').innerText()).includes('Teacher'));
  await page.keyboard.press('Escape');
  await page.locator('#task-picker').waitFor({ state: 'hidden' });
  const fileButton = page.locator('#open-task'),
    fileY = (await fileButton.boundingBox())!.y;
  await tasks.hover();
  await page.mouse.wheel(0, 1200);
  await page.waitForFunction(() => {
    const list = document.getElementById('tasks')!;
    return list.scrollTop + list.clientHeight >= list.scrollHeight - 1;
  });
  assert.equal((await visibleTasks()).at(-1), 'stack-blocks-in-order');
  assert.equal((await fileButton.boundingBox())!.y, fileY);
  await tasks.evaluate((list) => {
    list.scrollTop = 0;
  });
  await page.locator('label[for="task-prompt"]').click();
  assert(await editor.evaluate((field) => document.activeElement === field));
  await editor.fill('One line.');
  const shortHeight = (await editor.boundingBox())!.height;
  await editor.fill(Array(12).fill('One line.').join('\n'));
  const long = await editor.evaluate((field) => ({
    box: field.getBoundingClientRect().height,
    content: field.scrollHeight,
    line: parseFloat(getComputedStyle(field).lineHeight),
  }));
  assert(long.box > shortHeight && Math.abs(long.box - (6 * long.line + 10)) < 1 && long.content > long.box);
  await editor.fill(originalPrompt);
  // The workbench opens the stack task with the time limit its file suggests.
  assert.equal(await page.locator('#time-limit').inputValue(), '30');
  await page.locator('#replay-mode').click();
  await page.locator('#choose-record').waitFor();
  assert(await page.locator('#eval-tools').isHidden());
  assert(await page.locator('#transport').isHidden());
  await page.locator('#eval-mode').click();
  await page.locator('#eval-tools').waitFor();
  await page.screenshot({ path: join(out, 'workbench.png') });
  await page.locator('#inspect').click();
  assert.equal(await page.locator('#inspector').isVisible(), true);
  await page.screenshot({ path: join(out, 'inspector.png') });
  await page.keyboard.press('Escape');
  const stop = page.locator('#stop-on-success');
  assert(await stop.isChecked());
  // The model policy runs through its gateway, and this page has none: the hint says so and the run waits.
  assert((await page.locator('#setup-hint').innerText()).includes('sim configure'));
  assert(await page.locator('#play').isDisabled());
  assert(await page.locator('#step').isDisabled());
  // A dropped file opens an authored task, and a dropped joint actions file plays on the task that is open, in
  // Script debug: the push, which the workbench does not list, opens so with the time limit its file suggests.
  const dropFile = (input: unknown, name: string) =>
    page.evaluate(
      ({ input, name }) => {
        const transfer = new DataTransfer();
        transfer.items.add(new File([JSON.stringify(input)], name, { type: 'application/json' }));
        window.dispatchEvent(new DragEvent('drop', { dataTransfer: transfer, cancelable: true }));
      },
      { input, name }
    );
  await dropFile(await Bun.file(join(root, 'examples/push.json')).json(), 'task.json');
  await page.waitForFunction(() => window.ymir!.state().result.task === 'push-block');
  assert.equal(await page.locator('#time-limit').inputValue(), '1.5');
  assert(await modelPolicy());
  await dropFile(await Bun.file(join(root, 'examples/push.actions.json')).json(), 'actions.json');
  await page.locator('#script-mode').waitFor();
  assert(await page.locator('#policy').isHidden());
  assert(await page.locator('#remote-policy-settings').isHidden());
  await page.locator('#setup-hint').waitFor({ state: 'hidden' });
  await page.locator('#step').click();
  await page.waitForFunction(() => window.ymir!.state().sample.tick === 1);
  assert(await stop.isDisabled());
  await page.evaluate(() => window.ymir!.step(900));
  const early = await page.evaluate(() => window.ymir!.state());
  assert(early.done && early.result.success && early.sample.tick < 900);
  assert((await page.locator('#verdict').innerText()).includes('提前停止'));
  const earlyFile = join(out, 'early.json');
  const earlyDownload = page.waitForEvent('download');
  await page.locator('#export').click();
  await (await earlyDownload).saveAs(earlyFile);
  const earlyRecording = readRecording(await Bun.file(earlyFile).json(), spec, readTrace);
  assert.equal(earlyRecording.spec.horizonTicks, early.sample.tick);
  await page.locator('#record-file').setInputFiles(earlyFile);
  await page.locator('#replay-tools').waitFor();
  await page.evaluate(() => window.ymir!.step(900));
  assert(await page.evaluate(() => window.ymir!.state().comparison?.matches));
  await page.locator('#eval-mode').click();
  await page.locator('#eval-tools').waitFor();
  // Compare full-length runs with the CLI's default for non-model policies.
  await stop.uncheck();
  await page.waitForFunction(() => window.ymir!.state().sample.tick === 0);
  assert.equal(await page.evaluate(() => localStorage.getItem('ymir.stopOnSuccess')), 'false');
  await page.context().setOffline(true);
  // Leaving Script debug returns to the model policy.
  await page.locator('#script-mode').click();
  await page.locator('#policy').waitFor();
  assert(await modelPolicy());
  const cases = [];
  // Without a policy the block of the drop task falls with the robot holding still, and the push task plays its
  // joint actions file. The workbench offers no teacher: automation asks for the one a task registers.
  for (const [name, policy] of [
    ['drop', 'hold'],
    ['push', 'actions'],
    ['drop', 'teacher'],
    ['push', 'teacher'],
  ] as const) {
    const label = policy === 'teacher' ? name + '-teacher' : name;
    const file = join(root, 'examples', name + '.json'),
      actionsFile = join(root, 'examples', name + '.actions.json'),
      path = join(out, label + '-cli.json');
    const task = (await Bun.file(file).json()) as { id: string };
    const run = await cli([
      'run',
      file,
      ...(policy === 'teacher' ? ['--policy', policy] : policy === 'actions' ? ['--actions', actionsFile] : []),
      '--record',
      path,
    ]);
    const reference = await readRecording(await Bun.file(path).json(), spec, readTrace);
    assert.equal(run.episodes[0].success, true);
    assert.equal(reference.policy.id, policy);
    // Exercise the actual file-drop entry point for an authored task.
    await dropFile(task, 'task.json');
    await page.waitForFunction(
      (id) => window.ymir?.state().result.task === id && window.ymir.state().sample.tick === 0,
      task.id
    );
    assert.equal(await page.locator('#tasks [aria-current="true"]').getAttribute('data-task'), 'file:' + task.id);
    // A dropped joint actions file plays on the open task.
    if (policy === 'actions') await dropFile(await Bun.file(actionsFile).json(), 'actions.json');
    if (policy === 'teacher')
      await page.evaluate(async (input) => void (await window.ymir!.load(input, undefined, 'teacher')), task);
    await page.locator('#inspect').click();
    if (policy !== 'teacher') await page.locator('#script-debug').check();
    await page.waitForFunction((p) => {
      const frame = window.ymir!.state();
      return frame.sample.tick === 0 && Boolean(frame.phase) === (p === 'teacher');
    }, policy);
    // Script debug takes joint targets, and a teacher's run takes none.
    if (policy === 'teacher') assert(await page.locator('#apply').isDisabled());
    else await page.locator('#apply:enabled').waitFor();
    // A run automation hands a teacher shows no policy to choose, and no teacher among them.
    assert(await page.locator('#policy').isHidden());
    assert.equal(await page.locator('#policy [data-value="teacher"]').count(), 0);
    await page.keyboard.press('Escape');
    await page.locator('#step').click();
    await page.waitForFunction(() => window.ymir?.state().sample.tick === 1);
    if (name === 'push' && policy === 'teacher') {
      await page.evaluate(() => window.ymir!.step(149));
      assert.equal(await page.evaluate(() => window.ymir!.state().phase), 'push');
      await page.locator('#inspect').click();
      await page.screenshot({ path: join(out, 'teacher-push.png') });
      await page.keyboard.press('Escape');
    }
    await page.locator('#play').click();
    await page.waitForFunction(() => window.ymir?.state().done);
    // The result card offers the recording without opening the Inspector.
    const download = page.waitForEvent('download');
    await page.locator('#export').click();
    const saved = join(out, label + '-browser.json');
    await (await download).saveAs(saved);
    const web = await readRecording(await Bun.file(saved).json(), spec, readTrace);
    const cross = compareRecording(reference, web);
    assert(cross.matches, JSON.stringify(cross));
    const nativeReplay = await cli(['replay', saved]);
    assert(nativeReplay.episodes[0].comparison.matches);
    await page.locator('#record-file').setInputFiles(path);
    await page.locator('#replay-tools').waitFor();
    assert.equal(await page.locator('#record-name').innerText(), label + '-cli.json');
    assert(
      (await page.locator('#replay-meta').innerText()).includes(
        { teacher: 'Teacher', hold: '保持不动', actions: '关节动作' }[policy]
      )
    );
    assert(await page.locator('#policy').isHidden());
    await page.locator('#play').click();
    await page.waitForFunction(() => window.ymir?.state().done);
    const replay = await page.evaluate(() => window.ymir!.state().comparison);
    assert(replay?.matches);
    cases.push({
      task: task.id,
      policy: reference.policy,
      result: reference.result,
      cliVsBrowser: cross,
      cliReplayingBrowser: nativeReplay.episodes[0].comparison,
      browserReplayingCli: replay,
    });
  }
  // A recording from another engine plays back its samples: it keeps the transport, ends on the recorded verdict,
  // names the engine and claims no replay match. An ordinary recording opened next replays and matches again.
  const otherPath = join(out, 'push-teacher-other-engine.json'),
    foreign = await otherEngineRecording(otherPath);
  await page.locator('#record-file').setInputFiles(otherPath);
  await page.locator('#replay-tools').waitFor();
  await page.waitForFunction(() => window.ymir!.state().sample.tick === 0);
  await page.locator('#step').click();
  await page.waitForFunction(() => window.ymir!.state().sample.tick === 1);
  await page.locator('#reset').click();
  await page.waitForFunction(() => window.ymir!.state().sample.tick === 0);
  await page.locator('#play').click();
  await page.waitForFunction(() => window.ymir!.state().sample.tick > 0);
  const midway = await page.evaluate(() => window.ymir!.state());
  assert(midway.playing && !midway.done && midway.comparison === undefined);
  await page.waitForFunction(() => window.ymir!.state().done, undefined, { timeout: 20_000 });
  const finished = await page.evaluate(() => window.ymir!.state());
  assert.equal(finished.sample.tick, 3000);
  assert.equal(finished.comparison, undefined);
  assert.deepEqual(finished.result, foreign.result);
  assert.deepEqual(finished.sample.joints, foreign.samples.at(-1)!.joints);
  assert.equal(await page.locator('#status').getAttribute('data-state'), foreign.result.success ? 'passed' : 'failed');
  const notice = await page.locator('#verdict').innerText();
  assert(
    notice.includes(`mujoco-native（mujoco ${foreign.physics!.version}，cpu）`) && notice.includes('未在浏览器中重新仿真'),
    notice
  );
  assert(!notice.includes('轨迹与记录一致'), notice);
  await page.screenshot({ path: join(out, 'playback.png') });
  // Saving a playback returns its recording.
  const otherDownload = page.waitForEvent('download');
  await page.locator('#export').click();
  const otherSaved = join(out, 'push-teacher-other-engine-browser.json');
  await (await otherDownload).saveAs(otherSaved);
  assert.equal(
    canonical(await Bun.file(otherSaved).json()),
    canonical(await readRecording(JSON.parse(JSON.stringify(foreign)), spec, readTrace))
  );
  await page.locator('#record-file').setInputFiles(join(out, 'push-teacher-cli.json'));
  await page.waitForFunction(() => window.ymir!.state().sample.tick === 0 && !window.ymir!.state().done);
  await page.locator('#play').click();
  await page.waitForFunction(() => window.ymir?.state().done, undefined, { timeout: 60_000 });
  assert((await page.evaluate(() => window.ymir!.state().comparison))?.matches);
  assert(!(await page.locator('#verdict').innerText()).includes('mujoco-native'));
  await page.locator('#record-file').setInputFiles(join(out, 'push-cli.json'));
  await page.waitForFunction(() => window.ymir!.state().sample.tick === 0);
  assert((await page.locator('#replay-meta').innerText()).includes('关节动作'));
  assert(await page.locator('#policy').isHidden());
  await page.evaluate(() => window.ymir!.step(900));
  assert(await page.evaluate(() => window.ymir!.state().comparison?.matches));
  // Invalid drops keep the current session, including its completed recording.
  await page
    .locator('#record-file')
    .setInputFiles({ name: 'invalid.json', mimeType: 'application/json', buffer: Buffer.from('{}') });
  await page.waitForFunction(() => !document.getElementById('message')?.hidden);
  assert.equal(await page.evaluate(() => window.ymir!.state().sample.tick), 900);
  await page.locator('#eval-mode').click();
  await page.locator('#eval-tools').waitFor();
  assert(await page.evaluate(() => window.ymir!.state().done));
  // The run the evaluator opens after a teacher's takes the model policy.
  await page.locator('#tasks [data-task="stack-blocks"]').click();
  await page.waitForFunction(
    () => window.ymir!.state().result.task === 'stack-blocks' && window.ymir!.state().sample.tick === 0
  );
  assert(await modelPolicy());
  const original = await page.evaluate(() => window.ymir!.capture('head'));
  assert.equal(original.projection.renderer, 'ymir-studio@1');
  // The work surface wears its wood at tick 0, after the scene changes above, and the same in the policy's camera
  // and the operator's: a warm patch of the table in each, where the procedural surfaces before it were gray.
  const patch = (png: string, at?: [number, number]) =>
    page.evaluate(
      async ({ png, at }) => {
        const image = new Image();
        image.src = png;
        await image.decode();
        const canvas = document.createElement('canvas');
        canvas.width = image.width;
        canvas.height = image.height;
        const context = canvas.getContext('2d')!;
        context.drawImage(image, 0, 0);
        const [x, y] = at ?? [image.width / 2, image.height / 2];
        const { data } = context.getImageData(Math.round(x) - 8, Math.round(y) - 8, 16, 16);
        const mean = [0, 1, 2].map((c) => data.reduce((sum, v, i) => (i % 4 === c ? sum + v : sum), 0) / 256);
        return mean;
      },
      { png, at },
    );
  const above = await page.evaluate(() => window.ymir!.capture('orbit', { eye: [0.95, 0, 1.25], lookAt: [0.59, 0, 0.5] }));
  for (const [r, g, b] of [await patch(original.png, [224, 110]), await patch(above.png)])
    assert(r > 120 && r > g && g > b && r / b > 1.25, `The work surface is not wood: ${[r, g, b].map(Math.round)}`);
  const renderer = page.locator('#viewport-renderer');
  const active = (name: string) =>
    page.waitForFunction((value) => document.querySelector('#render-choice')?.getAttribute('data-active') === value, name);
  assert.equal(await renderer.inputValue(), 'webgl');
  assert.deepEqual(await renderer.locator('option').evaluateAll((options) =>
    options.map((o) => (o as HTMLOptionElement).value)
  ), ['webgl', 'webgpu']);
  // The FPS readout stays visible in a fixed-width slot so idle/active transitions do not shift the toolbar.
  const fpsEl = page.locator('#render-fps');
  await page.waitForFunction(() => document.getElementById('render-fps')?.textContent === '-- FPS');
  const idleBox = await page.evaluate(() => ({
    orbitX: document.getElementById('orbit')!.getBoundingClientRect().x,
    fpsWidth: document.getElementById('render-fps')!.getBoundingClientRect().width,
  }));
  assert(idleBox.fpsWidth > 0, 'FPS readout should stay visible when idle');
  // An unavailable adapter must leave the existing session usable, including after switching back.
  await page.evaluate(() => Object.defineProperty(navigator, 'gpu', { configurable: true, value: undefined }));
  await renderer.selectOption('webgpu');
  await active('gpuFallback');
  await renderer.selectOption('webgl');
  await active('webgl');
  await page.evaluate(() => Reflect.deleteProperty(navigator, 'gpu'));
  if (process.platform === 'darwin' && await page.evaluate(async () => !!(await navigator.gpu?.requestAdapter()))) {
    await renderer.selectOption('webgpu');
    await active('webgpu');
    assert(await page.locator('.gpu-view').isVisible());
    // A repeated Worker frame and a Head exposure must leave the WebGPU Orbit view intact.
    const afterExposure = await page.evaluate(async () => {
      await window.ymir!.host.advance(0);
      await window.ymir!.host.expose();
      await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
      return document.getElementById('render-choice')!.dataset.active;
    });
    assert.equal(afterExposure, 'webgpu');
    await renderer.selectOption('webgl');
    await active('webgl');
    assert(await page.locator('.gpu-view').isHidden());
  }
  assert.deepEqual(sockets, [], 'Switching viewport renderers must work without a socket');
  const afterSwitch = await page.evaluate(() => window.ymir!.capture('head'));
  assert.equal(afterSwitch.tick, original.tick);
  assert.equal(afterSwitch.png, original.png, 'Viewport renderer changed the head frame');
  const canvas = await page.locator('#canvas').boundingBox();
  assert(canvas);
  await page.mouse.move(canvas.x + canvas.width * 0.35, canvas.y + canvas.height * 0.55);
  await page.mouse.down();
  await page.mouse.move(canvas.x + canvas.width * 0.48, canvas.y + canvas.height * 0.58, { steps: 6 });
  await page.waitForFunction(() => /^\d+ FPS$/.test(document.getElementById('render-fps')?.textContent ?? ''));
  const activeBox = await page.evaluate(() => ({
    orbitX: document.getElementById('orbit')!.getBoundingClientRect().x,
    fpsWidth: document.getElementById('render-fps')!.getBoundingClientRect().width,
  }));
  assert(Math.abs(activeBox.orbitX - idleBox.orbitX) < 0.5, 'Toolbar shifted when FPS appeared');
  assert(Math.abs(activeBox.fpsWidth - idleBox.fpsWidth) < 0.5, 'FPS readout width changed');
  await page.mouse.up();
  assert(await fpsEl.isVisible());
  const afterOrbit = await page.evaluate(() => window.ymir!.capture('head'));
  assert.equal(afterOrbit.tick, original.tick);
  assert.equal(afterOrbit.png, original.png, 'Operator orbit changed the nominal head frame');
  await page.locator('#head').click();
  // Capture the physical head and torso from the front while the policy sensor is active.
  const fromFront = () => page.evaluate(() => window.ymir!.capture('orbit', {
    eye: [1.9, -1.4, 1.35], lookAt: [0.15, 0, 0.69],
  }));
  const front = await fromFront();
  assert.equal(front.projection.renderer, 'ymir-orbit@1');
  assert.notEqual(front.png, original.png);
  // The orbit view always wears the decorative housing, and no control removes it. The sensor frame never has it.
  assert.equal(await page.locator('#housing').count(), 0);
  await Bun.write(join(out, 'dressed-workcell.png'), Buffer.from(front.png.split(',')[1], 'base64'));
  const restoredHead = await page.evaluate(() => window.ymir!.capture('head'));
  assert.equal(restoredHead.png, original.png, 'Exterior or its shadow leaked into the sensor capture');
  await page.screenshot({ path: join(out, 'head-view.png') });
  await page.locator('#orbit').click();
  await page.locator('#fit').click();
  // Script debug plays the joint targets the evaluator applies.
  await page.locator('#inspect').click();
  await page.locator('#script-debug').check();
  const scriptPrompt = 'Stack the blocks, then retract the hand.';
  await editor.fill(scriptPrompt);
  await page.locator('#joint').selectOption('left_joint6');
  await page.locator('#target').fill('-0.1');
  await page.locator('#apply').click();
  assert.equal(await editor.inputValue(), scriptPrompt);
  await page.locator('#step').click();
  await page.waitForFunction(() => window.ymir?.state().sample.tick === 1);
  // The arm tracker starts its segment at the admitted target's tick and moves on the next one.
  await page.locator('#step').click();
  await page.waitForFunction(() => window.ymir?.state().sample.tick === 2);
  assert((await page.evaluate(() => window.ymir!.state().sample.targets[5])) < 0);
  await page.keyboard.press('Escape');
  // The command ghost is an operator overlay: it shows the applied target ahead of the arm. It changes the orbit view
  // and leaves the sensor frame alone.
  const views = () =>
    page.evaluate(() => [window.ymir!.capture('head').png, window.ymir!.capture('orbit').png]);
  assert.equal(await page.locator('#ghost').getAttribute('aria-pressed'), 'true');
  const ghosted = await views();
  await page.locator('#ghost').click();
  const plain = await views();
  assert.equal(plain[0], ghosted[0], 'Command ghost leaked into the sensor capture');
  assert.notEqual(plain[1], ghosted[1], 'Command ghost missing from the operator view');
  await page.locator('#ghost').click();
  assert.deepEqual(await views(), ghosted, 'Command ghost did not return');
  assert(await page.locator('#activity-canvas').isVisible());
  await page.locator('#reset').click();
  await page.waitForFunction(() => window.ymir?.state().sample.tick === 0);
  await page.locator('#script-mode').click();
  await page.locator('#policy').waitFor();
  await page.locator('#time-limit').fill('0.5');
  await page.locator('#time-limit').press('Tab');
  await page.waitForFunction(() => (document.querySelector('#progress') as HTMLProgressElement).max === 300);
  // A limit the evaluator sets lasts until another task opens, which runs for the time its own file suggests.
  await page.locator('#tasks [data-task="file:drop-block"]').click();
  await page.waitForFunction(() => window.ymir!.state().result.task === 'drop-block');
  assert.equal(await page.locator('#time-limit').inputValue(), '1');
  // The stack task without its prompt, opened from a file: it keeps the example's id and joins the list beside it.
  const { prompt, ...withoutPrompt } = await Bun.file(join(root, 'examples/stack.json')).json();
  await page
    .locator('#task-file')
    .setInputFiles({
      name: 'no-prompt.json',
      mimeType: 'application/json',
      buffer: Buffer.from(JSON.stringify(withoutPrompt)),
    });
  const chosen = (key: string) =>
    page.waitForFunction((key) => document.querySelector('#tasks [aria-current="true"]')?.getAttribute('data-task') === key, key);
  await chosen('file:stack-blocks');
  assert((await visibleTasks()).includes('file:stack-blocks'));
  // The model policy runs on a prompt, so the task waits for one.
  assert(await modelPolicy());
  await page.locator('#setup-hint').waitFor();
  assert((await page.locator('#setup-hint').innerText()).includes('任务指令'));
  assert(await page.locator('#play').isDisabled());
  assert.equal(await editor.inputValue(), '');
  assert.equal(await editor.getAttribute('aria-invalid'), 'true');
  await editor.fill('蓝'.repeat(1366));
  assert((await page.locator('#setup-hint').innerText()).includes('4,096'));
  assert(await page.locator('#step').isDisabled());
  const instruction = 'Wait for the block to land.\nKeep both hands clear.';
  await editor.fill(instruction);
  assert.equal(await editor.getAttribute('aria-invalid'), 'false');
  await page.locator('#tasks [data-task="stack-blocks"]').click();
  await chosen('stack-blocks');
  // Each task keeps the prompt the evaluator wrote for it in this tab: the built-in one has the Script debug draft.
  assert.notEqual(scriptPrompt, prompt);
  assert.equal(await editor.inputValue(), scriptPrompt);
  await page.locator('#tasks [data-task="file:stack-blocks"]').click();
  await chosen('file:stack-blocks');
  assert.equal(await editor.inputValue(), instruction);
  assert.equal(await page.locator('#time-limit').inputValue(), '30');
  await page.locator('#time-limit').fill('0.5');
  await page.locator('#time-limit').press('Tab');
  await page.waitForFunction(() => (document.querySelector('#progress') as HTMLProgressElement).max === 300);
  assert.equal(await page.locator('#tasks [aria-current="true"] .task-title').innerText(), 'stack-blocks');
  // An opened task joins this browser's list and survives a reload: the two dropped above, and this one.
  assert.equal(await page.locator('#tasks .task').count(), 6);
  const stored = JSON.parse((await page.evaluate(() => localStorage.getItem('ymir-tasks'))) ?? '[]');
  assert.deepEqual(
    stored.map((task: { id: string; prompt?: string }) => [task.id, typeof task.prompt]),
    [['drop-block', 'string'], ['push-block', 'string'], ['stack-blocks', 'undefined']]
  );
  // Script debug needs neither the gateway nor a teacher: the robot holds still for the limit the evaluator set.
  await page.locator('#inspect').click();
  await page.locator('#script-debug').check();
  await page.keyboard.press('Escape');
  await page.locator('#setup-hint').waitFor({ state: 'hidden' });
  await page.locator('#step').click();
  await page.waitForFunction(() => window.ymir!.state().sample.tick === 1);
  assert(await page.locator('#time-limit').isDisabled());
  assert(await page.locator('#replay-mode').isDisabled());
  assert.equal(await page.locator('#end-label').innerText(), '结束本轮');
  assert(await page.locator('#end-label').isVisible());
  await page.evaluate(() => window.ymir!.step(999));
  const limited = await page.evaluate(() => window.ymir!.recording());
  assert.equal(limited.spec.prompt, instruction);
  assert.equal(limited.format, 'ymir-episode@1');
  assert.equal(limited.spec.horizonTicks, 300);
  await page.locator('#replay-mode').click();
  await page.locator('#replay-tools').waitFor();
  assert.equal(await page.evaluate(() => window.ymir!.state().sample.tick), 900);
  await page.locator('#reset').click();
  await page.waitForFunction(() => window.ymir!.state().sample.tick === 0);
  await page.locator('#eval-mode').click();
  await page.locator('#eval-tools').waitFor();
  assert.equal(await page.evaluate(() => window.ymir!.state().sample.tick), 300);
  assert.equal(await page.locator('#time-limit').inputValue(), '0.5');
  await page.locator('#time-limit').fill('0');
  assert(await page.locator('#play').isDisabled());
  assert((await page.locator('#setup-hint').innerText()).includes('240'));
  await page.locator('#time-limit').fill('0.2');
  await page.locator('#play').click();
  await page.waitForFunction(() => window.ymir!.state().done && window.ymir!.state().sample.tick === 120);
  assert(await page.locator('#result').isVisible());
  // Removing the loaded task returns to the first built-in task, and removing another leaves the loaded one open.
  await page.locator('#tasks [data-remove="file:stack-blocks"]').click();
  await chosen('stack-blocks');
  await page.waitForFunction(
    () => window.ymir!.state().result.task === 'stack-blocks' && window.ymir!.state().sample.tick === 0
  );
  for (const key of ['file:drop-block', 'file:push-block']) {
    await page.locator(`#tasks [data-remove="${key}"]`).click();
    await page.locator(`#tasks [data-task="${key}"]`).waitFor({ state: 'detached' });
  }
  await chosen('stack-blocks');
  assert.deepEqual(await visibleTasks(), builtIn);
  assert.equal(await page.evaluate(() => localStorage.getItem('ymir-tasks')), '[]');
  assert(await page.locator('#result').isHidden());
  await page.locator('#sidebar-close').click();
  assert(await page.locator('#sidebar').isHidden());
  assert.equal(await page.locator('#summary').innerText(), '叠放方块');
  await page.locator('#sidebar-open').click();
  assert(await page.locator('#tasks').isVisible());
  await page.locator('#control-close').click();
  assert(await page.locator('#control-dock').isHidden());
  assert(await page.locator('#control-open').isVisible());
  await page.locator('#control-open').click();
  assert(await page.locator('#eval-tools').isVisible());
  assert.equal(network.length, 0);
  // Switching to tasks that introduce new catalog objects fetches only those objects' `.bin` files on demand.
  await page.context().setOffline(false);
  // The manipulating teacher automation asks for issues the same targets in the browser as in the CLI and reports its
  // phases.
  for (const [file, id, seconds, reason, tick, phase, label] of [
    ['stack.json', 'stack-blocks', 5, 'stacked_at_rest', 1200, 'carry', '把物体移向目标'],
  ] as const) {
    const path = join(out, id + '-teacher-cli.json');
    const limit = String(seconds);
    await cli(['run', join(root, 'examples', file), '--policy', 'teacher', '--time-limit', limit, '--record', path]);
    const reference = await readRecording(await Bun.file(path).json(), spec, readTrace);
    assert.equal(reference.result.reason, reason);
    await page.evaluate(
      async ({ input, ticks }) => void (await window.ymir!.load(input, 42, 'teacher', ticks)),
      { input: await Bun.file(join(root, 'examples', file)).json(), ticks: seconds * spec.physicsHz }
    );
    assert.equal(await page.evaluate(() => window.ymir!.state().result.task), id);
    await page.locator('#step').click();
    await page.waitForFunction(() => window.ymir!.state().sample.tick === 1);
    await page.evaluate((ticks) => window.ymir!.step(ticks), tick - 1);
    assert.equal(await page.evaluate(() => window.ymir!.state().phase), phase);
    await page.locator('#inspect').click();
    assert.equal(await page.locator('#phase').innerText(), label);
    await page.screenshot({ path: join(out, `teacher-${id}.png`) });
    await page.keyboard.press('Escape');
    await page.evaluate((ticks) => window.ymir!.step(ticks), seconds * spec.physicsHz - tick);
    const web = await readRecording(await page.evaluate(() => window.ymir!.recording()), spec, readTrace);
    const cross = compareRecording(reference, web);
    assert(cross.matches, JSON.stringify(cross));
    cases.push({
      task: reference.spec.task,
      policy: reference.policy,
      result: reference.result,
      cliVsBrowser: cross,
    });
  }
  // The built-in three-block tasks place the green block as well, and open with the model policy.
  for (const [id, title] of [
    ['stack-three-blocks', '叠三个方块'],
    ['stack-blocks-in-order', '按顺序叠方块'],
  ] as const) {
    await page.locator(`#tasks [data-task="${id}"]`).click();
    await page.waitForFunction(
      (task) => window.ymir!.state().result.task === task && window.ymir!.state().sample.tick === 0,
      id
    );
    await chosen(id);
    assert(await modelPolicy());
    assert.equal(await page.locator('#summary').innerText(), title);
    assert.equal(await page.evaluate(() => window.ymir!.state().sample.objectPoses.length), 3);
  }
  // Once loaded, the remaining tasks and UI interactions run completely offline again.
  await page.context().setOffline(true);
  // A scene file opens without a task. The robot holds still and the run ends with no verdict, which is not a failure.
  await page.locator('#task-file').setInputFiles({
    name: 'one-block.json',
    mimeType: 'application/json',
    buffer: Buffer.from(
      JSON.stringify({ extends: 'workstation', objects: [{ name: 'blue_block', positionM: [0.55, 0.17, 0.56] }] })
    ),
  });
  await page.waitForFunction(() => window.ymir!.state().result.task === 'one-block');
  // Nothing judges the scene, so it opens without the model policy.
  await page.locator('#script-mode').waitFor();
  assert(await page.locator('#policy').isHidden());
  assert(await page.locator('#remote-policy-settings').isHidden());
  await page.evaluate(() => window.ymir!.step((document.querySelector('#progress') as HTMLProgressElement).max));
  await page.waitForFunction(() => window.ymir!.state().done);
  assert.equal(await page.evaluate(() => window.ymir!.state().result.success), undefined);
  assert.equal(await page.locator('#result-title').innerText(), '已结束');
  // The operator may still hand the scene to the model policy: leaving Script debug switches to it.
  await page.locator('#reset').click();
  await page.waitForFunction(() => window.ymir!.state().sample.tick === 0);
  await page.locator('#script-mode').click();
  await page.locator('#remote-policy-settings').waitFor();
  assert(await modelPolicy());
  assert(await page.locator('#script-mode').isHidden());
  assert.equal(await page.evaluate(() => window.ymir!.state().result.task), 'one-block');
  // Simplified VLM settings dialog stores model picks in localStorage only (no URL/API key inputs) and syncs Agent picker.
  await page.locator('#settings-open').click();
  await page.locator('#settings-modal').waitFor({ state: 'visible' });
  assert.equal(await page.locator('#vlm-base-url').count(), 0);
  assert.equal(await page.locator('#vlm-api-key').count(), 0);
  await page.locator('#vlm-model').fill('qwen4-default');
  await page.locator('#vlm-role-agent').fill('qwen4-test');
  await page.locator('#vlm-save').click();
  await page.locator('#settings-close').click();
  await page.locator('#settings-modal').waitFor({ state: 'hidden' });
  assert.equal(await page.locator('#agent-model-input').inputValue(), 'qwen4-test');
  const storedVlm = await page.evaluate(() => localStorage.getItem('ymir-vlm-settings@1'));
  assert(storedVlm && JSON.parse(storedVlm).roles?.agent === 'qwen4-test');
  assert(!('apiKey' in JSON.parse(storedVlm!)) && !('baseUrl' in JSON.parse(storedVlm!)));
  assert.deepEqual(errors, []);
  // Only same-origin requests occurred, and the only workcell fetch was the one newly introduced object.
  assert(network.every((u) => u.startsWith(origin)));
  assert.deepEqual(
    network
      .map((u) => new URL(u).pathname)
      .filter((p) => p.startsWith('/workcell/'))
      .map((p) => p.replace(/^\/workcell\/[a-f0-9]{64}\//, '')),
    ['objects/green_block.bin']
  );
  // A recording selects its own installed geometry, independently of the Evaluate workspace. Each scene draws
  // only its task's objects, so the Evaluate workspace holds the recorded task.
  const shapes = () => page.evaluate(() => window.ymir!.state().poses.length / 12);
  const drop = await Bun.file(join(root, 'examples/drop.json')).json();
  await page.evaluate(async (input) => void (await window.ymir!.load(input)), drop);
  const nominalShapes = await shapes();
  const file = join(out, 'nominal.json');
  await cli(['run', 'examples/drop.json', '--station', 'nominal', '--record', file]);
  const recording = await Bun.file(file).json();
  await page.context().setOffline(true);
  try {
    const replay = await page.evaluate(async (rec) => {
      await window.ymir!.load(rec);
      await window.ymir!.step(rec.spec.horizonTicks);
      const state = window.ymir!.state();
      return { match: state.comparison?.matches, z: state.head[2], shapes: state.poses.length / 12 };
    }, recording);
    assert(replay.match);
    assert((await page.locator('#engine').textContent())?.includes('nominal / 400 mm'));
    assert(Math.abs(replay.z - spec.camera.positionM[2]) < 1e-8);
    assert.equal(replay.shapes, nominalShapes);
    await page.locator('#eval-mode').click();
    await page.locator('#eval-tools').waitFor();
    assert(Math.abs(await page.evaluate(() => window.ymir!.state().head[2]) - spec.camera.positionM[2]) < 1e-8);
    assert.equal(await shapes(), nominalShapes);
  } finally {
    await page.context().setOffline(false);
  }
  assert.deepEqual(errors, []);
  return cases;
});
// A program that embeds the workbench names a module in YMIR_WORKBENCH and its libraries in YMIR_LIBRARIES. The build
// then runs the module in the page and in the worker: the workbench lists the program's task, places its object,
// scores by its rule, and words the goal, the verdict and the measurements with its strings.
Object.assign(Bun.env, { YMIR_WORKBENCH: join(root, 'tests/fixtures/workbench.ts'), YMIR_LIBRARIES: 'fixtures' });
const extended = await inWorkbench(async (page) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  assert.equal(await page.locator('#tasks .task').count(), 4);
  const added = page.locator('#tasks .task[data-task="release-button"]');
  assert.equal(await added.innerText(), 'Leave the button alone\nButton within 1 mm');
  assert.equal(await added.getAttribute('title'), 'Leave the button alone\nLeave the sprung button with its button pressed in by at most 1 mm.');
  await added.click();
  await page.waitForFunction(() => window.ymir?.state().result.task === 'release-button');
  // The added task opens with the station's model policy, as the built-in tasks do.
  assert.equal(await page.locator('#policy [aria-pressed="true"]').getAttribute('data-value'), 'natura-1');
  assert.equal(await page.locator('#policy [data-value="teacher"]').count(), 0);
  assert(await page.locator('#remote-policy-settings').isVisible());
  await page.locator('#language').click();
  assert.equal(await added.innerText(), '不要碰按钮\n按钮压入不超过 1 毫米');
  // The robot holds still through the task's own time limit, and the button stays up on its spring.
  await page.evaluate(async (input) => void (await window.ymir!.load(input)), {
    schemaVersion: 1,
    id: 'release-button',
    robot: 'rokae-wuji',
    scene: { extends: 'workstation', objects: [{ name: 'spring_button', positionM: [0.55, 0.12, 0.55] }] },
    success: { type: 'released@1', maxPressM: 0.001 },
    episodes: { seeds: [42] },
    horizonTicks: 600,
  });
  await page.evaluate(() => window.ymir!.step(600));
  const state = await page.evaluate(() => window.ymir!.state());
  assert(state.done && state.result.success && state.result.reason === 'button_released');
  assert.equal(await page.locator('#verdict').innerText(), '按钮处于松开状态。');
  assert.match(await page.locator('#result-metric').innerText(), /^按钮压入 [\d.]+ 毫米$/);
  await page.screenshot({ path: join(out, 'extended.png') });
  assert.deepEqual(errors, []);
  return state.result;
});
delete Bun.env.YMIR_WORKBENCH;
delete Bun.env.YMIR_LIBRARIES;
// A page runs with the high glove grip, as the CLI does, unless its URL names another or turns it off. A replay takes
// the grip its recording names, whatever the page has, and leaves the page's own runs as they were.
const grippedPath = join(out, 'glove-grip-cli.json');
await cli(['run', 'examples/push.json', '--policy', 'teacher', '--record', grippedPath]);
const gripped = await readRecording(await Bun.file(grippedPath).json(), spec, readTrace);
assert.deepEqual(gripped.gloveGrip, { friction: [1.8, 0.03, 0.003], condim: 6, noslipIterations: 2 });
const pushTask = await Bun.file(join(root, 'examples/push.json')).json();
for (const gloveGrip of [undefined, gripped.gloveGrip, 'off' as const]) {
  const expected = gloveGrip === 'off' ? undefined : gripped.gloveGrip;
  await session.inPage(
    async (page) => {
      const run = async (input: unknown, policy?: 'teacher') => {
        await page.evaluate(async ({ input, policy }) => void (await window.ymir!.load(input, 42, policy)), { input, policy });
        await page.evaluate((ticks) => window.ymir!.step(ticks), gripped.spec.horizonTicks);
        return readRecording(await page.evaluate(() => window.ymir!.recording()), spec, readTrace);
      };
      const own = await run(pushTask, 'teacher');
      assert.deepEqual(own.gloveGrip, expected);
      if (expected) assert(compareRecording(gripped, own).matches);
      assert.deepEqual((await run(gripped)).gloveGrip, gripped.gloveGrip);
      assert((await page.evaluate(() => window.ymir!.state().comparison))?.matches);
      assert.equal(canonical(await run(pushTask, 'teacher')), canonical(own));
    },
    { gloveGrip }
  );
}
// Every page opens with the housing on, whatever an earlier version stored in the browser. A page that cannot load it
// opens all the same and says so, which also gives the bare robot to compare with. The sensor frame is the same in all.
await session.inPage(async (page) => {
  const views = () =>
    page.evaluate(() => ({
      front: window.ymir!.capture('orbit', { eye: [1.9, -1.4, 1.35], lookAt: [0.15, 0, 0.69] }).png,
      head: window.ymir!.capture('head').png,
    }));
  const reload = async () => {
    await page.reload();
    await page.waitForFunction(() => !!window.ymir);
  };
  const dressed = await views();
  assert(await page.locator('#message').isHidden());
  await page.evaluate(() => localStorage.setItem('ymir-housing', 'off'));
  await reload();
  assert.equal(await page.evaluate(() => localStorage.getItem('ymir-housing')), 'off');
  const stale = await views();
  assert.equal(stale.front, dressed.front, 'A stale preference changed the operator view');
  assert.equal(stale.head, dressed.head);
  await page.route('**/housing/*', (route) => route.abort());
  await reload();
  assert(await page.locator('#message').isVisible(), 'A housing that failed to load was not reported');
  const bare = await views();
  assert.notEqual(bare.front, dressed.front, 'Housing missing from the operator view');
  assert.equal(bare.head, dressed.head, 'Housing leaked into the sensor capture');
  await Bun.write(join(out, 'hardware-workcell.png'), Buffer.from(bare.front.split(',')[1], 'base64'));
});
// The Scene Builder places one more instance of a catalog object at each click of its card and at each drop of it on
// the stage. The card counts the instances on the table, the list tells them apart, and every view draws them.
const instances = await session.inPage(async (page) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  const count = () => page.evaluate(() => window.ymir!.state().sample.objectPoses.length);
  const holds = (n: number) => page.waitForFunction((n) => window.ymir!.state().sample.objectPoses.length === n, n);
  // The share of a view's pixels that are the red of the block.
  const red = (mode: 'head' | 'orbit') =>
    page.evaluate(async (mode) => {
      const image = new Image();
      image.src = window.ymir!.capture(mode).png;
      await image.decode();
      const canvas = document.createElement('canvas');
      canvas.width = image.width;
      canvas.height = image.height;
      const context = canvas.getContext('2d')!;
      context.drawImage(image, 0, 0);
      const { data } = context.getImageData(0, 0, canvas.width, canvas.height);
      let found = 0;
      for (let i = 0; i < data.length; i += 4) if (data[i] > 110 && data[i + 1] < 90 && data[i + 2] < 90 && data[i] > 2 * data[i + 1]) found++;
      return found / (data.length / 4);
    }, mode);
  await page.locator('#scene-builder-open').click();
  await page.locator('#scene-builder-pane').waitFor();
  await page.locator('#sb-clear').click();
  await holds(0);
  assert.equal(await page.locator('#sb-placed-count').innerText(), '0');
  const bare = await red('head');
  const card = page.locator('#sb-grid .sb-card[data-object="red_block"]'),
    badge = card.locator('.sb-card-count'),
    label = await card.locator('.sb-card-name').innerText(),
    listed = () => page.locator('#sb-placed-list .sb-placed-select').allInnerTexts();
  assert(await badge.isHidden());
  assert.equal(await card.getAttribute('data-placed'), 'false');
  await card.click();
  await holds(1);
  assert(await badge.isVisible());
  assert.equal(await badge.innerText(), '×1');
  // One instance of an asset has the asset's label.
  assert.deepEqual(await listed(), [label]);
  assert.equal(await page.locator('#sb-sel-name').innerText(), label);
  const one = await red('head');
  assert(one > bare + 0.001, 'The block is missing from the head view');
  // A second click places a second instance, and selects it. It does not select the first.
  await card.click();
  await holds(2);
  assert.equal(await badge.innerText(), '×2');
  assert.equal(await badge.getAttribute('data-count'), '2');
  assert.equal(await card.getAttribute('data-placed'), 'true');
  assert.deepEqual(await listed(), [`${label} #1`, `${label} #2`]);
  assert.equal(await page.locator('#sb-sel-name').innerText(), `${label} #2`);
  assert.equal(await page.locator('#sb-placed-count').innerText(), '2');
  assert.deepEqual(
    await page.locator('#sb-placed-list [data-select-obj]').evaluateAll((chips) => chips.map((c) => (c as HTMLElement).dataset.selectObj)),
    ['red_block', 'red_block_2']
  );
  // The other cards count nothing.
  assert(await page.locator('#sb-grid .sb-card[data-object="blue_block"] .sb-card-count').isHidden());
  // Both stand on the table, apart, and both are drawn.
  const poses = await page.evaluate(() => window.ymir!.state().sample.objectPoses);
  assert(Math.hypot(poses[0][0] - poses[1][0], poses[0][1] - poses[1][1]) > 0.05);
  for (const pose of poses) assert(Math.abs(pose[2] - 0.5255) < 2e-3);
  const two = await red('head');
  assert(two > bare + 1.5 * (one - bare), `The second instance is missing from the head view: ${one} then ${two}`);
  assert((await red('orbit')) > 0);
  await Bun.write(
    join(out, 'scene-builder-instances.png'),
    Buffer.from((await page.evaluate(() => window.ymir!.capture('head').png)).split(',')[1], 'base64')
  );
  // A card dropped on the stage places one more, whatever the table holds of it.
  await page.evaluate(() => {
    const transfer = new DataTransfer(),
      stage = document.getElementById('stage')!,
      box = stage.getBoundingClientRect(),
      at = { clientX: box.left + box.width / 2, clientY: box.top + box.height / 2 };
    document
      .querySelector('#sb-grid .sb-card[data-object="red_block"]')!
      .dispatchEvent(new DragEvent('dragstart', { bubbles: true, dataTransfer: transfer }));
    stage.dispatchEvent(new DragEvent('dragover', { bubbles: true, cancelable: true, dataTransfer: transfer, ...at }));
    stage.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: transfer, ...at }));
  });
  await holds(3);
  assert.equal(await badge.innerText(), '×3');
  assert.deepEqual(await listed(), [`${label} #1`, `${label} #2`, `${label} #3`]);
  // Removing the first leaves the others their names, and the next click takes the free one.
  await page.locator('#sb-placed-list [data-remove-obj="red_block"]').click();
  await holds(2);
  assert.equal(await badge.innerText(), '×2');
  assert.deepEqual(await listed(), [`${label} #1`, `${label} #2`]);
  await page.locator('#sb-grid .sb-card[data-object="blue_block"]').click();
  await holds(3);
  await card.click();
  await holds(4);
  assert.equal(await count(), 4);
  assert(await page.locator('#message').isHidden());
  // The scene the workbench runs names each instance and its asset, and its recording keeps them. The built scene has
  // the model policy, which owns the clock, so Script debug steps it here.
  assert(await page.locator('#script-mode').isHidden());
  await page.locator('#inspect').click();
  await page.locator('#script-debug').check();
  await page.locator('#script-mode').waitFor();
  await page.keyboard.press('Escape');
  await page.evaluate(() => window.ymir!.step(120));
  const recording = await page.evaluate(() => window.ymir!.recording(undefined, { partial: true }));
  const placed = recording.spec.scene.objects.map((o) => [o.name, o.asset ?? null]);
  assert.deepEqual(placed, [
    ['red_block_2', 'red_block'],
    ['red_block_3', 'red_block'],
    ['blue_block', null],
    ['red_block', null],
  ]);
  assert(recording.samples.at(-1)!.objectPoses.every((pose) => Math.abs(pose[2] - 0.525) < 2e-3));
  assert.deepEqual(errors, []);
  return { placed, redShare: { bare, one, two } };
});
// The Scene Builder draws the arms' reach zone as a dashed box in the Orbit view while it is open. The Head camera never
// sees it, and the operator may still place an object outside it.
const reachZone = await session.inPage(async (page) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  const views = () =>
    page.evaluate(() => ({
      orbit: window.ymir!.capture('orbit', { eye: [1.5, 0, 1.6], lookAt: [0.5, 0, 0.5] }).png,
      head: window.ymir!.capture('head').png,
    }));
  const holds = (n: number) => page.waitForFunction((n) => window.ymir!.state().sample.objectPoses.length === n, n);
  const closed = await views();
  await page.locator('#scene-builder-open').click();
  await page.locator('#scene-builder-pane').waitFor();
  const open = await views();
  assert.notEqual(open.orbit, closed.orbit, 'The reach zone is missing from the Orbit view');
  assert.equal(open.head, closed.head, 'The reach zone leaked into the head capture');
  // The live Head viewport leaves it out as well, and it is back with the Orbit view.
  await page.locator('#head').click();
  assert.equal((await views()).head, closed.head);
  await page.locator('#orbit').click();
  assert.equal((await views()).orbit, open.orbit);
  await page.locator('#sb-back').click();
  const after = await views();
  assert.equal(after.orbit, closed.orbit, 'The reach zone outlived the Scene Builder');
  assert.equal(after.head, closed.head);

  await page.locator('#scene-builder-open').click();
  await page.locator('#sb-clear').click();
  await holds(0);
  assert.equal(await page.locator('#sb-status').isVisible(), false);
  // A click places the object within reach.
  await page.locator('#sb-grid .sb-card[data-object="blue_block"]').click();
  await holds(1);
  assert(isWithinReachZone((await page.evaluate(() => window.ymir!.state().sample.objectPoses[0])).slice(0, 2) as [number, number], ground));
  assert.equal(await page.locator('#sb-status').isVisible(), false);
  // A drop lands where the operator lets go: here at the first point of the stage's middle row that the hint names.
  const hint = 'Outside arm reach zone (still allowed)';
  const dropped = await page.evaluate((hint) => {
    const transfer = new DataTransfer(),
      stage = document.getElementById('stage')!,
      box = stage.getBoundingClientRect();
    const send = (type: string, x: number) =>
      stage.dispatchEvent(
        new DragEvent(type, { bubbles: true, cancelable: true, dataTransfer: transfer, clientX: x, clientY: box.top + box.height / 2 })
      );
    document
      .querySelector('#sb-grid .sb-card[data-object="red_block"]')!
      .dispatchEvent(new DragEvent('dragstart', { bubbles: true, dataTransfer: transfer }));
    for (let share = 0.5; share < 1; share += 0.02) {
      const x = box.left + box.width * share;
      send('dragover', x);
      if (document.getElementById('sb-status')!.textContent !== hint) continue;
      send('drop', x);
      return true;
    }
    return false;
  }, hint);
  assert(dropped, 'No point of the stage is outside the reach zone');
  await holds(2);
  const outside = await page.evaluate(() => window.ymir!.state().sample.objectPoses[1].slice(0, 3));
  assert(!isWithinReachZone(outside as [number, number, number], ground), `The drop was pulled into reach: ${outside}`);
  assert(Math.abs(outside[2] - 0.5255) < 2e-3);
  assert.equal(await page.locator('#sb-status').innerText(), hint);
  assert.equal(await page.locator('#sb-status').getAttribute('data-tone'), 'neutral');
  await page.screenshot({ path: join(out, 'scene-builder-reach-zone.png') });
  // The hint goes with the selection.
  await page.locator('#sb-placed-list [data-select-obj="blue_block"]').click();
  assert.equal(await page.locator('#sb-status').isVisible(), false);
  assert(await page.locator('#message').isHidden());
  assert.deepEqual(errors, []);
  return { zoneM: reachZoneOf(ground), outside };
});
// Refuses the page's next load, as a scene the simulator cannot open does.
const refuseLoad = (page: Page) =>
  page.evaluate(() => {
    const post = Worker.prototype.postMessage;
    Worker.prototype.postMessage = function (this: Worker, message: { request?: { type?: string } }, ...rest: []) {
      if (message.request?.type === 'load') {
        Worker.prototype.postMessage = post;
        throw new Error('The load was refused');
      }
      return post.call(this, message, ...rest);
    } as typeof post;
  });
// A scene built in Evaluate has no success rule and still runs with the model policy, during the edits and once saved.
// Script debug opens on it and closes again. Save fits the typed name to a task id, and a failed save says so.
const saved = await session.inPage(async (page) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  const holds = (n: number) => page.waitForFunction((n) => window.ymir!.state().sample.objectPoses.length === n, n);
  const modelPolicy = async () => {
    await page.locator('#remote-policy-settings').waitFor();
    assert(await page.locator('#policy').isVisible());
    assert(await page.locator('#script-mode').isHidden());
    assert.equal(await page.locator('#script-debug').isChecked(), false);
  };
  const build = async () => {
    await page.locator('#scene-builder-open').click();
    await page.locator('#scene-builder-pane').waitFor();
    await page.locator('#sb-clear').click();
    await holds(0);
    await page.locator('#sb-grid .sb-card[data-object="blue_block"]').click();
    await holds(1);
  };
  const save = async (name: string, id: string) => {
    await page.locator('#sb-task-id').fill(name);
    await page.locator('#sb-save').click();
    await page.locator('#scene-builder-pane').waitFor({ state: 'hidden' });
    assert.equal(await page.evaluate(() => window.ymir!.state().result.task), id);
    assert.equal(await page.locator('#tasks [aria-current="true"]').getAttribute('data-task'), 'file:' + id);
    assert(await page.locator('#message').isHidden());
  };
  await page.locator('#inspect').click();
  await build();
  await modelPolicy();
  const long = 'n'.repeat(80);
  await save(long, long.slice(0, 64));
  await modelPolicy();
  await page.locator('#script-debug').check();
  await page.locator('#script-mode').waitFor();
  assert(await page.locator('#remote-policy-settings').isHidden());
  await page.locator('#script-mode').click();
  await modelPolicy();
  // A scene built under Script debug stays there.
  await page.locator('#script-debug').check();
  await page.locator('#script-mode').waitFor();
  await build();
  assert(await page.locator('#script-mode').isVisible());
  await save('__leading underscore', 'leading-underscore');
  assert(await page.locator('#script-mode').isVisible());
  await page.locator('#script-mode').click();
  await modelPolicy();
  // A save that does not load leaves the Scene Builder open with the reason, and stores no task.
  const stored = () => page.evaluate(() => JSON.stringify(localStorage));
  await build();
  const before = await stored();
  await refuseLoad(page);
  await page.locator('#sb-task-id').fill('refused');
  await page.locator('#sb-save').click();
  await page.locator('#sb-status[data-tone="error"]').waitFor();
  assert.equal(await page.locator('#sb-status').innerText(), 'The load was refused');
  assert(await page.locator('#scene-builder-pane').isVisible());
  assert.equal(await stored(), before);
  assert.equal(await page.locator('#tasks [data-task="file:refused"]').count(), 0);
  // The next attempt succeeds.
  await page.locator('#sb-save:enabled').waitFor();
  await save('refused', 'refused');
  assert.deepEqual(errors, []);
  return await page.locator('#tasks [data-task^="file:"]').evaluateAll((rows) => rows.map((r) => (r as HTMLElement).dataset.task));
});
await session.close();
// The Scene Builder's agent, with the VLM's replies held here. A reply that calls no tool still applies the scene, a
// scene that does not load keeps its error, and Save stops a run under way.
await inWorkbench(
  async (page) => {
    const errors: string[] = [];
    page.on('pageerror', (error) => errors.push(error.message));
    const reply = `data: ${JSON.stringify({ choices: [{ index: 0, delta: { content: 'It is already tidy.' } }] })}\n\ndata: [DONE]\n\n`;
    await page.route('**/vlm/chat', (route) =>
      route.fulfill({ status: 200, headers: { 'Content-Type': 'text/event-stream' }, body: reply })
    );
    const status = page.locator('#sb-status');
    await page.locator('#scene-builder-open').click();
    await page.locator('#sb-ai-prompt').fill('Tidy the table');
    await page.locator('#sb-ai-go').click();
    await page.locator('#sb-status[data-tone="ok"]').waitFor();
    assert.equal(await page.evaluate(() => window.ymir!.state().result.task), 'custom-scene');
    assert(await page.locator('#sb-save').isEnabled());
    await refuseLoad(page);
    await page.locator('#sb-ai-go').click();
    await page.locator('#sb-log-dot[data-state="error"]').waitFor();
    await page.locator('#sb-ai-compose:enabled').waitFor({ state: 'attached' });
    assert.equal(await status.innerText(), 'The load was refused');
    assert.equal(await status.getAttribute('data-tone'), 'error');
    // This reply never comes.
    await page.unroute('**/vlm/chat');
    let asked!: () => void;
    const pending = new Promise<void>((resolve) => (asked = resolve));
    await page.route('**/vlm/chat', () => asked());
    await page.locator('#sb-ai-go').click();
    await pending;
    await page.locator('#sb-task-id').fill('saved-mid-run');
    await page.locator('#sb-save').click();
    await page.locator('#scene-builder-pane').waitFor({ state: 'hidden' });
    assert.equal(await page.locator('#tasks [aria-current="true"]').getAttribute('data-task'), 'file:saved-mid-run');
    assert.deepEqual(errors, []);
  },
  undefined,
  undefined,
  undefined,
  { baseUrl: 'http://127.0.0.1:9/v1', model: 'held' }
);
// The push task without its actions: the robot holds still and the block stays.
const failedPath = join(root, 'examples/push.json');
const negative = await cli(['run', failedPath, '--record', join(out, 'failure.json')]);
assert.equal(negative.episodes[0].success, false);
const noOverwrite = await cli(['run', failedPath, '--record', join(out, 'failure.json')], false);
assert(noOverwrite.error);
const report = {
  workcell: spec.packageSha256,
  engine: spec.engine,
  physicsHz: spec.physicsHz,
  cases: results,
  negativeControl: negative.episodes[0],
  offline: true,
  operatorIndependentHead: true,
  stationReplayGeometry: true,
  extension: extended,
  sceneBuilderInstances: instances,
  sceneBuilderReachZone: reachZone,
  sceneBuilderSaved: saved,
  gloveGrip: gripped.gloveGrip,
};
await Bun.write(join(out, 'acceptance.json'), JSON.stringify(report, null, 2) + '\n');
console.log(JSON.stringify({ directory: out, ...report }));
if (Bun.env.YMIR_KEEP_ARTIFACTS !== '1') await rm(out, { recursive: true, force: true });
