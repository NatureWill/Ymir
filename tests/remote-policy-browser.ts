import assert from 'node:assert/strict';
import { mkdtemp, mkdir, rm } from 'node:fs/promises';
import { join } from 'node:path';
import { inWorkbench } from '../src/host/browser';
import { localManifest, root } from '../src/host/local';
import { publicationTicks, replyTicks } from '../src/policy/remote-policy/profile';
import { readTrace } from '../src/policy/remote-policy/recording';
import { pack, unpack } from '../src/policy/remote-policy/wire';
import { base64, bytes64 } from '../src/sim/contract';
import { compareRecording, readRecording, traceOf } from '../src/sim/recording';
import fixture from './fixtures/remote-policy-joint.json';
import push from '../examples/remote-policy-push.json';
import dropTask from '../examples/drop.json';

const assets = join(root, 'artifacts'),
  temporary = join(root, 'tmp');
await Promise.all([mkdir(assets, { recursive: true }), mkdir(temporary, { recursive: true })]);
const out = await mkdtemp(join(assets, 'natura-1-acceptance-')),
  tls = await mkdtemp(join(temporary, 'natura-1-tls-'));
const cert = join(tls, 'test.crt'),
  key = join(tls, 'test.pem'),
  tokenFile = join(tls, 'token');
const token = crypto.randomUUID(),
  id = 0xfedcba9876543210n;
const config = join(tls, 'config');
const env = { ...process.env, NODE_EXTRA_CA_CERTS: cert, XDG_CONFIG_HOME: config };
const sessions: { route: string; messages: Record<string, unknown>[]; ended: boolean }[] = [];
const errors: string[] = [];
const task = { ...push, id: 'natura-1-fixture', horizonTicks: 1200 };
const runPrompt = '把手移到蓝色方块旁。\nPush the block along the table, then move your hand away.';
const stepPrompt = 'Approach the blue block from the side.';
const releaseStep = Promise.withResolvers<void>();
const replyDelayMs = [25, 65];
// Long enough for the entry, block 0, the reply wait and part of block 1, but no third request.
const horizon = 1600,
  timeLimit = String(horizon / 600);
const file = join(out, 'task.json');
const cli = (args: string[]) =>
  Bun.spawn([process.execPath, 'src/host/cli.ts', ...args], {
    cwd: root,
    env,
    stdout: 'pipe',
    stderr: 'pipe',
  });
async function result(args: string[], ok = true) {
  const proc = cli(args);
  const [stdout, stderr, code] = await Promise.all([
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
    proc.exited,
  ]);
  assert.equal(code, ok ? 0 : 1, stderr);
  if (ok && args.includes('--orchestrate')) assert.match(stderr, /goal_met/);
  else assert.equal(ok ? stderr : stdout, '');
  return JSON.parse(ok ? stdout : stderr);
}
const proc = Bun.spawnSync([
  'openssl',
  'req',
  '-x509',
  '-newkey',
  'rsa:2048',
  '-nodes',
  '-days',
  '1',
  '-keyout',
  key,
  '-out',
  cert,
  '-subj',
  '/CN=localhost',
  '-addext',
  'subjectAltName=IP:127.0.0.1',
]);
assert.equal(proc.exitCode, 0, proc.stderr.toString());
await Bun.write(tokenFile, token);
await Bun.write(file, JSON.stringify(task));
// The account's models. 'revoked' stays listed but its handshake is refused; 'gone' is dropped mid-test.
const listed = ['fixture', 'alt-fixture', 'revoked', 'gone'];
let upgrades = 0,
  listings = 0;
const gateway = Bun.serve({
  hostname: '127.0.0.1',
  port: 0,
  tls: { key: Bun.file(key), cert: Bun.file(cert) },
  fetch(request, server) {
    if (new URL(request.url).pathname === '/v1/models') {
      listings++;
      if (request.headers.get('authorization') !== 'Bearer ' + token) return new Response(null, { status: 401 });
      return Response.json({ models: listed.map((id) => ({ id, state: id === 'fixture' ? 'ready' : 'unloaded' })) });
    }
    upgrades++;
    if (request.headers.get('authorization') !== 'Bearer ' + token)
      return new Response(null, { status: 403 });
    if (upgrades === 1) return new Response(null, { status: 503 });
    const route = new URL(request.url).pathname;
    if (route === '/models/revoked/policy') return new Response(null, { status: 403 });
    if (route === '/models/redirect/policy')
      return new Response(null, { status: 307, headers: { Location: '/elsewhere' } });
    if (route === '/elsewhere') {
      errors.push('Followed a model-route redirect');
      return new Response(null, { status: 404 });
    }
    if (!server.upgrade(request, { data: { route, messages: [], ended: false } }))
      return new Response(null, { status: 426 });
  },
  websocket: {
    data: {} as (typeof sessions)[number],
    open(ws) {
      sessions.push(ws.data);
      ws.sendBinary(
        pack({
          type: 'metadata',
          protocol: 10,
          views: 1,
          frame_width: 448,
          frame_height: 256,
          frame_encoding: 'jpeg',
          frames_per_chunk: 4,
          action_shape: [8, 81],
          first_block_anchor: 'initial_state',
        })
      );
    },
    async message(ws, bytes) {
      try {
        assert(bytes instanceof Uint8Array);
        const msg = unpack(bytes);
        if (msg.type === 'end_session') {
          assert.equal(msg.session_id, id);
          ws.data.ended = true;
          ws.sendBinary(pack({ type: 'session_ended', session_id: id }));
          return;
        }
        const step = ws.data.messages.length;
        assert.equal(msg.step_id, step);
        assert.equal(msg.session_id, step ? id : null);
        if (step) assert.equal(msg.prompt, null);
        else assert.equal(typeof msg.prompt, 'string');
        const frames = msg.frames as Uint8Array[][];
        assert.equal(frames.length, 1);
        assert.equal(frames[0].length, step ? 4 : 1);
        ws.data.messages.push(msg);
        if (step && ws.data.route.includes('/disconnect/')) {
          ws.close(1011, 'Fixture disconnected');
          return;
        }
        if (msg.prompt === stepPrompt) await releaseStep.promise;
        const fixtureIndex = step % fixture.blocks.length;
        await Bun.sleep(replyDelayMs[fixtureIndex]);
        ws.sendBinary(
          pack({
            type: 'action',
            session_id: id,
            step_id: ws.data.route.includes('/duplicate/') ? 0 : step,
            action: {
              __ndarray__: true,
              shape: [8, 81],
              dtype: '<f4',
              data: bytes64(fixture.blocks[fixtureIndex].action),
            },
          })
        );
      } catch (e) {
        errors.push(String(e));
        ws.close(1011, 'Invalid fixture request');
      }
    },
  },
});
const origin = 'wss://127.0.0.1:' + gateway.port;
const args = (model: string, duration = timeLimit) => [
  'run',
  file,
  '--policy',
  'natura-1',
  '--prompt',
  runPrompt,
  '--time-limit',
  duration,
  '--model-url',
  origin + '/models/' + model + '/policy',
  '--key-file',
  tokenFile,
];
let service: ReturnType<typeof cli> | undefined;
try {
  const nativeFile = join(out, 'cli.json');
  const evaluated = await result([...args('fixture'), '--record', nativeFile]);
  assert.equal(evaluated.episodes[0].cleanup, 'session_ended');
  const spec = await localManifest(),
    native = await Bun.file(nativeFile).json(),
    reference = await readRecording(native, spec, readTrace),
    referenceTrace = traceOf(reference)!;
  assert.deepEqual(
    evaluated.episodes[0].requestMs,
    referenceTrace.blocks.map((block) => block.requestMs)
  );
  for (const block of referenceTrace.blocks) assert(block.requestMs! >= replyDelayMs[block.step] - 1);
  assert.equal(sessions[0].messages[0].prompt, runPrompt);
  assert.equal(reference.spec.prompt, runPrompt);
  assert.equal(referenceTrace.prompt, runPrompt);
  assert.deepEqual(await Bun.file(file).json(), task);
  // Recordings of the back-to-back profile are refused rather than reinterpreted.
  assert.throws(
    () =>
      readRecording({ ...native, policy: { ...native.policy, profile: 'rokae-wuji-joint-pchip@0' } }, spec, readTrace),
    /\/policy/
  );
  assert.equal(referenceTrace.sessionId, id.toString());
  assert.equal(reference.format, 'ymir-episode@1');
  assert.equal(reference.spec.horizonTicks, horizon);
  // Hold for the reply, plan for one period, move, settle; then the block, the wait and the next block.
  const { entry, blocks } = referenceTrace;
  assert.equal(entry!.startTick, replyTicks);
  assert.equal(blocks[0].startTick, replyTicks + publicationTicks * (1 + entry!.submitted.length));
  assert.equal(blocks[1].startTick, blocks[0].endTick + replyTicks);
  assert.equal(blocks[1].submitted.length, Math.ceil((horizon - blocks[1].startTick) / publicationTicks));
  const exposureTicks = [0, ...[120, 240, 360, 480].map((offset) => blocks[0].startTick + offset)];
  assert.deepEqual(
    blocks.flatMap((b) => b.frames.map((f) => f.tick)),
    exposureTicks
  );
  for (const [step, block] of referenceTrace.blocks.entries()) {
    const received = sessions[0].messages[step];
    assert.deepEqual(
      block.frames.map((f) => f.jpeg),
      (received.frames as Uint8Array[][])[0].map(base64)
    );
    if (step)
      assert.equal(block.historyAction, base64((received.history_action as { data: Uint8Array }).data));
  }
  const earlyTask = { ...dropTask, id: 'early-drop', success: { ...dropTask.success, anytime: true } };
  const earlyPath = join(out, 'early-task.json');
  await Bun.write(earlyPath, JSON.stringify(earlyTask));
  const earlyArgs = args('fixture', '1');
  earlyArgs[1] = earlyPath;
  const earlyFile = join(out, 'early.json');
  const early = (await result([...earlyArgs, '--record', earlyFile])).episodes[0];
  assert(early.complete && early.success && early.tick === early.successTick && early.tick < 600);
  assert.equal(early.cleanup, 'session_ended');
  assert(sessions.at(-1)!.ended);
  assert((await result(['replay', earlyFile])).episodes[0].comparison.matches);
  const delayed = (await result([...earlyArgs, '--end-after-success', '0.01'])).episodes[0];
  assert.equal(delayed.tick, early.tick + 6);
  const full = (await result([...earlyArgs, '--end-after-success', 'off'])).episodes[0];
  assert.equal(full.tick, 600);
  const partial = (await result([...earlyArgs, '--ticks', '500'])).episodes[0];
  assert.equal(partial.tick, 500);
  assert.equal(partial.complete, false);
  // One planner call starts a subtask. The episode should stop inside a 20-tick slice,
  // before the first verifier request, and export the issued actions for replay.
  const planner = Bun.serve({
    hostname: '127.0.0.1',
    port: 0,
    fetch(req) {
      if (new URL(req.url).pathname.endsWith('/models')) return Response.json({ data: [{ id: 'fixture' }] });
      const call = {
        index: 0,
        id: 'call_drop',
        type: 'function',
        function: {
          name: 'run_policy_subtask',
          arguments: JSON.stringify({
            reason: 'The block is falling.',
            instruction: 'Wait for the blue block to land.',
            expected_outcome: 'The block rests on the table.',
          }),
        },
      };
      const chunks = [
        { choices: [{ index: 0, delta: { role: 'assistant', tool_calls: [call] }, finish_reason: null }] },
        { choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }] },
      ];
      return new Response(chunks.map((chunk) => 'data: ' + JSON.stringify(chunk) + '\n\n').join('') + 'data: [DONE]\n\n', {
        headers: { 'Content-Type': 'text/event-stream' },
      });
    },
  });
  try {
    const path = join(out, 'orchestrated.json');
    const report = await result([
      ...earlyArgs, '--orchestrate', '--vlm-base-url', planner.url.href + 'v1', '--vlm-model', 'fixture',
      '--vlm-key-file', tokenFile, '--end-after-success', '0.03', '--record', path,
    ]);
    const episode = report.episodes[0];
    assert(episode.complete && episode.success);
    assert.equal(episode.tick, early.tick + 18);
    assert.equal(episode.cleanup, 'session_ended');
    assert.equal(episode.orchestrator.timeline[0].stopReason, 'goal_met');
    assert((await result(['replay', path])).episodes[0].comparison.matches);
  } finally {
    await planner.stop(true);
  }
  for (const model of ['duplicate', 'disconnect']) {
    const partial = join(out, model + '.json'),
      failure = await result([...args(model), '--record', partial], false);
    assert.equal(failure.tick, blocks[0].endTick);
    assert.equal(failure.cleanup, model === 'duplicate' ? 'session_ended' : 'unconfirmed');
    assert.equal(await Bun.file(partial).exists(), false);
  }
  const rejected = await result(args('redirect'), false);
  assert.equal(rejected.tick, 0);
  assert.equal(rejected.cleanup, 'no-session');
  // Configure once; later commands take the gateway and key path from the saved file.
  const badKey = join(tls, 'bad-key');
  await Bun.write(badKey, 'not-the-key');
  const refused = await result(['configure', '--natura-1-origin', origin, '--key-file', badKey], false);
  assert.match(refused.error, /rejected the key/);
  assert.equal(await Bun.file(join(config, 'ymir', 'natura-1.json')).exists(), false);
  const configured = await result(['configure', '--natura-1-origin', origin, '--key-file', tokenFile]);
  assert.deepEqual(
    configured.models.map((m: { id: string }) => m.id),
    listed
  );
  assert(!(await Bun.file(configured.configFile).text()).includes(token));
  assert.deepEqual((await result(['models'])).models, configured.models);
  const byName = await result([...args('fixture').slice(0, -4), '--model', 'fixture']);
  assert.equal(byName.episodes[0].cleanup, 'session_ended');
  const before = upgrades;
  service = cli(['serve', '--port', '0']);
  const reader = service.stdout.getReader(),
    ready = await reader.read();
  const { url } = JSON.parse(new TextDecoder().decode(ready.value));
  const denied = await fetch(url + 'models/fixture/policy', {
    headers: { Origin: 'https://untrusted.invalid' },
  });
  assert.equal(denied.status, 403);
  const arbitrary = await fetch(url + 'models/fixture/policy?url=elsewhere', {
    headers: { Origin: new URL(url).origin },
  });
  assert.equal(arbitrary.status, 404);
  const downloads = join(out, 'browser.json');
  await inWorkbench(async (page) => {
    const requests: string[] = [];
    // Every page opens the agent bridge as it loads.
    page.on('websocket', (ws) => {
      if (new URL(ws.url()).pathname !== '/agent/bridge') requests.push(ws.url());
    });
    page.on('pageerror', (e) => errors.push(e.message));
    // The workbench opens with the station's model policy, and offers no teacher beside it.
    await page.locator('#remote-policy-settings').waitFor();
    assert.deepEqual(
      await page.locator('#policy button').evaluateAll((o) => o.map((x) => (x as HTMLElement).dataset.value)),
      ['natura-1']
    );
    const model = page.locator('#model');
    await model.locator('option[value="gone"]').waitFor({ state: 'attached' });
    assert.deepEqual(
      await model.locator('option').evaluateAll((o) => o.map((x) => (x as HTMLOptionElement).value)),
      listed
    );
    assert.equal(await model.inputValue(), 'fixture');
    const shown = listings;
    await page.locator('#model-refresh').click();
    while (listings === shown) await Bun.sleep(20);
    await model.selectOption('alt-fixture');
    // Listing and choosing never open a model route.
    assert.equal(upgrades, before);
    assert(!(await page.content()).includes(token));
    assert.equal(await page.locator('#tasks [aria-current="true"]').getAttribute('data-task'), 'stack-blocks');
    assert.equal(await page.locator('#time-limit').inputValue(), '30');
    await model.selectOption('fixture');
    // Drag in an authored task with a shorter horizon while Natura-1 is selected.
    const drop = (input: unknown) =>
      page.evaluate((value) => {
        const dataTransfer = new DataTransfer();
        dataTransfer.items.add(
          new File([JSON.stringify(value)], 'episode.json', { type: 'application/json' })
        );
        window.dispatchEvent(new DragEvent('drop', { dataTransfer, cancelable: true }));
      }, input);
    await drop(task);
    await page.waitForFunction((id) => window.ymir?.state().result.task === id, task.id);
    assert.equal(await page.locator('#time-limit').inputValue(), '2');
    await page.locator('#time-limit').fill(timeLimit);
    await page.locator('#time-limit').press('Tab');
    await page.waitForFunction(
      () => (document.querySelector('#progress') as HTMLProgressElement).max === 1600
    );
    const editor = page.getByRole('textbox', { name: 'Task prompt' });
    assert.equal(await editor.inputValue(), task.prompt);
    const latency = page.locator('#remote-policy-latency'),
      chart = page.locator('#latency-chart');
    const points = () => chart.locator('polyline').getAttribute('points');
    assert.equal(await latency.innerText(), '—');
    assert(await chart.isHidden());
    await editor.fill(stepPrompt);
    // Refused at the handshake, and dropped from the list after it was chosen.
    for (const lost of ['revoked', 'gone']) {
      await model.selectOption(lost);
      if (lost === 'gone') listed.pop();
      const opened = upgrades;
      await page.locator('#step').click();
      await page.waitForFunction(() =>
        document.getElementById('message')!.textContent!.includes('Refresh the model list')
      );
      assert.equal(upgrades, opened + (lost === 'revoked' ? 1 : 0));
      await page.locator('#reset').click();
      await page.locator('#message').waitFor({ state: 'hidden' });
    }
    assert.equal(await model.locator('option[value="gone"]').count(), 0);
    await model.selectOption('fixture');
    await page.locator('#step').click();
    await page.waitForFunction(
      () => document.getElementById('remote-policy-status')!.textContent === 'Waiting for action'
    );
    assert.equal(await latency.innerText(), '—');
    releaseStep.resolve();
    await page.waitForFunction(() => window.ymir!.state().sample.tick === 1);
    assert(await chart.isVisible());
    assert.equal((await points())!.split(' ').length, 1);
    assert.equal(sessions.at(-1)!.messages[0].prompt, stepPrompt);
    assert(!(await editor.isEditable()));
    await page.locator('#reset').click();
    await page.waitForFunction(() => window.ymir!.state().sample.tick === 0);
    assert.equal(await latency.innerText(), '—');
    assert(await chart.isHidden());
    assert(sessions.at(-1)!.ended);
    assert.equal(await editor.inputValue(), stepPrompt);
    await editor.fill(runPrompt);
    await page.locator('#play').click();
    await page.waitForFunction(() => window.ymir!.state().sample.tick >= 21);
    await page.locator('#play').click();
    await page.waitForFunction(() => !(document.querySelector('#step') as HTMLButtonElement).disabled);
    assert(!(await editor.isEditable()));
    const paused = await page.evaluate(() => window.ymir!.state().sample.tick);
    const pausedLatency = await latency.innerText(),
      pausedPoints = await points();
    await drop({ ...task, horizonTicks: 0 });
    await page.waitForFunction(() => !document.getElementById('message')!.hidden);
    assert.equal(await page.evaluate(() => window.ymir!.state().sample.tick), paused);
    await page.locator('#step').click();
    await page.waitForFunction((t) => window.ymir!.state().sample.tick === t, paused + 1);
    assert.equal(await latency.innerText(), pausedLatency);
    assert.equal(await points(), pausedPoints);
    await page.locator('#play').click();
    await page.waitForFunction(() => !(document.querySelector('#export') as HTMLButtonElement).disabled);
    const nextPrompt = 'Keep the next push near the center of the table.';
    await editor.fill(nextPrompt);
    const saved = page.waitForEvent('download');
    await page.locator('#export').click();
    await (await saved).saveAs(downloads);
    const browser = await readRecording(await Bun.file(downloads).json(), spec, readTrace),
      browserTrace = traceOf(browser)!;
    const times = browserTrace.blocks.map((block) => block.requestMs!);
    assert.equal(await latency.innerText(), Math.round(times.at(-1)!) + ' ms');
    const plotted = (await points())!.split(' ').map((pair) => pair.split(',').map(Number));
    assert.equal(plotted.length, times.length);
    assert(plotted[1][0] > plotted[0][0]);
    assert.equal(Math.sign(plotted[1][1] - plotted[0][1]), Math.sign(times[0] - times[1]));
    for (const block of browserTrace.blocks) assert(block.requestMs! >= replyDelayMs[block.step] - 1);
    assert.equal(browser.spec.prompt, runPrompt);
    assert.equal(browserTrace.prompt, runPrompt);
    const comparison = compareRecording(reference, browser);
    assert(comparison.matches, JSON.stringify(comparison));
    const wire = sessions.at(-1)!;
    assert.equal(wire.messages[0].prompt, runPrompt);
    assert.equal(wire.messages.length, 2);
    for (const [step, block] of browserTrace.blocks.entries()) {
      assert.deepEqual(block.frames, referenceTrace.blocks[step].frames);
      assert.equal(block.historyAction, referenceTrace.blocks[step].historyAction);
      assert.deepEqual(
        block.frames.map((f) => f.jpeg),
        (wire.messages[step].frames as Uint8Array[][])[0].map(base64)
      );
    }
    assert(wire.ended);
    assert(requests.every((r) => new URL(r).host === new URL(url).host));
    assert.equal(requests.length, 3);
    assert(!(await Bun.file(downloads).text()).includes(token));
    assert(!(await Bun.file(downloads).text()).includes(origin));
    await page.screenshot({ path: join(out, 'natura-1-inspector.png') });
    await drop(reference);
    await page.waitForFunction(
      () => window.ymir!.state().sample.tick === 0 && !document.getElementById('replay-tools')!.hidden
    );
    assert(await page.locator('#model').isHidden());
    assert(await page.locator('#task-pane').evaluate((n) => (n as HTMLElement).inert));
    assert.equal(await page.locator('#record-model').innerText(), 'fixture');
    await page.evaluate((n) => window.ymir!.step(n), horizon);
    assert((await page.evaluate(() => window.ymir!.state().comparison))?.matches);
    assert.deepEqual(traceOf(await page.evaluate(() => window.ymir!.recording())), referenceTrace);
    await page.locator('#reset').click();
    await page.waitForFunction(() => window.ymir!.state().sample.tick === 0);
    await page.locator('#eval-mode').click();
    await page.locator('#eval-tools').waitFor();
    assert.equal(await page.evaluate(() => window.ymir!.state().sample.tick), horizon);
    assert.deepEqual(traceOf(await page.evaluate(() => window.ymir!.recording())), browserTrace);
    assert.equal(await editor.inputValue(), nextPrompt);
    const stored = await page.evaluate(() => JSON.parse(localStorage.getItem('ymir-tasks')!));
    assert.deepEqual(stored, [task]);
    await page.reload();
    await page.locator('#tasks [data-task="file:natura-1-fixture"]').click();
    await page.waitForFunction((id) => window.ymir?.state().result.task === id, task.id);
    assert.equal(await editor.inputValue(), task.prompt);
    assert.equal(requests.length, 3);
    await drop(earlyTask);
    await page.waitForFunction((id) => window.ymir!.state().result.task === id, earlyTask.id);
    await page.locator('#remote-policy-settings').waitFor();
    await model.selectOption('fixture');
    await page.locator('#play').click();
    await page.waitForFunction(() => !(document.querySelector('#export') as HTMLButtonElement).disabled);
    const verdict = await page.locator('#verdict').innerText();
    assert(verdict.includes('Stopped early at') && !verdict.includes('Reached at'), verdict);
    const exported = page.waitForEvent('download');
    await page.locator('#export').click();
    const earlyWebPath = join(out, 'early-web.json');
    await (await exported).saveAs(earlyWebPath);
    const earlyWeb = readRecording(await Bun.file(earlyWebPath).json(), spec, readTrace);
    assert.equal(earlyWeb.spec.horizonTicks, early.tick);
    assert(traceOf(earlyWeb)!.sessionEnded);
    await drop(earlyWeb);
    await page.locator('#replay-tools').waitFor();
    await page.evaluate(() => window.ymir!.step(600));
    assert(await page.evaluate(() => window.ymir!.state().comparison?.matches));
  }, url);
  assert((await result(['replay', downloads])).episodes[0].comparison.matches);
  assert.deepEqual(errors, []);
  console.log(
    JSON.stringify({
      directory: out,
      exposureTicks,
      matches: true,
    })
  );
} finally {
  releaseStep.resolve();
  service?.kill();
  if (service) await service.exited;
  await gateway.stop(true);
  await rm(tls, { recursive: true, force: true });
}
if (Bun.env.YMIR_KEEP_ARTIFACTS !== '1') await rm(out, { recursive: true, force: true });
