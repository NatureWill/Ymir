import assert from 'node:assert/strict';
import { mkdir, mkdtemp, rm } from 'node:fs/promises';
import { join } from 'node:path';
import { Client, StreamableHTTPClientTransport } from '@modelcontextprotocol/client';
import type { WebSocketRoute } from 'playwright-core';
import { detectSandboxKind } from '../src/host/agent-sandbox';
import { inWorkbench } from '../src/host/browser';
import { localManifest, root } from '../src/host/local';
import push from '../examples/push.json';
import program from '../examples/precision.teleop.json';
import { readTeleopProgram } from '../src/task/teleop';
import { readTrace } from '../src/policy/remote-policy/recording';
import { policies } from '../src/sim/contract';
import { readRecording } from '../src/sim/recording';

const directory = join(root, 'artifacts');
await mkdir(directory, { recursive: true });
const out = await mkdtemp(join(directory, 'teleop-acceptance-'));
process.env.XDG_CONFIG_HOME = Bun.env.XDG_CONFIG_HOME = join(out, 'config');
const spec = await localManifest();

const calls = [
  [
    'compile',
    {
      code: `
        define('hover_and_trim', (z) => program('hover_and_adjust')
          .mode('hover', {
            arms: [{ side: 'left', anchor: 'grasp', move: { to: [0.5, 0.16, z], path: 'arc' } }],
            hands: [{ side: 'left', synergy: 'pinch', apertureM: 0.06 }],
            on: [{ when: { kind: 'reached' }, to: goto('adjust') }],
          })
          .mode('adjust', {
            arms: [{ side: 'left', anchor: 'grasp', frame: 'table', move: { delta: [0.005, 0, 0] }, turn: { delta: { swayDeg: 6 } }, profile: 'slow' }],
            hands: [{ side: 'left', digits: [{ digits: ['middle'], role: 'active', trim: { tipDeg: 5 } }] }],
            on: [{ when: { kind: 'reached' }, to: done() }],
          })
          .build());
        return skills.hover_and_trim(state.tableTopM + 0.18);
      `,
    },
  ],
  [
    'exec',
    {
      code: `return skills.hover_and_trim(state.tableTopM + 0.18);`,
      frames: 1,
    },
  ],
  [
    'exec',
    {
      program: {
        format: 'ymir-ir@1',
        name: 'missing_support',
        entry: 'move',
        modes: {
          move: {
            arms: [{ side: 'left', move: { delta: [0, 0, 0.03] } }],
            while: [{ kind: 'support', side: 'left', all: ['thumb'], of: ['pinky'], min: 1 }],
            on: [{ when: { kind: 'reached' }, to: { done: true } }],
          },
        },
      },
      frames: 1,
    },
  ],
] as const;

const toolResults: Record<string, unknown>[] = [];
let turn = 0;
// While set, the model takes a request and does not answer it.
let stall = false;
let stalled = 0;
const mockVlm = Bun.serve({
  port: 0,
  hostname: '127.0.0.1',
  async fetch(req) {
    const url = new URL(req.url);
    if (url.pathname.endsWith('/models')) {
      return Response.json({
        data: [
          { id: 'deepseek-flash', name: 'DeepSeek-V4.1-Flash', vision: true },
          { id: 'gpt-5.4', name: 'GPT 5.4', vision: true },
        ],
      });
    }
    if (url.pathname.endsWith('/chat/completions')) {
      assert.equal(req.headers.get('authorization'), 'Bearer sk-test-models-fetch');
      if (stall) {
        stalled++;
        await new Promise((resolve) => req.signal.addEventListener('abort', resolve));
        return new Response(null, { status: 499 });
      }
      const payload = (await req.json()) as {
        model: string;
        messages: { role: string; content: string | { type: string; text?: string }[] }[];
      };
      assert.equal(payload.model, 'deepseek-flash');
      const last = [...payload.messages].reverse().find((m) => m.role === 'tool');
      if (last) {
        const text =
          typeof last.content === 'string'
            ? last.content
            : (last.content.find((c) => c.type === 'text')?.text ?? '{}');
        const firstLine = text.split('\n')[0]?.trim() || '{}';
        toolResults.push(JSON.parse(firstLine));
      }
      const call = calls[turn++];
      const chunks = call
        ? [
            {
              choices: [
                {
                  index: 0,
                  delta: {
                    role: 'assistant',
                    tool_calls: [
                      {
                        index: 0,
                        id: 'test-' + turn,
                        type: 'function',
                        function: { name: call[0], arguments: JSON.stringify(call[1]) },
                      },
                    ],
                  },
                  finish_reason: null,
                },
              ],
            },
            { choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }] },
          ]
        : [
            { choices: [{ index: 0, delta: { role: 'assistant', content: 'Done' }, finish_reason: null }] },
            { choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] },
          ];
      return new Response(chunks.map((c) => 'data: ' + JSON.stringify(c) + '\n\n').join('') + 'data: [DONE]\n\n', {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream' },
      });
    }
    return new Response('Not found', { status: 404 });
  },
});

let summary: { out: string; tick: number; recordingTicks: number; errors: string[] };
try {
summary = await inWorkbench(async (page) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));

  await page.setViewportSize({ width: 1440, height: 900 });
  const until = async (done: () => boolean, what: string) => {
    for (const deadline = Date.now() + 15000; !done(); await page.waitForTimeout(20))
      assert(Date.now() < deadline, `Timed out waiting for ${what}`);
  };
  // Whether the operator can use a control, by its own state and by the regions around it.
  const live = (selector: string) =>
    page.locator(selector).evaluate((node) => !node.matches(':disabled') && !node.closest('[inert]'));
  const each = async (selectors: string[], expected: boolean) => {
    for (const selector of selectors) assert.equal(await live(selector), expected, `${selector} live`);
  };
  const banner = page.locator('#control-banner');
  const bannerSays = (text: string) =>
    page.waitForFunction(
      (text) => {
        const node = document.getElementById('control-banner')!;
        return !node.hidden && node.textContent!.includes(text);
      },
      text,
      { timeout: 10000 },
    );
  // Two clicks at one place, as a hurried operator makes them. Returns what is there once the page has changed.
  const doubleTakeOver = async () => {
    const box = (await page.locator('#control-take-over').boundingBox())!;
    // The banner gets narrower around its centre, so what follows this button overlaps its left end.
    const [x, y] = [box.x + 10, box.y + box.height / 2];
    await page.mouse.click(x, y);
    await page.waitForTimeout(60);
    await page.mouse.click(x, y);
    await bannerSays('Agents held off');
    return page.evaluate(([x, y]) => document.elementFromPoint(x, y)?.id, [x, y]);
  };
  const pillLeaves = (state: string) =>
    page.waitForFunction(
      (state) => document.getElementById('agent-state-pill')!.dataset.state !== state,
      state,
      { timeout: 15000 },
    );

  // Switch to Chinese first to verify full zh localization in Teleop mode.
  await page.locator('#language').click();
  assert.equal(await page.locator('html').getAttribute('lang'), 'zh-CN');

  // Switch to Teleop workspace tab.
  await page.locator('#teleop-mode').click();
  await page.waitForSelector('#teleop-panel:not([hidden])');
  assert.equal(await page.locator('#teleop-mode').getAttribute('aria-pressed'), 'true');
  assert.equal(await page.locator('#limit').textContent(), '∞');
  assert.equal(await page.locator('#progress').isVisible(), false);
  // Task panel stays independent and visible on the left while Teleop owns the right dock.
  assert.equal(await page.locator('#prompt-field').isVisible(), true);
  assert.equal(await page.locator('#control-dock').getAttribute('data-mode'), 'teleop');
  assert.equal(await page.locator('#teleop-settings').isVisible(), true);
  // Agent-first guarantee: zero <select> dropdowns inside the Teleop control panel!
  assert.equal(await page.locator('#teleop-panel select').count(), 0);
  // Default coupling mode is Live (direct teleop).
  assert.equal(await page.locator('#remote-mode [data-control=live]').getAttribute('aria-pressed'), 'true');

  // Verify floating 3D target tags for left and right hands are visible in default Minimal density,
  // and that 3D guides density toggle cleanly hides/restores them.
  assert.equal(await page.locator('#teleop-gizmo [data-gizmo="minimal"]').getAttribute('aria-pressed'), 'true');
  await page.waitForSelector('#teleop-tag-left:not([hidden])');
  await page.waitForSelector('#teleop-tag-right:not([hidden])');
  await page.locator('#teleop-gizmo [data-gizmo="off"]').click();
  assert.equal(await page.locator('#teleop-tag-left').isVisible(), false);
  assert.equal(await page.locator('#teleop-tag-right').isVisible(), false);
  await page.locator('#teleop-gizmo [data-gizmo="full"]').click();
  await page.waitForSelector('#teleop-tag-left:not([hidden])');
  await page.locator('#teleop-gizmo [data-gizmo="minimal"]').click();

  const remote = page.locator('#teleop-panel');
  const side = (name: string) => remote.locator('#teleop-active-side [data-select=' + name + ']');
  const field = (name: string) => remote.locator('#remote-' + name);

  // 1. Test Stage mode: editing stages ymir-ir@1 with live compiler diagnostics + Ghost preview without stepping physics.
  await remote.locator('[data-control=stage]').click();
  assert.equal(await remote.locator('[data-control=stage]').getAttribute('aria-pressed'), 'true');
  // Bimanual (Both / Coop) stays fully enabled in Stage mode!
  await side('both').click();
  assert.equal(await remote.locator('[data-control=stage]').isDisabled(), false);
  await side('left').click();

  await field('x').fill('40');
  await field('sway').fill('12');
  await page.waitForSelector('#remote-preview:not([hidden])');
  await page.waitForFunction(() => document.getElementById('remote-status')?.textContent?.includes('IR OK'));
  assert.equal(await page.evaluate(() => window.ymir!.state().sample.tick), 0);

  // Test Hand Schematic SVG node selection & functional role assignment.
  await remote.locator('[data-digit-node=thumb]').click();
  await remote.locator('[data-set-role=support]').click();
  assert.equal(await remote.locator('[data-digit-node=thumb]').getAttribute('data-role'), 'support');
  await remote.locator('[data-digit-node=index]').click();
  await field('tipZ').fill('12');

  // Test Multi-Mode IR Sequence Builder (+ Step).
  await remote.locator('#remote-add-step').click();
  assert.equal(await remote.locator('#remote-step-list .remote-step-item').count(), 1);
  await page.screenshot({ path: join(out, 'stage-zh.png') });

  // Clear staged sequence and execute a clean single-hand IR mode from a reachable pose.
  await remote.locator('#remote-clear').click();
  assert.equal(await remote.locator('#remote-step-list .remote-step-item').count(), 0);
  await page.evaluate(async () => {
    const sim = window.ymir!;
    await sim.teleop({ type: 'move', side: 'left', center: [0.5, 0.16, 0.68] });
    await sim.step(1500);
  });
  await field('x').fill('25');
  await field('sway').fill('8');
  await page.waitForSelector('#remote-preview:not([hidden])');
  await remote.locator('#remote-run').click();
  await page.waitForFunction(() => window.ymir!.state().teleop?.execution?.status === 'done');
  assert.equal(await page.evaluate(() => window.ymir!.state().teleop?.execution?.reason), 'reached');

  // 2. Reset, switch back to Live mode and test direct viewport click + velocity stick + live hand controls.
  await page.locator('#reset').click();
  await page.waitForFunction(() => window.ymir!.state().sample.tick === 0);
  await remote.locator('[data-control=live]').click();
  await page.locator('[data-cam="top"]').click();
  await page.waitForTimeout(120);

  const canvasBox = (await page.locator('#canvas').boundingBox())!;
  const clickX = canvasBox.x + canvasBox.width * 0.56;
  const clickY = canvasBox.y + canvasBox.height * 0.48;
  const beforeClick = await page.evaluate(() => window.ymir!.state().teleop!);
  await page.mouse.move(clickX, clickY);
  await page.mouse.click(clickX, clickY);

  await page.waitForFunction(() => (window.ymir?.state().sample.tick ?? 0) > 120);
  const afterClick = await page.evaluate(() => window.ymir!.state());
  assert(afterClick.teleop?.left.active, 'Expected left hand active after clicking canvas');
  assert(
    Math.hypot(
      afterClick.teleop.left.target[0] - beforeClick.left.target[0],
      afterClick.teleop.left.target[1] - beforeClick.left.target[1],
    ) > 0.005,
    'Expected left target to move after clicking canvas',
  );
  await page.screenshot({ path: join(out, 'teleop-zh-top.png') });

  // Switch back to iso view, test Live synergy/force/approach/aperture controls.
  await page.locator('[data-cam="iso"]').click();
  await page.waitForTimeout(120);
  await page.locator('#play').click();
  await page.waitForFunction(() => !window.ymir!.state().playing);

  await remote.locator('[data-approach="upright"]').click();
  await remote.locator('[data-synergy="wrap"]').click();
  await remote.locator('[data-force="firm"]').click();
  await page.waitForFunction(() => {
    const l = window.ymir!.state().teleop?.left;
    return l?.approach === 'upright' && l?.mode === 'wrap' && l?.force === 'firm';
  });
  await page.screenshot({ path: join(out, 'teleop-zh-iso.png') });

  // Switch to English and test stack-blocks + unlimited stepping + snapshot recording.
  await page.locator('#language').click();
  assert.equal(await page.locator('html').getAttribute('lang'), 'en');
  await page.locator('#tasks [data-task="stack-blocks"]').click();
  await page.waitForFunction(() => window.ymir!.state().sample.tick === 0);
  await page.evaluate(async () => {
    await window.ymir!.teleop({ type: 'move', side: 'left', center: [0.5, 0.14, 0.6], motion: 'arc' });
    await window.ymir!.teleop({ type: 'move', side: 'right', center: [0.5, -0.14, 0.6], motion: 'arc' });
    await window.ymir!.step(1200);
  });
  const unlimitedFrame = await page.evaluate(() => window.ymir!.state());
  assert.equal(unlimitedFrame.done, false);
  assert.equal(unlimitedFrame.sample.tick, 1200);
  await page.screenshot({ path: join(out, 'teleop-en-stack.png') });

  const rec = await page.evaluate(() => window.ymir!.recording());
  const validated = readRecording(rec, spec, readTrace);
  assert.equal(validated.policy.id, policies.teleop.id);
  assert.equal(validated.policy.version, 1);
  assert.equal(validated.spec.horizonTicks, 1200);

  // Verify Head/Orbit sync and Head HUD grid.
  await page.locator('#head').click();
  await page.waitForTimeout(150);
  assert.equal(await page.locator('#head').getAttribute('aria-pressed'), 'true');
  assert.equal(await page.locator('#teleop-camera-bar [data-cam="head"]').getAttribute('aria-pressed'), 'true');
  await page.locator('#teleop-hud [data-hud="grid"]').click();
  await page.waitForTimeout(80);
  assert.equal(await page.locator('#head-hud').isVisible(), true);
  await page.locator('#orbit').click();
  await page.waitForTimeout(100);

  // 3. Switch to Agent mode: verify host-configured VLM (no URL/key inputs in browser), ModelPicker, real sandboxed Pi TUI, + 4 System-0 tools.
  await page.locator('#agent-mode').click();
  await page.waitForSelector('#agent-panel:not([hidden])');
  await page.waitForSelector('#ghostty-host canvas', { timeout: 10000 });
  await page.locator('#settings-open').click();
  await page.waitForSelector('#settings-modal:not([hidden])');
  assert.equal(await page.locator('#vlm-base-url').count(), 0);
  assert.equal(await page.locator('#vlm-api-key').count(), 0);
  assert.equal(await page.locator('#settings-vlm-origin').textContent(), `http://127.0.0.1:${mockVlm.port}`);
  await page.locator('#vlm-fetch-models').click();
  await page.locator('#vlm-model').click();
  // Opening the dropdown must list ALL models even when a model is already filled, filtering only while typing.
  await page.waitForFunction(() => document.querySelectorAll('.mp-menu:not([hidden]) .mp-option').length === 2);
  await page.locator('.mp-menu:not([hidden]) .mp-option', { hasText: 'deepseek-flash' }).click();
  await page.locator('#vlm-save').click();
  await page.locator('#settings-close').click();
  await page.locator('#settings-modal').waitFor({ state: 'hidden' });
  assert.equal(await page.locator('#agent-model-input').inputValue(), 'deepseek-flash');
  // Sidebar picker opens directly without entering Settings and still lists all models.
  await page.locator('#agent-model-input').click();
  await page.waitForFunction(() => document.querySelectorAll('.mp-menu:not([hidden]) .mp-option').length === 2);
  await page.keyboard.press('Escape');

  await page.locator('#agent-tab-ctx').click();
  await page.waitForSelector('#agent-ctx-view:not([hidden])');
  assert((await page.locator('#ctx-tools-count').textContent())?.includes('4'));
  await page.locator('#agent-tab-term').click();
  await page.waitForSelector('#agent-term-view:not([hidden])');

  // Wait for sandboxed Pi PTY to report connected (seatbelt/bwrap tag in #agent-stats).
  await page.waitForFunction(
    () => /seatbelt|bwrap/.test(document.getElementById('agent-stats')?.textContent ?? ''),
    { timeout: 15000 },
  );
  // Allow Pi TUI startup to settle, then trigger /run via the Run Agent button.
  await page.waitForTimeout(1200);
  await page.locator('#agent-run').click();
  const deadline = Date.now() + 45000;
  while (turn <= calls.length && Date.now() < deadline) await page.waitForTimeout(100);

  assert.equal(toolResults.length, 3);
  assert.equal(toolResults[0].ok, true);
  assert.deepEqual(toolResults[0].definedSkills, ['hover_and_trim']);
  assert.equal((toolResults[1].execution as { status: string }).status, 'done');
  assert.deepEqual(
    (toolResults[1].execution as { modeHistory: { mode: string }[] }).modeHistory.map((m) => m.mode),
    ['hover', 'adjust'],
  );
  assert.equal(toolResults[2].executed, false);
  assert.equal((toolResults[2].execution as { reason: string }).reason, 'support_missing');
  await page.screenshot({ path: join(out, 'agent-sandbox-pi.png') });

  // Pi gives control back as its turn ends.
  await pillLeaves('running');
  await page.waitForFunction(
    () => ['play', 'agent-run'].every((id) => !(document.getElementById(id) as HTMLButtonElement).disabled),
    undefined,
    { timeout: 2000 },
  );
  await banner.waitFor({ state: 'hidden' });

  // Pi holds control through its turn, and the operator stops it from the banner.
  await page.locator('#control-chip').click();
  await bannerSays('Agents held off');
  // Run Agent hands the operator's control straight to Pi.
  stall = true;
  await page.locator('#agent-run').click();
  await until(() => stalled > 0, "Pi's turn");
  await bannerSays('Controlled by pi');
  assert.equal(await page.locator('#agent-state-pill').getAttribute('data-state'), 'running');
  await each(['#play', '#reset', '#agent-run', '#agent-clear', '#eval-mode', '#agent-policy'], false);
  await each(['#ghostty-host', '#agent-tab-ctx', '#head', '#control-take-over'], true);
  await page.screenshot({ path: join(out, 'agent-pi-holds.png') });
  // The interrupt ends the turn and leaves Pi running: it takes another one. Two interrupts within half a second
  // could end Pi itself, so this one stands apart from the last.
  await page.waitForTimeout(1000);
  await doubleTakeOver();
  await pillLeaves('running');
  await bannerSays('Agents held off');
  const before = stalled;
  await page.waitForTimeout(1000);
  await page.locator('#agent-run').click();
  await until(() => stalled > before, 'another turn of Pi');
  await bannerSays('Controlled by pi');
  await page.locator('#control-take-over').click();
  await pillLeaves('running');
  await bannerSays('Agents held off');
  stall = false;
  // The page ignores a hand-back within a second of a take-over.
  await page.waitForTimeout(1000);
  await page.locator('#control-hand-back').click();
  await banner.waitFor({ state: 'hidden' });

  // 4. Match legacy CLI script tick-for-tick to confirm zero regression.
  const script = readTeleopProgram(program);
  const path = join(out, 'precision.rec.json');
  const cli = Bun.spawn(
    [process.execPath, 'src/host/cli.ts', 'run', 'examples/push.json', '--teleop', 'examples/precision.teleop.json', '--time-limit', '5', '--record', path],
    { cwd: root, stdout: 'ignore', stderr: 'inherit' },
  );
  assert.equal(await cli.exited, 0);
  const reference = readRecording(await Bun.file(path).json(), spec, readTrace);
  const recorded = await page.evaluate(
    async ({ push, script }) => {
      const sim = window.ymir!;
      await sim.load(push, 42, 'teleop');
      for (const entry of script.steps) {
        await sim.step(entry.tick - sim.state().sample.tick);
        await sim.teleop(entry.action);
      }
      await sim.step(3000 - sim.state().sample.tick);
      return sim.recording();
    },
    { push, script },
  );
  assert.equal(recorded.policy.version, 1);
  assert.deepEqual(recorded.issued, reference.issued);
  assert.deepEqual(recorded.samples.at(-1)?.joints, reference.samples.at(-1)?.joints);

  await page.locator('#eval-mode').click();
  await page.waitForSelector('#policy:not([hidden])');

  // 5. An external agent over MCP, on a page that has just loaded and never opened the Agent workspace.
  const sockets: string[] = [];
  // What the terminal sends to Pi: keys, and its own answers to Pi's queries.
  const typed: string[] = [];
  page.on('websocket', (socket) => {
    const { pathname } = new URL(socket.url());
    sockets.push(pathname);
    if (pathname === '/agent/pty')
      socket.on('framesent', ({ payload }) => {
        const message = JSON.parse(String(payload));
        if (message.type === 'input') typed.push(message.data);
      });
  });
  let bridge: WebSocketRoute | undefined;
  let host: WebSocketRoute | undefined;
  // While set, what the page says about control does not reach the host.
  let mute = false;
  const fromPage: Record<string, unknown>[] = [];
  await page.routeWebSocket('**/agent/bridge?*', (ws) => {
    bridge = ws;
    const server = (host = ws.connectToServer());
    ws.onMessage((message) => {
      const sent = JSON.parse(String(message));
      fromPage.push(sent);
      if (!mute || !['take_control', 'hand_back', 'hold_agents'].includes(String(sent.type)))
        server.send(message);
    });
  });
  const openPage = async () => {
    fromPage.length = 0;
    await page.reload();
    await page.waitForFunction(() => Boolean(window.ymir));
    await until(() => fromPage.some((m) => m.type === 'focus'), 'the bridge at load');
  };
  await openPage();
  assert.equal(await page.locator('#eval-mode').getAttribute('aria-pressed'), 'true');

  // From 1100 px wide upward, the control chip stays on the toolbar row without overlapping neighbors.
  for (const width of [1400, 1200, 1100]) {
    await page.setViewportSize({ width, height: 900 });
    await page.waitForSelector('#control-chip:not([hidden])');
    const boxesOpen = await page.evaluate(() => {
      const box = (id: string) => document.getElementById(id)!.getBoundingClientRect();
      return {
        sidebar: box('sidebar'),
        tools: box('view-tools'),
        chip: box('control-chip'),
        dock: box('control-dock'),
      };
    });
    assert(Math.abs(boxesOpen.chip.y - boxesOpen.tools.y) <= 2, `chip wrapped at ${width}px`);
    assert(boxesOpen.tools.x >= boxesOpen.sidebar.right + 4, `toolbar overlapped sidebar at ${width}px`);
    assert(boxesOpen.chip.x >= boxesOpen.tools.right + 4, `chip overlapped toolbar at ${width}px`);
    assert(boxesOpen.chip.right <= boxesOpen.dock.x - 4, `chip overlapped control dock at ${width}px`);

    await page.locator('#control-close').click();
    await page.waitForSelector('#control-open:not([hidden])');
    const boxesClosed = await page.evaluate(() => {
      const box = (id: string) => document.getElementById(id)!.getBoundingClientRect();
      return {
        tools: box('view-tools'),
        chip: box('control-chip'),
        open: box('control-open'),
      };
    });
    assert(
      Math.abs(boxesClosed.chip.y - boxesClosed.tools.y) <= 2,
      `chip wrapped (dock closed) at ${width}px`,
    );
    assert(Math.abs(boxesClosed.open.y - boxesClosed.chip.y) <= 2, `open wrapped at ${width}px`);
    assert(boxesClosed.chip.right <= boxesClosed.open.x - 4, `chip overlapped control-open at ${width}px`);
    await page.locator('#control-open').click();
    await page.waitForSelector('#control-dock:not([hidden])');
  }
  await page.setViewportSize({ width: 1440, height: 900 });

  const client = new Client({ name: 'browser-test-agent', version: '0' });
  await client.connect(new StreamableHTTPClientTransport(new URL('/mcp', page.url())));
  const call = async (name: string, args: Record<string, unknown> = {}) => {
    const { content, isError } = await client.callTool({ name, arguments: args });
    const text = (content[0] as { text: string }).text;
    return { text, isError: Boolean(isError), images: content.filter((block) => block.type === 'image') };
  };
  const run = async (name: string, args?: Record<string, unknown>) => {
    const result = await call(name, args);
    assert(!result.isError, `${name}: ${result.text}`);
    return result;
  };

  // A busy page refuses, and stays as it is.
  await page.locator('#scene-builder-open').click();
  await page.locator('#sb-task-id').click();
  await page.evaluate(() => {
    const seen = ((window as unknown as { seen: string[] }).seen = []) as string[];
    document.getElementById('sb-task-id')!.addEventListener('blur', () => seen.push('blur'));
    const pane = document.getElementById('scene-builder-pane')!;
    new MutationObserver(() => seen.push('inert')).observe(pane, { attributeFilter: ['inert'] });
  });
  assert.equal((await call('observe')).text, 'workbench_busy: the Scene Builder is open');
  assert.deepEqual(await page.evaluate(() => (window as unknown as { seen: string[] }).seen), []);
  assert.equal(await page.evaluate(() => document.activeElement?.id), 'sb-task-id');

  // If an agent locks the page while Scene Builder is open, the pane goes inert and an active drag reverts.
  const poseBeforeDrag = await page.evaluate(() =>
    window.ymir!.state().sample.objectPoses[0].slice(0, 3),
  );
  const hitPoint = await page.evaluate(() => {
    const [px, py, pz] = window.ymir!.state().sample.objectPoses[0];
    const { projection } = window.ymir!.capture('orbit');
    const m = projection.worldFromCameraColumnMajor;
    const dx = px - m[12],
      dy = py - m[13],
      dz = pz - m[14];
    const cx = m[0] * dx + m[1] * dy + m[2] * dz;
    const cy = m[4] * dx + m[5] * dy + m[6] * dz;
    const cz = -(m[8] * dx + m[9] * dy + m[10] * dz);
    const fy = (0.5 * projection.height) / Math.tan((projection.verticalFovDeg * Math.PI) / 360);
    const sidebarW = document.getElementById('sidebar')!.offsetWidth + 20;
    const dockW = document.getElementById('control-dock')!.offsetWidth + 20;
    const shiftX = (sidebarW - dockW) * 0.5;
    const canvas = document.getElementById('canvas')!;
    const stage = document.getElementById('stage')!;
    const rect = canvas.getBoundingClientRect();
    const estX = rect.left + projection.width * 0.5 + shiftX + (cx / cz) * fy;
    const estY = rect.top + projection.height * 0.5 - (cy / cz) * fy;
    for (let oy = -60; oy <= 60; oy += 6) {
      for (let ox = -60; ox <= 60; ox += 6) {
        const clientX = Math.round(estX + ox);
        const clientY = Math.round(estY + oy);
        canvas.dispatchEvent(new PointerEvent('pointermove', { clientX, clientY, bubbles: true }));
        if (stage.classList.contains('sb-hover-obj')) return { x: clientX, y: clientY };
      }
    }
    return null;
  });
  assert(hitPoint, 'Expected to find a draggable object on the Scene Builder canvas');
  await page.mouse.move(hitPoint.x, hitPoint.y);
  await page.mouse.down();
  assert.equal(
    await page.locator('#stage').evaluate((node) => node.classList.contains('sb-dragging')),
    true,
  );
  // A tiny motion must never preview. Cancellation must restore the displayed meshes as well as the task.
  const orbitImage = async () => Bun.hash(await page.evaluate(() => window.ymir!.capture('orbit').png));
  const beforePreview = await orbitImage();
  await page.mouse.move(hitPoint.x + 1, hitPoint.y);
  assert.equal(await orbitImage(), beforePreview, 'Sub-threshold motion changed the scene');
  await page.mouse.up();
  assert.equal(await orbitImage(), beforePreview);
  await page.mouse.move(hitPoint.x, hitPoint.y);
  await page.mouse.down();
  await page.mouse.move(hitPoint.x + 80, hitPoint.y + 45);
  assert.notEqual(await orbitImage(), beforePreview);
  await page.locator('#canvas').dispatchEvent('pointercancel', { pointerId: 1 });
  assert.equal(await page.locator('#stage').evaluate((node) => node.classList.contains('sb-dragging')), false);
  assert.equal(await orbitImage(), beforePreview, 'Cancelled drag left a preview behind');
  await page.mouse.up();
  await page.mouse.move(hitPoint.x, hitPoint.y);
  await page.mouse.down();
  await page.mouse.move(hitPoint.x + 80, hitPoint.y + 45, { steps: 5 });
  bridge!.send(
    JSON.stringify({
      type: 'control_state',
      state: 'agent',
      holder: { kind: 'pi', name: 'pi' },
      calls: 0,
      goalMet: false,
    }),
  );
  assert.equal(await page.locator('#scene-builder-pane').evaluate((n: HTMLElement) => n.inert), true);
  assert.equal(await live('#sb-clear'), false);
  await page.mouse.up();
  bridge!.send(JSON.stringify({ type: 'control_state', state: 'free', calls: 0, goalMet: false }));
  assert.equal(await page.locator('#scene-builder-pane').evaluate((n: HTMLElement) => n.inert), false);
  await page.mouse.move(hitPoint.x, hitPoint.y);
  assert.equal(
    await page.locator('#stage').evaluate((node) => node.classList.contains('sb-hover-obj')),
    true,
  );
  const exportedAfterRevert = await page.evaluate(async () => {
    let exportedText = '';
    const origCreate = URL.createObjectURL;
    const origClick = HTMLAnchorElement.prototype.click;
    URL.createObjectURL = (obj: Blob | MediaSource) => {
      if (obj instanceof Blob) void obj.text().then((t) => (exportedText = t));
      return 'blob:ymir-test';
    };
    HTMLAnchorElement.prototype.click = () => {};
    try {
      document.getElementById('sb-export')!.click();
      await new Promise((r) => setTimeout(r, 30));
    } finally {
      URL.createObjectURL = origCreate;
      HTMLAnchorElement.prototype.click = origClick;
    }
    return JSON.parse(exportedText) as { scene: { objects: { positionM: number[] }[] } };
  });
  const builderPos = exportedAfterRevert.scene.objects[0].positionM;
  assert(
    Math.hypot(builderPos[0] - poseBeforeDrag[0], builderPos[1] - poseBeforeDrag[1]) < 1e-3,
    'Scene Builder local object moved after drag ended under lock',
  );
  assert.deepEqual(
    await page.evaluate(() => window.ymir!.state().sample.objectPoses[0].slice(0, 3)),
    poseBeforeDrag,
  );
  await page.locator('#sb-back').click();
  // An evaluation under way keeps agents out. Script debug runs one without the model policy's gateway.
  await page.locator('#inspect').click();
  await page.locator('#script-debug').check();
  await page.locator('#apply:enabled').waitFor();
  await page.keyboard.press('Escape');
  await page.evaluate(() => window.ymir!.step(1));
  assert.equal((await call('observe')).text, 'workbench_busy: an evaluation is in progress');
  await page.locator('#reset').click();
  await page.waitForFunction(() => window.ymir!.state().sample.tick === 0);
  assert.equal(await page.locator('#eval-mode').getAttribute('aria-pressed'), 'true');

  const first = await run('observe', { frames: 1 });
  assert.deepEqual(first.images.map((image) => image.mimeType), ['image/jpeg']);
  assert.equal(await page.locator('#agent-mode').getAttribute('aria-pressed'), 'true');
  assert.equal(await page.locator('#ghostty-host').textContent(), 'browser-test-agent is in control of this tab.');
  assert.equal(await page.locator('#ghostty-host canvas').count(), 0);
  assert(!sockets.includes('/agent/pty'), 'An external agent started Pi');

  // Keyframes are kept between the agent's calls.
  await run('play');
  await run('observe', { frames: 1 });
  await page.waitForTimeout(2000);
  assert.equal((await run('observe', { frames: 4 })).images.length, 4);

  // The operator's view is no part of what the agent sees.
  await run('pause');
  const orbit = () => page.evaluate(() => window.ymir!.capture('orbit').projection.worldFromCameraColumnMajor);
  const [headBefore, orbitBefore] = [await run('observe', { frames: 1 }), await orbit()];
  const stage = (await page.locator('#canvas').boundingBox())!;
  const [x, y] = [stage.x + stage.width / 2, stage.y + stage.height / 3];
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x + 120, y + 30, { steps: 6 });
  await page.mouse.up();
  await page.waitForTimeout(300);
  assert.notDeepEqual(await orbit(), orbitBefore, 'Expected the drag to turn the Orbit view');
  const headAfter = await run('observe', { frames: 1 });
  assert.equal(headAfter.images[0].data, headBefore.images[0].data);
  await run('play');

  const status = JSON.parse((await run('status')).text);
  assert.equal(status.prompt, await page.locator('#task-prompt').inputValue());
  assert.equal(status.paused, false);
  assert.equal(status.control.state, 'agent');
  assert.equal(status.control.holder.name, 'browser-test-agent');
  assert.equal(await page.locator('#agent-state-pill').getAttribute('data-state'), 'running');
  assert.deepEqual(JSON.parse((await run('reset')).text), { reset: true, goalMet: false });
  await page.screenshot({ path: join(out, 'agent-external.png') });

  // While the agent holds, the operator can watch and not act.
  await bannerSays('Controlled by browser-test-agent');
  const lockedControls = [
    '#play', '#step', '#reset', '#task-card', '#task-prev', '#task-next', '#task-browse', '#open-task',
    '#scene-builder-open', '#task-prompt', '#prompt-rewrite-btn', '#eval-mode', '#teleop-mode', '#agent-mode',
    '#replay-mode', '#agent-run', '#agent-clear', '#agent-policy', '#agent-model-input',
    '#agent-custom-instructions', '#time-limit', '#model', '#apply', '#vlm-save', '#teleop-stop',
    '#ghostty-host',
  ];
  const liveControls = [
    '#orbit', '#head', '#fit', '#capture', '#viewport-renderer', '#inspect', '#ghost',
    '#language', '#settings-open', '#settings-close', '#sidebar-close', '#control-close', '#agent-tab-ctx',
    '#agent-vision-toggle', '#agent-vision-cams', '#teleop-camera-bar', '#agent-mcp-copy',
    '#agent-skill-copy', '#agent-skill-url-copy', '#control-take-over',
  ];
  await run('play');
  await page.waitForFunction(() => window.ymir!.state().sample.tick > 0);
  await each(lockedControls, false);
  await each([...liveControls, '#agent-export'], true);
  assert.equal(await page.locator('#seed button:enabled, #tasks button:enabled').count(), 0);
  assert.equal(await page.locator('#control-chip').isVisible(), false);
  await page.screenshot({ path: join(out, 'agent-external-holds.png') });

  // The keyboard is refused as the mouse is, including Teleop remote keys.
  await run('pause');
  const targetsBeforeKeys = await page.evaluate(() => [...window.ymir!.state().sample.targets]);
  await page.locator('#play').evaluate((button) => button.focus());
  for (const key of ['Space', 'Enter', 'ControlOrMeta+k', '/', 'Escape', 'w', 'a', 'q', 'r', 'h'])
    await page.keyboard.press(key);
  await page.locator('#canvas').evaluate((node) => node.focus());
  for (const key of ['w', 's', 'q', 'e', 'h', 'Space']) await page.keyboard.press(key);
  assert.deepEqual(
    await page.evaluate(() => [...window.ymir!.state().sample.targets]),
    targetsBeforeKeys,
  );
  assert.equal(await page.locator('#task-picker').isVisible(), false);
  assert.equal(JSON.parse((await run('status')).text).paused, true);
  // So is a control whose event still arrives, a dropped task file, or an attempt to open Scene Builder.
  const taskBeforeDrop = JSON.parse((await run('status')).text).taskName;
  await page.evaluate((rawTask) => {
    const dt = new DataTransfer();
    dt.items.add(
      new File([JSON.stringify({ ...rawTask, id: 'dropped-under-lock' })], 'dropped.json', {
        type: 'application/json',
      }),
    );
    window.dispatchEvent(new DragEvent('drop', { dataTransfer: dt, bubbles: true, cancelable: true }));
  }, push);
  await page.waitForTimeout(150);
  assert.equal(JSON.parse((await run('status')).text).taskName, taskBeforeDrop);
  assert.equal(await page.locator('[data-task="dropped-under-lock"]').count(), 0);
  await page.locator('#scene-builder-open').evaluate((btn: HTMLElement) => btn.click());
  assert.equal(await page.locator('#scene-builder-pane').isVisible(), false);
  assert.equal(await page.locator('#scene-builder-pane').evaluate((n: HTMLElement) => n.inert), true);
  await page.locator('#task-prompt').evaluate((field: HTMLTextAreaElement) => {
    field.dispatchEvent(new Event('input'));
    document.getElementById('eval-mode')!.dispatchEvent(new Event('click'));
  });
  await page.waitForTimeout(200);
  assert.equal(await page.locator('#agent-mode').getAttribute('aria-pressed'), 'true');

  await page.locator('#head').click();
  assert.equal(await page.locator('#head').getAttribute('aria-pressed'), 'true');
  await page.locator('#orbit').click();
  assert.equal(await page.locator('#orbit').getAttribute('aria-pressed'), 'true');
  await page.locator('#language').click();
  await bannerSays('由 browser-test-agent 控制中');
  await page.locator('#language').click();

  // The card tells the operator how to connect an agent.
  const mcpUrl = new URL('/mcp', page.url()).href;
  assert.equal(await page.locator('#agent-mcp-url').textContent(), mcpUrl);
  assert.equal(
    await page.locator('#agent-external-status').textContent(),
    await page.locator('#control-banner-text').textContent(),
  );
  await page.context().grantPermissions(['clipboard-read', 'clipboard-write']);
  const copied = async (button: string) => {
    await page.locator(button).click();
    await page.waitForFunction((id) => document.querySelector(id)!.textContent === 'Copied', button);
    return page.evaluate(() => navigator.clipboard.readText());
  };
  assert.equal(await copied('#agent-mcp-copy'), mcpUrl);
  const skill = await fetch(new URL('/agent/skill.md', page.url()));
  assert.equal(await copied('#agent-skill-copy'), await skill.text());
  const skillUrl = new URL('/agent/skill.md', page.url()).href;
  assert.equal(await page.locator('#agent-skill-url').textContent(), skillUrl);
  assert.match(await (await fetch(skillUrl)).text(), /^---\nname: ymir-manipulation\n/);
  assert.equal(await copied('#agent-skill-url-copy'), skillUrl);

  // Stop and take over, then hand back.
  const lift = {
    program: {
      format: 'ymir-ir@1',
      name: 'lift',
      entry: 'lift',
      modes: {
        lift: {
          arms: [{ side: 'left', move: { delta: [0, 0, 0.01] } }],
          on: [{ when: { kind: 'reached' }, to: { done: true } }],
        },
      },
    },
    frames: 1,
  };
  assert(!sockets.includes('/agent/pty'), 'An external agent started Pi');
  assert.equal(await doubleTakeOver(), 'control-hand-back', 'Expected the second click to land on Hand back');
  // These have reasons of their own to be disabled.
  const otherwiseOff = ['#task-prev', '#task-next', '#apply', '#step'];
  await each(lockedControls.filter((id) => !otherwiseOff.includes(id)), true);
  assert.equal(await page.locator('#control-chip').textContent(), 'Agents held off');
  assert.match((await call('exec', lift)).text, /^operator_holds_control: /);
  assert.equal(JSON.parse((await run('status')).text).control.state, 'operator');
  // Pi starts once the external agent no longer holds.
  await page.waitForSelector('#ghostty-host canvas');
  assert.equal(await page.locator('.agent-external').count(), 0);
  await page.screenshot({ path: join(out, 'agent-operator-holds.png') });
  await page.waitForTimeout(1000);
  await page.locator('#control-hand-back').click();
  await banner.waitFor({ state: 'hidden' });
  assert.match((await call('exec', lift)).text, /^control_lapsed: /);
  await run('observe');
  await run('exec', lift);
  await run('release');
  assert.equal(JSON.parse((await run('status')).text).control.state, 'free');

  // The chip holds agents off before one has come, and lets them in again.
  await page.locator('#control-chip').click();
  await bannerSays('Agents held off');
  assert.match((await call('observe')).text, /^operator_holds_control: /);
  await page.locator('#control-chip').click();
  await banner.waitFor({ state: 'hidden' });
  await run('observe');
  await run('release');

  // Teleop keys also change nothing when the Teleop workspace itself is open under an agent lock.
  await page.locator('#teleop-mode').click();
  await page.waitForSelector('#teleop-panel:not([hidden])');
  await page.waitForFunction(() => Boolean(window.ymir!.state().teleop));
  const teleopTargetsBefore = await page.evaluate(() => [...window.ymir!.state().sample.targets]);
  bridge!.send(
    JSON.stringify({
      type: 'control_state',
      state: 'agent',
      holder: { kind: 'pi', name: 'pi' },
      calls: 0,
      goalMet: false,
    }),
  );
  for (const key of ['w', 'a', 'q', 'r', 'h', 'Space']) await page.keyboard.press(key);
  await page.waitForTimeout(100);
  assert.deepEqual(
    await page.evaluate(() => [...window.ymir!.state().sample.targets]),
    teleopTargetsBefore,
  );
  bridge!.send(JSON.stringify({ type: 'control_state', state: 'free', calls: 0, goalMet: false }));
  await page.locator('#agent-mode').click();
  await page.waitForSelector('#agent-panel:not([hidden])');

  // A file import that began before the lock and finishes under it is dropped with the control message.
  const taskBeforeSlowImport = JSON.parse((await run('status')).text).taskName;
  await page.evaluate((rawTask) => {
    const file = new File(['{}'], 'slow-import.json', { type: 'application/json' });
    let finish!: (text: string) => void;
    const gate = new Promise<string>((resolve) => (finish = resolve));
    (window as unknown as { __finishSlowImport: () => void }).__finishSlowImport = () =>
      finish(JSON.stringify({ ...rawTask, id: 'slow-import-under-lock' }));
    file.text = () => gate;
    const dt = new DataTransfer();
    Object.defineProperty(dt, 'files', { value: [file] });
    const ev = new Event('drop', { bubbles: true, cancelable: true }) as DragEvent;
    Object.defineProperty(ev, 'dataTransfer', { value: dt });
    window.dispatchEvent(ev);
  }, push);
  // Pi's turn sends no `take`, so `control_state` locks the page while `file.text()` is still pending.
  bridge!.send(
    JSON.stringify({
      type: 'control_state',
      state: 'agent',
      holder: { kind: 'pi', name: 'pi' },
      calls: 0,
      goalMet: false,
    }),
  );
  await bannerSays('Controlled by pi');
  await page.evaluate(() => (window as unknown as { __finishSlowImport: () => void }).__finishSlowImport());
  await page.waitForSelector('#message:not([hidden])');
  assert.match((await page.locator('#message').textContent()) ?? '', /Controlled by pi/);
  assert.equal(await page.locator('[data-task="slow-import-under-lock"]').count(), 0);
  bridge!.send(JSON.stringify({ type: 'control_state', state: 'free', calls: 0, goalMet: false }));
  await banner.waitFor({ state: 'hidden' });
  assert.equal(JSON.parse((await run('status')).text).taskName, taskBeforeSlowImport);

  // A prompt rewrite that began before the lock and finishes under it does not change the task prompt.
  const promptBeforeRewrite = await page.locator('#task-prompt').inputValue();
  let releaseRewrite!: () => void;
  const rewriteHeld = new Promise<void>((resolve) => (releaseRewrite = resolve));
  let rewriteRequested = false;
  await page.route('**/vlm/chat', async (route) => {
    rewriteRequested = true;
    await rewriteHeld;
    const chunk = {
      choices: [
        {
          index: 0,
          delta: {
            role: 'assistant',
            content: JSON.stringify({
              status: 'ready',
              rewritten_prompt: 'Prompt rewritten while locked',
              initial_scene_description: 'Blocks on table',
            }),
          },
          finish_reason: null,
        },
      ],
    };
    const doneChunk = { choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] };
    await route.fulfill({
      status: 200,
      headers: { 'Content-Type': 'text/event-stream' },
      body: `data: ${JSON.stringify(chunk)}\n\ndata: ${JSON.stringify(doneChunk)}\n\ndata: [DONE]\n\n`,
    });
  });
  await page.locator('#prompt-rewrite-btn').click();
  await until(() => rewriteRequested, 'the prompt rewrite VLM request');
  await run('observe');
  await bannerSays('Controlled by browser-test-agent');
  releaseRewrite();
  await page.waitForFunction(() => document.getElementById('rw-dot')?.dataset.state === 'error');
  assert.equal(await page.locator('#task-prompt').inputValue(), promptBeforeRewrite);
  assert.equal(JSON.parse((await run('status')).text).prompt, promptBeforeRewrite);
  await page.unroute('**/vlm/chat');
  await run('release');
  await banner.waitFor({ state: 'hidden' });

  // Once Pi's terminal is open, an agent in control covers it and takes its keys until it lets go.
  const terminal = page.locator('#ghostty-host');
  if (detectSandboxKind() !== 'unsupported') {
    await page.waitForFunction(() => /seatbelt|bwrap/.test(document.getElementById('agent-stats')?.textContent ?? ''));
    await terminal.click();
    await page.keyboard.type('x');
    await until(() => typed.includes('x'), "a key in Pi's terminal");
    await page.keyboard.press('Backspace');
  }
  await run('observe');
  assert.equal(await page.locator('.agent-external').isVisible(), true);
  // The notice is legible, and the terminal behind it is dimmed.
  const opacity = (selector: string) =>
    page.locator(selector).evaluate((node) => {
      let product = 1;
      for (let at: Element | null = node; at; at = at.parentElement) product *= Number(getComputedStyle(at).opacity);
      return product;
    });
  assert.equal(await opacity('.agent-external'), 1);
  assert.equal(await opacity('#ghostty-host canvas'), 0.45);
  await page.keyboard.type('y');
  const box = (await terminal.boundingBox())!;
  await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
  await page.locator('#agent-tab-ctx').click();
  await page.locator('#agent-tab-term').click();
  await page.locator('#control-close').click();
  await page.locator('#control-open').click();
  await page.keyboard.type('y');
  await page.waitForTimeout(200);
  assert(!typed.includes('y'), "A key reached Pi's terminal while an external agent held control");
  assert.equal(await terminal.evaluate((node) => node.contains(document.activeElement)), false);
  await run('release');
  await page.locator('.agent-external').waitFor({ state: 'detached' });

  // While the operator holds control the page itself refuses an agent's call. The host sends none then, so the
  // messages are put on the socket here. The operator's own commands from Pi's terminal still run.
  const ask = async (method: string, params: unknown = {}) => {
    const id = crypto.randomUUID();
    bridge!.send(JSON.stringify({ type: 'rpc_req', id, method, params }));
    await until(() => fromPage.some((m) => m.id === id), method);
    return fromPage.find((m) => m.id === id)!;
  };
  await openPage();
  await run('observe');
  assert.equal(await page.locator('#ghostty-host canvas').count(), 0);
  bridge!.send(JSON.stringify({ type: 'control_state', state: 'operator', calls: 0, goalMet: false }));
  for (const method of ['take', 'observe', 'compile', 'exec', 'control'])
    assert.match(String((await ask(method)).error), /^operator_holds_control: /);
  for (const method of ['status', 'pause']) assert.equal((await ask(method)).ok, true);
  // With the Agent workspace open, Pi's terminal opens as soon as no external agent holds.
  await page.waitForSelector('#ghostty-host canvas');

  // A take-over right after a hand-back refuses the agent that the hand-back let in.
  const say = (state: string, holder?: unknown) =>
    bridge!.send(JSON.stringify({ type: 'control_state', state, holder, calls: 0, goalMet: false }));
  mute = true;
  await page.locator('#control-hand-back').click();
  await until(() => fromPage.some((m) => m.type === 'hand_back'), 'the hand-back');
  await page.locator('#control-take-over').evaluate((button: HTMLElement) => button.click());
  await until(() => fromPage.some((m) => m.type === 'take_control'), 'the take-over');
  say('free');
  say('agent', { kind: 'mcp', name: 'late-agent' });
  assert.match(String((await ask('observe')).error), /^operator_holds_control: /);
  say('operator');
  say('free');
  mute = false;

  // The page finds a restarted host again without a reload.
  const dropBridge = async () => {
    fromPage.length = 0;
    await Promise.all([host!.close(), bridge!.close()]);
  };
  const bridgeBack = () => until(() => fromPage.some((m) => m.type === 'focus'), 'the bridge to open again');
  await dropBridge();
  await bridgeBack();
  await run('observe');
  await bannerSays('Controlled by browser-test-agent');
  // The operator's hold outlives the bridge: the page says it again before anything else.
  await page.locator('#control-take-over').click();
  await bannerSays('Agents held off');
  await until(() => fromPage.some((m) => m.type === 'take_control'), 'the take-over');
  await dropBridge();
  await page.locator('#control-chip').waitFor({ state: 'hidden' });
  await bannerSays('Agents held off');
  await bridgeBack();
  assert.equal(fromPage[0].type, 'hold_agents');
  assert.match((await call('observe')).text, /^operator_holds_control: /);
  await bannerSays('Agents held off');
  // Handing back works without the bridge too, and is not undone by its return.
  await dropBridge();
  await page.locator('#control-chip').waitFor({ state: 'hidden' });
  await page.locator('#control-hand-back').click();
  await banner.waitFor({ state: 'hidden' });
  await bridgeBack();
  await run('observe');
  await run('release');
  await banner.waitFor({ state: 'hidden' });

  // A hold from the chip that has not reached the host yet still survives a dropped bridge.
  mute = true;
  await page.locator('#control-chip').click();
  await until(() => fromPage.some((m) => m.type === 'hold_agents'), 'the unconfirmed hold');
  mute = false;
  await dropBridge();
  await bannerSays('Agents held off');
  await bridgeBack();
  assert.equal(fromPage[0].type, 'hold_agents');
  assert.match((await call('observe')).text, /^operator_holds_control: /);
  await page.locator('#control-hand-back').click();
  await banner.waitFor({ state: 'hidden' });

  // pagehide stops reconnects, and a persisted pageshow resumes them.
  await page.evaluate(() =>
    window.dispatchEvent(new PageTransitionEvent('pagehide', { persisted: true })),
  );
  await dropBridge();
  await page.waitForTimeout(3200);
  assert.equal(fromPage.length, 0, 'Expected no reconnect within 3 s after pagehide');
  await page.evaluate(() =>
    window.dispatchEvent(new PageTransitionEvent('pageshow', { persisted: true })),
  );
  await bridgeBack();
  await run('observe');
  await run('release');
  await banner.waitFor({ state: 'hidden' });
  await client.close();

  // A host that does not answer at load leaves its reason in the console, and nothing to connect to.
  const warnings: string[] = [];
  page.on('console', (message) => message.type() === 'warning' && warnings.push(message.text()));
  await page.route('**/agent/config', (route) => route.fulfill({ status: 503 }));
  await page.reload();
  await page.waitForFunction(() => Boolean(window.ymir));
  await until(() => warnings.some((text) => text.includes('HTTP 503')), 'the reason in the console');
  for (const id of ['#agent-external', '#control-chip', '#control-banner'])
    assert.equal(await page.locator(id).evaluate((node: HTMLElement) => node.hidden), true, id);
  assert.deepEqual(errors, []);

  return {
    out,
    tick: unlimitedFrame.sample.tick,
    recordingTicks: validated.spec.horizonTicks,
    errors,
  };
}, undefined, undefined, undefined, {
  baseUrl: `http://127.0.0.1:${mockVlm.port}`,
  model: 'gpt-5.4',
  apiKey: 'sk-test-models-fetch',
  startup: true,
});
} finally {
  await mockVlm.stop(true);
}

console.log(JSON.stringify(summary, null, 2));
if (Bun.env.YMIR_KEEP_ARTIFACTS !== '1') await rm(out, { recursive: true, force: true });
