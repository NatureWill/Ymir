import { mkdir } from 'node:fs/promises';
import { cpus } from 'node:os';
import { InputError } from '../sim/contract';
import type { Presentation, ViewportRenderer } from '../web/viewport';
import type { CDPSession } from 'playwright-core';
import { inWorkbench } from './browser';

// RSS includes shared mappings. Keep the processes separate.
export async function viewportMemory(cdp: CDPSession) {
  const { processInfo } = await cdp.send('SystemInfo.getProcessInfo');
  const processes = processInfo.filter((p) => ['GPU', 'browser', 'renderer'].includes(p.type));
  if (process.platform === 'win32' || !Bun.which('ps') || !processes.length) return [];
  const result = Bun.spawnSync(['ps', '-o', 'pid=,rss=', '-p', processes.map((p) => p.id).join(',')]);
  if (result.exitCode !== 0) return [];
  const rss = Object.fromEntries(
    result.stdout
      .toString()
      .trim()
      .split('\n')
      .map((row) => row.trim().split(/\s+/).map(Number)),
  );
  return processes.map((p) => ({ pid: p.id, type: p.type, rssKiB: rss[p.id] }));
}
function percentile(values: number[], q: number) {
  return values.sort((a, b) => a - b)[Math.ceil(q * values.length) - 1] ?? null;
}
function metrics(frames: Presentation[], ms: number) {
  const intervals = frames.slice(1).map((f, i) => f.time - frames[i].time);
  const ticks = new Set(frames.map((f) => f.tick)).size;
  return {
    ms,
    ticks,
    poseFPS: (ticks * 1000) / ms,
    fps: (frames.length * 1000) / ms,
    p50: percentile(intervals, 0.5),
    p95: percentile(intervals, 0.95),
    p99: percentile(intervals, 0.99),
    latencyP95: percentile(
      frames.map((f) => f.latencyMs),
      0.95,
    ),
    prepareP95: percentile(
      frames.map((f) => f.prepareMs),
      0.95,
    ),
    queueP95: percentile(
      frames.flatMap((f) => f.queueMs ?? []),
      0.95,
    ),
    last: frames.at(-1),
  };
}

export async function benchView(
  renderer: ViewportRenderer,
  file: string,
  out: string,
  width: number,
  height: number,
  rounds: number,
  seed: number,
) {
  if (
    ![width, height, rounds, seed].every(Number.isSafeInteger) ||
    width < 64 ||
    height < 64 ||
    width > 4096 ||
    height > 4096 ||
    rounds < 1 ||
    rounds > 100
  )
    throw new InputError('/arguments', 'Use 64–4096 pixels and 1–100 rounds');
  const task = await Bun.file(file).json();
  await mkdir(out);
  return inWorkbench(async (page) => {
    page.on('console', (m) => {
      if (['error', 'warning'].includes(m.type())) console.error(m.text().slice(0, 500));
    });
    await page.setViewportSize({ width, height });
    await page.addStyleTag({
      content:
        '#stage{position:fixed!important;inset:0!important;width:100vw!important;height:100vh!important}',
    });
    const cdp = await page.context().browser()!.newBrowserCDPSession();
    const physicsHz = await page.evaluate(() => window.ymir!.physicsHz);
    const runs = [];
    for (let run = 1; run <= rounds; run++) {
      const data = await page.evaluate(
        async ({ task, seed, renderer }) => {
          const app = window.ymir!,
            frames: Presentation[] = [];
          const listen = (event: Event) => {
            const f = (event as CustomEvent<Presentation>).detail;
            if (frames.at(-1)?.time === f.time) frames.pop();
            frames.push(f);
          };
          window.addEventListener('ymir-present', listen);
          const raf = () => new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
          const active = () => document.querySelector<HTMLElement>('#render-choice')!.dataset.active;
          async function until(condition: () => boolean) {
            const start = performance.now();
            while (!condition()) {
              if (performance.now() - start > 120000 || active()?.includes('Fallback'))
                throw Error('Viewport: ' + active());
              await raf();
            }
          }
          const choose = (name: string) => {
            const el = document.querySelector<HTMLSelectElement>('#viewport-renderer')!;
            el.value = name;
            el.dispatchEvent(new Event('change'));
          };
          choose('webgl');
          const session = await app.load(task, seed, 'teacher');
          if (session.policy.id !== 'teacher' || session.seed !== seed)
            throw Error('Expected a teacher task with the requested seed');
          await raf();
          await raf();
          frames.length = 0;
          const start = performance.now();
          choose(renderer);
          await until(() => frames.some((f) => f.backend === renderer));
          const firstMs = performance.now() - start;
          const c = document.querySelector<HTMLCanvasElement>('#canvas')!;
          const send = (type: string, x: number) =>
            c.dispatchEvent(
              new PointerEvent(type, {
                pointerId: 13,
                pointerType: 'mouse',
                button: 0,
                buttons: type === 'pointerup' ? 0 : 1,
                clientX: x,
                clientY: 400,
                bubbles: true,
              }),
            );
          c.setPointerCapture = c.releasePointerCapture = () => {};
          send('pointerdown', 500);
          for (let i = 0; i < 15; i++) {
            send('pointermove', 500 + i);
            await raf();
          }
          frames.length = 0;
          const dragStart = performance.now();
          for (let i = 0; i < 120; i++) {
            send('pointermove', 514 + 2 * Math.min(i + 1, 119 - i));
            await raf();
          }
          const dragMs = performance.now() - dragStart,
            drag = frames.splice(0);
          send('pointerup', 514);
          Reflect.deleteProperty(c, 'setPointerCapture');
          Reflect.deleteProperty(c, 'releasePointerCapture');
          await raf();
          await raf();
          frames.length = 0;
          const changes: { tick: number; time: number }[] = [];
          const changed = (e: Event) =>
            changes.push({ tick: (e as CustomEvent<number>).detail, time: performance.now() });
          window.addEventListener('ymir-pose', changed);
          const motionStart = performance.now();
          document.getElementById('play')!.click();
          await until(() => app.state().done);
          const state = app.state();
          // A held final pose may keep its previous presentation.
          const finished = performance.now();
          await until(() => frames.at(-1)?.tick === state.sample.tick || performance.now() - finished > 500);
          if (!frames.some((f) => f.tick > 0)) throw Error('No motion presentations');
          const elapsedMs = performance.now() - motionStart;
          window.removeEventListener('ymir-pose', changed);
          // Trim only a stationary tail, never a gap between changing states.
          // Use input activity to keep dropped frames in the denominator.
          const lastChange = changes.at(-1);
          if (!lastChange) throw Error('No measured pose changes');
          const presented = frames.filter((f) => f.tick > 0);
          const motion = presented.filter((f) => f.tick <= lastChange.tick);
          const motionMs = Math.max(lastChange.time, motion.at(-1)?.time ?? 0) - motionStart;
          window.removeEventListener('ymir-present', listen);
          return {
            firstMs,
            drag,
            dragMs,
            changes,
            presented,
            elapsedMs,
            motion,
            motionMs,
            result: state.result,
            session,
          };
        },
        { task, seed, renderer },
      );
      await Bun.write(out + '/round-' + run + '.json', JSON.stringify(data));
      runs.push({
        memory: await viewportMemory(cdp),
        firstMs: data.firstMs,
        drag: metrics(data.drag, data.dragMs),
        motion: metrics(data.motion, data.motionMs),
        episode: metrics(data.presented, data.elapsedMs),
        changedTicks: data.changes.length,
        result: data.result,
      });
      await page.locator('#stage').screenshot({ path: out + '/round-' + run + '.png' });
    }
    function range(values: number[]) {
      return values.length
        ? { median: percentile(values, 0.5), min: Math.min(...values), max: Math.max(...values) }
        : null;
    }
    const report = {
      renderer,
      width,
      height,
      task,
      seed,
      rounds,
      physics: { id: 'mujoco-wasm', physicsHz, policy: 'teacher' },
      hardware: cpus()[0].model,
      chrome: page.context().browser()?.version(),
      build: Bun.spawnSync(['git', 'rev-parse', 'HEAD']).stdout.toString().trim(),
      endpoint: 'First animation callback after submission or GPU queue completion',
      episodeFPS: range(runs.map((r) => r.episode.poseFPS)),
      motionFPS: range(runs.map((r) => r.motion.poseFPS)),
      dragFPS: range(runs.map((r) => r.drag.fps)),
      motionIntervalP95: range(runs.flatMap((r) => r.motion.p95 ?? [])),
      motionLatencyP95: range(runs.flatMap((r) => r.motion.latencyP95 ?? [])),
      firstMs: range(runs.map((r) => r.firstMs)),
      runs,
    };
    await Bun.write(out + '/result.json', JSON.stringify(report, null, 2));
    return report;
  });
}
