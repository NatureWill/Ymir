import { viewportMemory } from '../src/host/bench-view';
import { mkdir } from 'node:fs/promises';
import { join } from 'node:path';
import { inWorkbench } from '../src/host/browser';
import type { Presentation } from '../src/web/viewport';

const [, , out, backend, duration = '600'] = process.argv;
if (!out || backend !== 'webgpu' || !(Number(duration) > 0))
  throw Error('Supply a new directory, webgpu, and seconds');
await mkdir(out);
const task = await Bun.file('examples/stack-three.json').json();
await inWorkbench(async (page) => {
  const browser = page.context().browser()!;
  const cdp = await browser.newBrowserCDPSession();
  await page.setViewportSize({ width: 1920, height: 1080 });
  await page.addStyleTag({
    content:
      '#stage{position:fixed!important;inset:0!important;width:100vw!important;height:100vh!important}',
  });
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  const select = async (mode: string) => {
    await page.evaluate(
      (mode) =>
        new Promise<void>((resolve, reject) => {
          const el = document.querySelector<HTMLSelectElement>('#viewport-renderer')!;
          const timer = setTimeout(() => reject(Error('Failed to present ' + mode)), 15000);
          function onFrame(event: Event) {
            const f = (event as CustomEvent<Presentation>).detail;
            if (f.backend === mode) {
              clearTimeout(timer);
              window.removeEventListener('ymir-present', onFrame);
              resolve();
            }
          }
          window.addEventListener('ymir-present', onFrame);
          el.value = mode;
          el.dispatchEvent(new Event('change'));
        }),
      mode,
    );
  };
  const head = await page.evaluate(() => window.ymir!.capture('head').png);
  const modes = [backend, 'webgl'];
  for (let i = 0; i < 50; i++) await select(modes[i % modes.length]);
  if (head !== (await page.evaluate(() => window.ymir!.capture('head').png))) throw Error('Head changed');
  await page.evaluate((task) => window.ymir!.load(task, 42, 'teacher'), task);
  await select(backend);
  await page.evaluate(() => {
    let frames = 0;
    window.addEventListener('ymir-present', (event) => {
      const f = (event as CustomEvent<Presentation>).detail;
      document.body.dataset.trace = JSON.stringify({ frames: ++frames, ...f });
    });
    const canvas = document.querySelector<HTMLCanvasElement>('#canvas')!;
    canvas.setPointerCapture = canvas.releasePointerCapture = () => {};
    const send = (type: string, x: number) =>
      canvas.dispatchEvent(
        new PointerEvent(type, {
          pointerId: 14,
          pointerType: 'mouse',
          button: 0,
          buttons: 1,
          clientX: x,
          clientY: 500,
          bubbles: true,
        }),
      );
    send('pointerdown', 900);
    let i = 0;
    setInterval(() => send('pointermove', 900 + 120 * Math.sin(++i * 0.03)), 1000 / 30);
    document.getElementById('play')!.click();
  });
  const started = performance.now();
  const traces = [];
  do {
    await page.waitForTimeout(Math.min(10000, Number(duration) * 1000));
    const [memory, trace] = await Promise.all([
      viewportMemory(cdp),
      page.evaluate(() => JSON.parse(document.body.dataset.trace!)),
    ]);
    if (trace.backend !== backend || errors.length || trace.frames === traces.at(-1)?.frames)
      throw Error(JSON.stringify({ trace, errors }));
    const entry = { elapsed: (performance.now() - started) / 1000, ...trace, memory };
    traces.push(entry);
    await Bun.write(join(out, 'trace.json'), JSON.stringify({ backend, switches: 50, traces }, null, 2));
  } while (performance.now() - started < Number(duration) * 1000);
  console.log(JSON.stringify({ backend, switches: 50, frames: traces.at(-1)?.frames, out }));
});
