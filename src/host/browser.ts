import { existsSync } from 'node:fs';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { chromium, type Page } from 'playwright-core';
import { build } from './build';
import { serve } from './serve';
import type { ServerVlmConfig } from './vlm';
import type { GloveGrip } from '../physics/glove-grip';
import type {} from '../web/automation';

export interface HeadlessWorkbench {
  page: Page;
  close: () => Promise<void>;
}

interface PageOptions {
  station?: string;
  gloveGrip?: GloveGrip | 'off';
}

export interface WorkbenchSession extends AsyncDisposable {
  inPage<T>(run: (page: Page) => Promise<T>, options?: PageOptions): Promise<T>;
  close(): Promise<void>;
}

interface SessionOptions {
  workbenchUrl?: string;
  vlm?: ServerVlmConfig;
}

async function launchWorkbench({ workbenchUrl, vlm }: SessionOptions) {
  const directory = await mkdtemp(join(tmpdir(), 'ymir-view-'));
  let server: ReturnType<typeof serve> | undefined;
  let browser: Awaited<ReturnType<typeof chromium.launch>> | undefined;
  let closed = false;
  const close = async () => {
    if (closed) return;
    closed = true;
    if (browser) {
      const timeout = Promise.withResolvers<void>();
      const timer = setTimeout(timeout.resolve, 5_000);
      await Promise.race([browser.close().catch(() => {}), timeout.promise]);
      clearTimeout(timer);
    }
    await server?.stop(true);
    await rm(directory, { recursive: true, force: true }).catch(() => {});
  };
  const executablePath =
    Bun.env.CHROME_BIN ??
    [
      '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
      Bun.which('chromium'),
      Bun.which('chromium-browser'),
      Bun.which('google-chrome'),
      Bun.which('google-chrome-stable'),
      chromium.executablePath(),
    ].find((p): p is string => !!p && existsSync(p));
  try {
    if (!workbenchUrl) {
      await build(directory, { precompress: false, linkWorkcell: true });
      server = serve(0, directory, undefined, undefined, vlm);
      workbenchUrl = String(server.url);
    }
    if (!executablePath)
      throw new Error('Set CHROME_BIN to a Chrome or Chromium executable for camera capture');
    browser = await chromium.launch({
      executablePath,
      headless: true,
      args: [
        '--enable-webgl',
        '--ignore-gpu-blocklist',
        '--enable-unsafe-swiftshader',
        // Headless Chrome on Linux uses EGL when a GPU render node is present, and SwiftShader otherwise.
        ...(process.platform !== 'linux'
          ? []
          : !Bun.env.CI && existsSync('/dev/dri/renderD128')
            ? ['--use-gl=angle', '--use-angle=gl-egl']
            : [
                '--use-gl=angle',
                '--use-angle=swiftshader',
                '--disable-dev-shm-usage',
                ...(Bun.env.CI ? ['--no-sandbox'] : []),
              ]),
      ],
    });
    return { browser, workbenchUrl, close };
  } catch (error) {
    await close();
    throw error;
  }
}

type Workbench = Awaited<ReturnType<typeof launchWorkbench>>;

async function openPage({ browser, workbenchUrl }: Workbench, { station, gloveGrip }: PageOptions) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 960 }, locale: 'en-US' });
  try {
    const page = await context.newPage();
    const url = new URL(workbenchUrl);
    if (!url.searchParams.has('renderer')) url.searchParams.set('renderer', 'webgl');
    if (station) url.searchParams.set('station', station);
    // Without a grip the page chooses its own, the high preset. `off` opens it on the package's friction.
    if (gloveGrip) url.searchParams.set('gloveGrip', gloveGrip === 'off' ? 'off' : gloveGrip.friction.join());
    const failed = new Promise<never>((_, reject) => {
      page.on('pageerror', (error) => reject(new Error(`The workbench page failed: ${error.message}`)));
    });
    failed.catch(() => {});
    await page.goto(url.href);
    await Promise.race([
      failed,
      page.waitForFunction(
        () => Boolean(window.ymir) || document.getElementById('message')?.hidden === false,
        undefined,
        { timeout: 60000 }
      ),
    ]);
    if (!(await page.evaluate(() => !!window.ymir)))
      throw new Error(await page.locator('#message').innerText());
    return page;
  } catch (error) {
    await context.close();
    throw error;
  }
}

export async function openWorkbenchSession(options: SessionOptions = {}): Promise<WorkbenchSession> {
  const workbench = await launchWorkbench(options);
  return {
    async inPage(run, options = {}) {
      const page = await openPage(workbench, options);
      try {
        return await run(page);
      } finally {
        await page.context().close();
      }
    },
    close: workbench.close,
    [Symbol.asyncDispose]: workbench.close,
  };
}

export async function openHeadlessWorkbench(
  workbenchUrl?: string,
  station?: string,
  gloveGrip?: GloveGrip | 'off',
  vlm?: ServerVlmConfig,
): Promise<HeadlessWorkbench> {
  const workbench = await launchWorkbench({ workbenchUrl, vlm });
  try {
    return { page: await openPage(workbench, { station, gloveGrip }), close: workbench.close };
  } catch (error) {
    await workbench.close();
    throw error;
  }
}

export async function inWorkbench<T>(
  run: (page: Page) => Promise<T>,
  workbenchUrl?: string,
  station?: string,
  gloveGrip?: GloveGrip | 'off',
  vlm?: ServerVlmConfig,
) {
  await using session = await openWorkbenchSession({ workbenchUrl, vlm });
  return await session.inPage(run, { station, gloveGrip });
}
