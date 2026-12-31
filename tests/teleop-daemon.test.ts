import { afterAll, beforeAll, describe, expect, test } from 'bun:test';
import { join } from 'node:path';
import type { Physics } from '../src/physics/mujoco';
import { localManifest, localPhysics, root } from '../src/host/local';
import { serveTeleopDaemon, TeleopSession } from '../src/host/teleop-daemon';
import {
  annotateHeadPng,
  decodePng,
  encodePng,
  projectWorldToPixel,
  raycastHeadPixel,
  type HeadCameraPose,
} from '../src/host/teleop-hud';
import type { Workcell } from '../src/sim/contract';
import { resolveTask, seedsOf } from '../src/task/task';

let spec: Workcell;
let world: Physics;

beforeAll(async () => {
  spec = await localManifest();
  world = await localPhysics(spec);
});

afterAll(() => {
  world?.close();
});

describe('Teleop HUD & calibrated raycast', () => {
  test('projects 3D tabletop points to 0..1000 pixels and raycasts back accurately', () => {
    const c = spec.camera;
    const fy = (0.5 * c.height) / Math.tan((c.verticalFovDeg * Math.PI) / 360);
    const r = c.cameraAxesWorld;
    const cam: HeadCameraPose = {
      position: [...c.positionM] as [number, number, number],
      rotation: [r[0][0], r[0][1], r[0][2], r[1][0], r[1][1], r[1][2], r[2][0], r[2][1], r[2][2]],
      intrinsics: { width: c.width, height: c.height, fx: fy, fy, cx: c.width * 0.5, cy: c.height * 0.5 },
    };
    const pt: [number, number, number] = [0.54, 0.12, 0.58];
    const px = projectWorldToPixel(pt, cam, 1000, 1000);
    expect(px).toBeDefined();
    const hit = raycastHeadPixel(px![0], px![1], pt[2], cam);
    expect(hit).toBeDefined();
    expect(Math.hypot(hit![0] - pt[0], hit![1] - pt[1], hit![2] - pt[2])).toBeLessThan(0.0005);
  });

  test('annotates and crops PNG buffers cleanly without external native image deps', () => {
    const w = 160,
      h = 90;
    const data = new Uint8Array(w * h * 4);
    for (let i = 0; i < data.length; i += 4) {
      data[i] = 40;
      data[i + 1] = 80;
      data[i + 2] = 120;
      data[i + 3] = 255;
    }
    const raw = encodePng({ width: w, height: h, data });
    const annotated = annotateHeadPng(raw, {
      grid: true,
      caption: 'T=1.2S NOW',
      crop: [250, 250, 750, 750],
    });
    const decoded = decodePng(annotated);
    expect(decoded.width).toBe(160); // 80px crop upscaled 2x
    expect(decoded.height).toBe(92); // ceil(67.5) - floor(22.5) = 46px upscaled 2x
  });
});

describe('Independent real-time Teleop Daemon & Strategy A/B drift policies', () => {
  test('separates caller wait time from admission, interruption and the exact simulation deadline', async () => {
    const task = resolveTask(await Bun.file(join(root, 'examples/push.json')).json(), spec);
    const session = new TeleopSession(world, {
      task, taskName: 'push', seed: seedsOf(task)[0], realtime: false, render: false,
    });
    try {
      await expect(session.observe({ frames: 9 })).rejects.toThrow();
      const move = { tool: 'move', side: 'left', center: [0.5, 0.16, 0.68] } satisfies Parameters<typeof session.executeAction>[0];
      await expect(session.executeAction({ ...move, frames: 0 })).rejects.toThrow();
      const pending = await session.executeAction({ ...move, wait: 0 });
      expect(pending.operation?.phase).toBe('pending');
      session.stepPeriods(2);
      const busy = await session.executeAction({ tool: 'grasp', side: 'left', closure: 1 });
      expect(busy.executed).toBe(false);
      expect(busy.operation?.reason).toBe('busy');
      const denied = await session.executeAction({
        tool: 'nudge', side: 'left', replace: true, deltaM: [0, 0, 0.01], support: { of: ['ring'], min: 1 },
      });
      expect(denied.operation?.reason).toBe('support_missing');
      expect(denied.left.operation?.id).toBe(pending.operation?.id);
      const timed = await session.executeAction({ ...move, replace: true, timeoutS: 0.105 });
      expect(timed.operation?.reason).toBe('timeout');
      expect(timed.operation!.endTick! - timed.operation!.startTick!).toBe(Math.ceil(0.105 * spec.physicsHz));
      await session.executeAction({ ...move, wait: 0.1 });
      const stopped = await session.executeAction({ tool: 'stop_or_home', action: 'stop', side: 'both', profile: 'slow' });
      expect(stopped.operation?.reason).toBe('stopped');
      expect(stopped.left.moving).toBeFalse();
      expect(stopped.right.moving).toBeFalse();
    } finally {
      await session.close();
    }
  });

  test('advances physics continuously while agent thinks and samples agent-chosen keyframe counts', async () => {
    const task = resolveTask(await Bun.file(join(root, 'examples/push.json')).json(), spec);
    const session = new TeleopSession(world, {
      task,
      taskName: 'push',
      seed: seedsOf(task)[0],
      driftPolicy: 'continue',
      timeScale: 1.0,
      realtime: true,
      render: false,
    });
    try {
      const obs0 = await session.observe({ frames: 1 });
      const t0 = obs0.simTimeS;

      // Simulate agent thinking for ~260 ms while simulation runs independently in the background.
      await Bun.sleep(260);

      const obs1 = await session.observe({ frames: 4 });
      expect(obs1.simTimeS).toBeGreaterThan(t0 + 0.14);
      expect(obs1.thinkElapsedS).toBeGreaterThan(0.14);
      expect(obs1.frames.length).toBe(4);
      // Verify frames are strictly chronological and end at now.
      for (let i = 1; i < obs1.frames.length; i++) {
        expect(obs1.frames[i].tick).toBeGreaterThan(obs1.frames[i - 1].tick);
      }
      expect(obs1.frames[obs1.frames.length - 1].relS).toBe(0);
    } finally {
      await session.close();
    }
  });

  test('distinguishes Strategy A (continue) vs Strategy B (abort) when critical drift happens during think-time', async () => {
    const task = resolveTask(await Bun.file(join(root, 'examples/stack.json')).json(), spec);

    // Strategy A: continue executes even after think-time collision and highlights eventsWhileThinking.
    const sessA = new TeleopSession(world, {
      task,
      taskName: 'stack',
      seed: seedsOf(task)[0],
      driftPolicy: 'continue',
      realtime: false,
      render: false,
    });
    try {
      await sessA.observe({ frames: 1 });
      // Fire-and-forget move straight into chest (wait: 0), then advance physics while agent is "thinking".
      await sessA.executeAction({
        tool: 'move',
        side: 'left',
        center: [0.12, 0.04, 0.72],
        approach: 'side',
        motion: 'direct',
        profile: 'fast',
        wait: 0,
        frames: 1,
      });
      sessA.stepPeriods(80); // ~1.33s while agent thinks -> hits torso collision!
      const resA = await sessA.executeAction({
        tool: 'nudge',
        side: 'left',
        deltaM: [0.05, 0, 0],
        wait: 'done',
        frames: 3,
      });
      expect(resA.executed).toBe(true);
      expect(resA.abortedByDrift).toBe(false);
      expect(resA.eventsWhileThinking.some((e) => e.type === 'collision')).toBe(true);
      expect(resA.frames.length).toBe(3);
    } finally {
      await sessA.close();
    }

    // Strategy B: abort refuses stale action when critical event occurred during think-time, returning fresh frames.
    const sessB = new TeleopSession(world, {
      task,
      taskName: 'stack',
      seed: seedsOf(task)[0],
      driftPolicy: 'abort',
      realtime: false,
      render: false,
    });
    try {
      await sessB.observe({ frames: 1 });
      await sessB.executeAction({
        tool: 'move',
        side: 'left',
        center: [0.12, 0.04, 0.72],
        approach: 'side',
        motion: 'direct',
        profile: 'fast',
        wait: 0,
        frames: 1,
      });
      sessB.stepPeriods(80);
      const resB = await sessB.executeAction({
        tool: 'nudge',
        side: 'left',
        deltaM: [0.05, 0, 0],
        wait: 'done',
        frames: 3,
      });
      expect(resB.executed).toBe(false);
      expect(resB.abortedByDrift).toBe(true);
      expect(resB.eventsWhileThinking.some((e) => e.type === 'collision')).toBe(true);
      expect(resB.frames.length).toBe(3);
      expect(sessB.metrics().driftAborts).toBe(1);
    } finally {
      await sessB.close();
    }
  });

  test('serves unified Workbench UI, System-0 HTTP API (/schema, /compile, /exec, /control), and Three.js PNG frames', async () => {
    const task = resolveTask(await Bun.file(join(root, 'examples/push.json')).json(), spec);
    const session = new TeleopSession(world, {
      task,
      taskName: 'push',
      seed: seedsOf(task)[0],
      driftPolicy: 'continue',
      realtime: true,
      render: true,
    });
    const server = serveTeleopDaemon(session, 0);
    try {
      const html = await (await fetch(`${server.url}/`)).text();
      expect(html).toContain('<title>Ymir</title>');
      expect(html).toContain('id="teleop-panel"');

      const schema = (await (await fetch(`${server.url}/schema`)).json()) as { properties?: Record<string, unknown> };
      expect(schema.properties?.format).toBeDefined();

      const status = (await (await fetch(`${server.url}/status`)).json()) as { metrics: { taskName: string } };
      expect(status.metrics.taskName).toBe('push');

      const obsRes = await fetch(`${server.url}/observe`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ frames: 2, waitS: 0.2, grid: true, wrist: 'left' }),
      });
      const obs = (await obsRes.json()) as { frames: { base64: string; camera?: string }[] };
      expect(obs.frames.length).toBe(3);
      const img = decodePng(Buffer.from(obs.frames[1].base64, 'base64'));
      expect(img.width).toBe(672);
      expect(img.height).toBe(384);
      expect(obs.frames[2].camera).toBe('left_wrist');
      const wristImg = decodePng(Buffer.from(obs.frames[2].base64, 'base64'));
      expect(wristImg.width).toBe(448);
      expect(wristImg.height).toBe(336);

      const ir = {
        format: 'ymir-ir@1',
        name: 'http_pixel_hover',
        entry: 'hover',
        modes: {
          hover: {
            arms: [
              {
                side: 'left',
                anchor: 'grasp',
                move: { pixel: [450, 580], heightAboveTableM: 0.08, path: 'arc' },
                profile: 'fast',
              },
            ],
            on: [{ when: { kind: 'reached' }, to: { done: true } }],
          },
        },
      };

      const compileRes = await fetch(`${server.url}/compile`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ program: ir }),
      });
      const compiled = (await compileRes.json()) as { ok: boolean; resolvedCenters: Record<string, [number, number, number]> };
      expect(compiled.ok).toBe(true);
      expect(compiled.resolvedCenters['hover:left']).toBeDefined();

      const execRes = await fetch(`${server.url}/exec`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ program: ir, wait: 'done', frames: 2 }),
      });
      const executed = (await execRes.json()) as {
        executed: boolean;
        execution?: { status: string };
        resolvedCenter?: [number, number, number];
        frames: unknown[];
      };
      expect(executed.executed).toBe(true);
      expect(executed.execution?.status).toBe('done');
      expect(executed.resolvedCenter).toBeDefined();
      expect(executed.frames.length).toBe(2);

      const stopRes = await fetch(`${server.url}/control`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'stop', side: 'both', frames: 1 }),
      });
      const stopped = (await stopRes.json()) as { executed: boolean; execution?: { status: string } };
      expect(stopped.executed).toBe(true);
      expect(stopped.execution?.status).toBe('done');

      const livePng = new Uint8Array(await (await fetch(`${server.url}/frame.png`)).arrayBuffer());
      expect(decodePng(livePng).width).toBe(672);
    } finally {
      await server.close();
    }
  }, 120000);
});
