import { expect, test } from 'bun:test';
import { join } from 'node:path';
import { inflateSync } from 'node:zlib';
import { localManifest, localPhysics, workcellDir } from '../src/host/local';
import { headMatrix, jpegOf } from '../src/host/remote-policy';
import { poses } from '../src/web/geometry';
import { base64, bytes64, checkCommands, stationPolicy } from '../src/sim/contract';
import { openEpisode, replayEpisode } from '../src/task/open';
import { instantiate, resolveTask } from '../src/task/task';
import { compareRecording, readRecording, traceOf } from '../src/sim/recording';
import {
  admit,
  blockState,
  bootstrap,
  entryPeriods,
  entryRows,
  history,
  jointRows,
  pchipBlock,
  publicationTicks,
  reconstruct,
  replyTicks,
  settleConfirmTicks,
  trainingGeometry,
} from '../src/policy/remote-policy/profile';
import { readTrace } from '../src/policy/remote-policy/recording';
import { RemotePolicyFailure, RemotePolicyRun, type EpisodeHost, type ExposeOptions } from '../src/policy/remote-policy/run';
import type { Exchange } from '../src/policy/remote-policy/transport';
import {
  actionBytes,
  checkJpeg,
  floats,
  floatRows,
  metadata,
  pack,
  serviceMetadata,
  sessionId,
  unpack,
} from '../src/policy/remote-policy/wire';
import drop from '../examples/drop.json';
import taskFile from '../examples/remote-policy-push.json';
import fixture from './fixtures/remote-policy-joint.json';

const spec = await localManifest();
const geometry = await trainingGeometry(await Bun.file(join(workcellDir, 'training-geometry.json')).bytes());
const jpeg = base64(await Bun.file(join(import.meta.dir, 'fixtures/head-black.jpg')).bytes());
const id = 0xfedcba9876543210n;
const meta = {
  type: 'metadata',
  protocol: 10,
  first_block_anchor: 'initial_state',
  frame_width: 448,
  frame_height: 256,
  frame_encoding: 'jpeg',
  views: 1,
  frames_per_chunk: 4,
  action_shape: [8, 81],
};
const prediction = (step: number) => ({
  __ndarray__: true,
  shape: [8, 81],
  dtype: '<f4',
  data: bytes64(fixture.blocks[step].action),
});
const doubles = (data: string) => {
  const view = new DataView(bytes64(data).buffer);
  return Array.from({ length: view.byteLength / 8 }, (_, i) => view.getFloat64(i * 8, true));
};
function maxError(a: number[], b: number[]) {
  expect(a.length).toBe(b.length);
  return a.reduce((diff, value, i) => Math.max(diff, Math.abs(value - b[i])), 0);
}
const outside = (row: number[]) => row.some((v, j) => v < spec.joints[j].lower || v > spec.joints[j].upper);
// The fixture timeline with a still robot: reply wait, planning period, move, minimal settle wait.
const dense0 = reconstruct(floatRows(bytes64(fixture.blocks[0].action), 8, 81), undefined);
const moving = replyTicks + publicationTicks;
const settled = moving + fixture.entry.periods * publicationTicks + settleConfirmTicks;
const end0 = settled + 480,
  start1 = end0 + replyTicks;

test('frozen training layout, PCHIP intent, unclamped history and Home entry timing', () => {
  const { measured, held, camera } = fixture;
  for (const anchor of ['initial_state', 'initial_command'] as const) {
    const expected = anchor === 'initial_state' ? fixture.state : fixture.command;
    expect(
      maxError(bootstrap(geometry, anchor, measured, held, camera), floatRows(bytes64(expected), 1, 81)[0])
    ).toBeLessThan(1e-7);
  }
  let previous: number[] | undefined;
  for (const block of fixture.blocks) {
    const dense = reconstruct(floatRows(bytes64(block.action), 8, 81), previous);
    expect(maxError(dense.flat(), doubles(block.dispatched))).toBeLessThan(1e-12);
    // Two joints are driven past their travel; the model history keeps that intent.
    expect(
      dense
        .slice(-24)
        .filter((_, i) => i % 3 === 0)
        .some(outside)
    ).toBe(true);
    expect(
      maxError(history(geometry, dense).flat(), floatRows(bytes64(block.history), 8, 81).flat())
    ).toBeLessThan(1e-7);
    previous = dense.at(-1);
  }
  expect(maxError(admit(spec, dense0[0]), fixture.entry.target)).toBe(0);
  for (const { start, target, periods, rows } of [fixture.entry, fixture.reach]) {
    expect(entryPeriods(geometry, start, target)).toBe(periods);
    expect(maxError(entryRows(start, target, periods).flat(), doubles(rows))).toBeLessThan(1e-12);
  }
  expect(fixture.reach.periods).toBeGreaterThan(
    entryPeriods(undefined, fixture.reach.start, fixture.reach.target)
  );
});
function session(
  respond: (msg: Record<string, unknown>) => Record<string, unknown> | Promise<Record<string, unknown>>,
  horizon = 1600,
  measure: (tick: number) => number[] = () => fixture.measured,
  station = spec,
  stopTick = Infinity
) {
  let tick = 0;
  const frames: number[] = [],
    blocks: number[] = [],
    counts: number[] = [],
    sent: Record<string, unknown>[] = [];
  const host: EpisodeHost = {
    async advance(n) {
      tick = Math.min(tick + n, stopTick);
      return { tick, joints: measure(tick), done: tick === stopTick };
    },
    async expose() {
      frames.push(tick);
      return { tick, jpeg, camera: fixture.camera };
    },
    async append(commands, until) {
      if (commands.length) expect(commands[0].tick).toBeGreaterThanOrEqual(tick);
      checkCommands(commands, until, station);
      blocks.push(until);
      counts.push(commands.length);
    },
  };
  const exchange: Exchange = {
    greeting: Promise.resolve(meta),
    async ask(msg, onRoundTrip) {
      sent.push(msg);
      const reply = await respond(msg);
      onRoundTrip?.(12 + Number(msg.step_id ?? 0));
      return reply;
    },
    close() {},
  };
  const task = instantiate(resolveTask({ ...taskFile, horizonTicks: horizon }, station), 42);
  const run = new RemotePolicyRun(
    task,
    42,
    'fixture',
    station,
    geometry,
    { tick: 0, targets: fixture.held, joints: fixture.measured, objectPoses: [] },
    host,
    async () => exchange
  );
  return { run, task, frames, blocks, counts, sent };
}
const response = (msg: Record<string, unknown>) =>
  msg.type === 'end_session'
    ? { type: 'session_ended', session_id: id }
    : { type: 'action', session_id: id, step_id: msg.step_id, action: prediction(Number(msg.step_id)) };

const settling = Array.from(
  { length: 8 },
  (_, k) => moving + (fixture.entry.periods + 2 + k) * publicationTicks
);
const schedule = [replyTicks, moving, settled - 8 * publicationTicks, ...settling, end0, start1, 1600];
test('entry move, settle wait and reply holds follow the real timeline across step and resume', async () => {
  const { run, frames, blocks, counts, sent } = session(response);
  for (const count of [1, 128, 1, 19, 1, 640, 1, 479, 129, 1, 200]) await run.advance(count);
  expect(run.tick).toBe(1600);
  expect(run.trace!.blocks.map((block) => block.requestMs)).toEqual([12, 13]);
  expect(blocks).toEqual(schedule);
  expect(counts).toEqual([0, 0, fixture.entry.periods + 1, ...settling.map(() => 1), 24, 0, 11]);
  expect(frames).toEqual([0, ...[120, 240, 360, 480].map((offset) => settled + offset)]);
  const trace = run.trace!;
  expect(trace.entry!.submitted.length).toBe(fixture.entry.periods + 1 + 8);
  expect(trace.blocks.map((b) => [b.startTick, b.endTick])).toEqual([
    [settled, end0],
    [start1, 1600],
  ]);
  // History carries the dispatched intent; only the commands are admitted into the joint travel.
  expect(sent[1].history_action).toEqual(floats(history(geometry, dense0).flat(), [8, 81]));
  expect(trace.blocks[1].submitted).toEqual(
    reconstruct(floatRows(bytes64(fixture.blocks[1].action), 8, 81), dense0.at(-1))
      .slice(0, 11)
      .map((row) => admit(spec, row))
  );
  expect(sent[1].session_id).toBe(id);
  expect(sent[2].type).toBe('end_session');
  expect(run.cleanup).toBe('session_ended');
  expect(sessionId(unpack(pack({ id })).id)).toBe(id);
  expect(() => sessionId(Number(id))).toThrow();
  await run.cancel();
  expect(sent.length).toBe(3);
});
test('early stops during reply waits, entry, execution and coast keep only executed rows', async () => {
  for (const stop of [1, replyTicks, moving, moving + 1, settled - 1, settled, settled + 20, end0, end0 + 1, start1, start1 + 21]) {
    const { run, task, sent } = session(response, 1600, undefined, spec, stop);
    await run.advance(1600);
    expect(run.tick).toBe(stop);
    expect(run.cleanup).toBe('session_ended');
    expect(sent.at(-1)?.type).toBe('end_session');
    const trace = readTrace(JSON.parse(JSON.stringify(run.trace)), { ...task, horizonTicks: stop }, spec);
    expect(trace.blocks.length).toBe(stop <= settled ? 0 : stop <= start1 ? 1 : 2);
    if (stop > replyTicks && stop <= settled)
      expect(trace.entry!.submitted.length).toBe(Math.max(0, Math.ceil((stop - moving) / publicationTicks)));
    if (stop > settled && stop <= start1) expect(trace.blocks[0].endTick).toBe(Math.min(stop, end0));
    if (stop === moving + 1) {
      trace.entry!.submitted.pop();
      expect(() => readTrace(trace, { ...task, horizonTicks: stop }, spec)).toThrow('/entry');
    }
  }
});

test('the entry waits for measured feedback to settle and fails after 5 s without it', async () => {
  // Disturb the left shoulder by 0.1 rad on odd 30 Hz samples after the endpoint.
  const endpoint = settled - settleConfirmTicks;
  const jitter = (last: number) => (tick: number) => {
    const k = (tick - endpoint) / publicationTicks;
    return k >= 1 && k <= last && k % 2
      ? fixture.measured.map((q, j) => (j ? q : q + 0.1))
      : fixture.measured;
  };
  // The first three samples delay settling until the 200 ms window has cleared them.
  const late = session(response, 1600, jitter(3));
  await late.run.advance(1600);
  expect(late.run.trace!.blocks[0].startTick).toBe(settled + 3 * publicationTicks);
  const restless = session(response, 4000, jitter(Infinity));
  const error = await restless.run.advance(4000).catch((e) => e);
  expect(error).toBeInstanceOf(RemotePolicyFailure);
  expect(error.tick).toBe(replyTicks + 3000);
  expect(error.message).toContain('5 s');
  expect(error.cleanup).toBe('session_ended');
});
test('the trace reader validates the new timeline and refuses profile @1 traces', async () => {
  const { run, task } = session(response);
  await run.advance(1600);
  const trace = JSON.parse(JSON.stringify(run.trace));
  expect(readTrace(trace, task, spec).entry!.durationTicks).toBe(fixture.entry.periods * publicationTicks);
  const variants = [
    (t: typeof trace) => delete t.entry,
    (t: typeof trace) => (t.blocks[1].startTick = t.blocks[0].endTick),
    (t: typeof trace) => t.entry.submitted.pop(),
    (t: typeof trace) =>
      (t.blocks[1].historyAction = base64(
        floats(
          history(
            geometry,
            dense0.map((row) => admit(spec, row))
          ).flat(),
          [8, 81]
        ).data
      )),
  ];
  for (const change of variants) {
    const copy = JSON.parse(JSON.stringify(trace));
    change(copy);
    expect(() => readTrace(copy, task, spec)).toThrow('/natura-1');
  }
});
test('duplicate steps, foreign sessions, disconnects and lost cleanup acknowledgements freeze the clock', async () => {
  for (const failure of ['step', 'foreign', 'disconnect', 'end']) {
    const { run, blocks } = session((msg) => {
      if (msg.type === 'end_session') {
        if (failure === 'disconnect') throw new Error('Disconnected');
        if (failure === 'end') return { type: 'session_ended', session_id: id + 1n };
      } else if (msg.step_id === 1) {
        if (failure === 'disconnect') throw new Error('Disconnected');
        if (failure === 'step') return { ...response(msg), step_id: 0 };
        if (failure === 'foreign') return { ...response(msg), session_id: id + 1n };
      }
      return response(msg);
    });
    const error = await run.advance(1600).catch((e) => e);
    expect(error).toBeInstanceOf(RemotePolicyFailure);
    expect(run.trace!.blocks.map((block) => block.requestMs)).toEqual(failure === 'end' ? [12, 13] : [12]);
    expect(error.tick).toBe(failure === 'end' ? 1600 : end0);
    expect(blocks).toEqual(failure === 'end' ? schedule : schedule.slice(0, -2));
    expect(error.cleanup).toBe(['end', 'disconnect'].includes(failure) ? 'unconfirmed' : 'session_ended');
  }
});
test('pause during inference leaves physics frozen and resumes the accepted block once', async () => {
  let paused = false;
  const { run, sent } = session((msg) => {
    paused = true;
    return response(msg);
  });
  await run.advance(20, () => paused);
  expect(run.tick).toBe(0);
  paused = false;
  await run.advance(1, () => paused);
  expect(run.tick).toBe(1);
  expect(sent.length).toBe(1);
  await run.cancel();
  expect(run.cleanup).toBe('session_ended');
});
test('cancel during bootstrap waits for the issued session ID and releases it without advancing', async () => {
  let received!: () => void, release!: () => void;
  const requested = new Promise<void>((resolve) => {
    received = resolve;
  });
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  const { run, blocks, sent } = session(async (msg) => {
    if (msg.type !== 'end_session') {
      received();
      await gate;
    }
    return response(msg);
  });
  const running = run.advance(1600);
  await requested;
  const cancelled = run.cancel();
  release();
  await Promise.all([running, cancelled]);
  expect(run.tick).toBe(0);
  expect(blocks).toEqual([]);
  expect(sent.map((msg) => msg.type ?? 'bootstrap')).toEqual(['bootstrap', 'end_session']);
  expect(run.cleanup).toBe('session_ended');
});
test('wire boundary rejects incompatible metadata, malformed arrays and JPEGs', () => {
  for (const fields of [
    { protocol: 9 },
    { views: 2 },
    { capabilities: ['open_loop_self_history_v1'] },
    { required_capabilities: ['state_conditioning_v1'] },
    { frame_width: 256 },
  ])
    expect(() => metadata({ ...meta, ...fields })).toThrow();
  expect(() => actionBytes({ ...prediction(0), shape: [81, 8] })).toThrow();
  expect(() => floatRows(floats([NaN], [1]).data, 1, 1)).toThrow();
  expect(() => checkJpeg(bytes64(jpeg).subarray(0, 250))).toThrow();
});

// The RGBA rows of an 8-bit RGBA PNG, with its row filters undone.
function rgba(png: Uint8Array) {
  const view = new DataView(png.buffer, png.byteOffset);
  const width = view.getUint32(16),
    height = view.getUint32(20),
    data: Uint8Array[] = [];
  expect([png[24], png[25]]).toEqual([8, 6]);
  for (let at = 8; at < png.length; at += 12 + view.getUint32(at))
    if (String.fromCharCode(...png.subarray(at + 4, at + 8)) === 'IDAT')
      data.push(png.subarray(at + 8, at + 8 + view.getUint32(at)));
  const rows = inflateSync(Buffer.concat(data)),
    stride = width * 4,
    out = new Uint8Array(stride * height);
  for (let y = 0; y < height; y++) {
    const filter = rows[y * (stride + 1)];
    for (let i = 0; i < stride; i++) {
      const left = i < 4 ? 0 : out[y * stride + i - 4],
        up = y ? out[(y - 1) * stride + i] : 0,
        corner = y && i >= 4 ? out[(y - 1) * stride + i - 4] : 0,
        p = left + up - corner,
        paeth =
          Math.abs(p - left) <= Math.abs(p - up) && Math.abs(p - left) <= Math.abs(p - corner)
            ? left
            : Math.abs(p - up) <= Math.abs(p - corner)
              ? up
              : corner;
      out[y * stride + i] =
        rows[y * (stride + 1) + 1 + i] + [0, left, up, (left + up) >> 1, paeth][filter];
    }
  }
  return out;
}
test('the host exposes the camera the renderer draws from, as a JPEG of its rows', async () => {
  const world = await localPhysics(spec);
  try {
    const task = resolveTask(taskFile, spec);
    openEpisode(world, task, 42, { policy: stationPolicy(spec) });
    const drawn = poses(world, []).head;
    // The anchor's camera is the one the image is drawn from: it looks ahead and down, with the robot's right on its
    // right.
    const matrix = headMatrix(world);
    expect(matrix.slice(12)).toEqual([...drawn.slice(0, 3), 1]);
    expect([0, 1, 2].flatMap((row) => [0, 4, 8].map((column) => matrix[column + row]))).toEqual([...drawn.slice(3)]);
    expect(maxError(matrix.slice(0, 4), [0, -1, 0, 0])).toBeLessThan(1e-9);
    expect(matrix[8]).toBeLessThan(-0.5);
    expect(matrix[10]).toBeGreaterThan(0.5);
  } finally {
    world.close();
  }
  // Red, green, blue and white quarters, in reading order, keep their places and colours.
  const width = 448,
    height = 256,
    quarters = [
      [255, 0, 0],
      [0, 255, 0],
      [0, 0, 255],
      [255, 255, 255],
    ];
  const pixels = new Uint8Array(width * height * 3);
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++)
      pixels.set(quarters[(y < height / 2 ? 0 : 2) + (x < width / 2 ? 0 : 1)], (y * width + x) * 3);
  const encoded = bytes64(await jpegOf({ camera: 'head_rgb', width, height, pixels }));
  checkJpeg(encoded);
  expect(await new Bun.Image(encoded).metadata()).toEqual({ width, height, format: 'jpeg' });
  const small = rgba(await new Bun.Image(encoded).resize(2, 2, { filter: 'box' }).png().bytes());
  expect(maxError([...small], quarters.flatMap((quarter) => [...quarter, 255]))).toBeLessThan(4);
});

test('T-Canvas 448×384 metadata parsing, Sync block_state rollout, and recording replay', async () => {
  expect(serviceMetadata(meta)).toEqual({
    anchor: 'initial_state',
    views: 1,
    frameWidth: 448,
    frameHeight: 256,
    blockState: false,
  });
  const liveTcanvasMeta = {
    ...meta,
    frame_width: 448,
    frame_height: 384,
    classifier_free_guidance: false,
    block_state: true,
  };
  expect(serviceMetadata(liveTcanvasMeta)).toEqual({
    anchor: 'initial_state',
    views: 1,
    frameWidth: 448,
    frameHeight: 384,
    blockState: true,
  });
  expect(serviceMetadata({ ...meta, frame_height: 384, action_state_mode: 'block_state' }).blockState).toBe(true);
  expect(serviceMetadata({ ...meta, frame_height: 384 }).blockState).toBe(true);
  expect(serviceMetadata({ ...meta, frame_height: 384, block_state: false }).blockState).toBe(false);
  expect(serviceMetadata({ ...meta, frame_height: 384, action_state_mode: 'global_state' }).blockState).toBe(false);
  expect(() => serviceMetadata({ ...meta, frame_height: 384, block_state: true, action_state_mode: 'no_state' })).toThrow();
  expect(() => serviceMetadata({ ...meta, block_state: true })).toThrow();
  expect(() => serviceMetadata({ ...meta, views: 3, still_views: 2 })).toThrow();
  expect(() => metadata(liveTcanvasMeta)).toThrow();

  const tcanvasJpeg = await jpegOf({
    camera: 'head_rgb',
    width: 448,
    height: 384,
    pixels: new Uint8Array(448 * 384 * 3).fill(180),
  });
  checkJpeg(bytes64(tcanvasJpeg), 384);
  expect(() => checkJpeg(bytes64(tcanvasJpeg), 256)).toThrow();

  const world = await localPhysics(spec);
  try {
    const resolved = resolveTask({ ...taskFile, horizonTicks: 1200 }, spec);
    const task = instantiate(resolved, 42);
    const episode = openEpisode(world, resolved, 42, { policy: stationPolicy(spec), horizonTicks: 1200, capture: true });
    const initial = episode.sample();
    const exposeCalls: (ExposeOptions | undefined)[] = [];
    const sent: Record<string, unknown>[] = [];
    const host: EpisodeHost = {
      async advance(n) {
        episode.advance(n);
        return episode.sample();
      },
      async append(commands, until) {
        episode.append(commands, until);
      },
      async expose(options) {
        exposeCalls.push(options);
        return { tick: episode.tick, jpeg: tcanvasJpeg, camera: fixture.camera };
      },
    };
    const exchange: Exchange = {
      greeting: Promise.resolve(liveTcanvasMeta),
      async ask(msg, onRoundTrip) {
        sent.push(msg);
        onRoundTrip?.(15);
        if (msg.type === 'end_session') return response(msg);
        const step = Number(msg.step_id);
        return { ...response({ ...msg, step_id: step % 2 }), step_id: step };
      },
      close() {},
    };
    const run = new RemotePolicyRun(
      task,
      42,
      'natura-1-tcanvas',
      spec,
      geometry,
      initial,
      host,
      async () => exchange
    );
    await run.advance(1200);
    await run.cancel();

    const trace = run.trace!;
    expect(trace.sensor).toBe('tcanvas_rgb');
    expect(trace.blockState).toBe(true);
    expect(trace.entry).toBeUndefined();
    expect(trace.heldCommand).toEqual(initial.joints);
    expect(trace.blocks.map((b) => [b.startTick, b.endTick])).toEqual([
      [0, 480],
      [480, 960],
      [960, 1200],
    ]);
    expect(trace.blocks.map((b) => b.frames.map((f) => f.tick))).toEqual([
      [0],
      [120, 240, 360, 480],
      [600, 720, 840, 960],
    ]);
    expect(exposeCalls.every((o) => o?.tcanvas === true)).toBe(true);

    const obs = sent.filter((m) => m.type !== 'end_session');
    expect(obs.length).toBe(3);
    expect(obs[0].prefix_action).toBeUndefined();
    const initArr = floatRows(bytes64(trace.initialState), 1, 81)[0];
    expect(initArr).toEqual(blockState(geometry, initial.joints));

    const knots0 = jointRows(floatRows(bytes64(fixture.blocks[0].action), 8, 81)).map((row) => admit(spec, row));
    const dense0 = pchipBlock(knots0, initial.joints).map((row) => admit(spec, row));
    expect(trace.blocks[0].submitted).toEqual(dense0);
    const hist1 = floatRows(bytes64(trace.blocks[1].historyAction!), 8, 81);
    for (let i = 0; i < 8; i++) {
      const knot = dense0[3 * i + 2];
      expect(hist1[i].slice(18, 25)).toEqual(knot.slice(0, 7).map(Math.fround));
      expect(hist1[i].slice(25, 32)).toEqual(knot.slice(27, 34).map(Math.fround));
      expect(hist1[i].slice(72, 81)).toEqual([0, 0, 0, 1, 0, 0, 0, 1, 0]);
    }
    const prefix1 = obs[1].prefix_action as { shape: number[]; data: Uint8Array };
    expect(prefix1.shape).toEqual([1, 81]);
    expect(trace.blocks[1].prefixAction).toBe(base64(prefix1.data));

    const recording = JSON.parse(JSON.stringify(episode.recording(trace)));
    const parsed = readRecording(recording, spec, readTrace);
    const replay = replayEpisode(world, parsed);
    replay.advance(1200);
    expect(compareRecording(parsed, replay.recording()).matches).toBe(true);

    const missingPrefix = structuredClone(recording);
    delete missingPrefix.natura1.blocks[1].prefixAction;
    expect(() => readRecording(missingPrefix, spec, readTrace)).toThrow('/natura-1/prefixAction');

    const badHeld = structuredClone(recording);
    badHeld.natura1.heldCommand[0] += 0.01;
    expect(() => readRecording(badHeld, spec, readTrace)).toThrow('/natura-1/profile');
  } finally {
    world.close();
  }
});

test('Dual-Phase Async (2.5Hz, P=2) schedules two sockets, replays recordings, and falls back to Sync on 448×256', async () => {
  const tcanvasJpeg = await jpegOf({
    camera: 'head_rgb',
    width: 448,
    height: 384,
    pixels: new Uint8Array(448 * 384 * 3).fill(180),
  });
  const liveTcanvasMeta = {
    ...meta,
    frame_width: 448,
    frame_height: 384,
    classifier_free_guidance: false,
    block_state: true,
  };
  const world = await localPhysics(spec);
  try {
    const resolved = resolveTask({ ...taskFile, horizonTicks: 1200 }, spec);
    const task = instantiate(resolved, 42);
    const episode = openEpisode(world, resolved, 42, { policy: stationPolicy(spec), horizonTicks: 1200, capture: true });
    const initial = episode.sample();

    const sentBySock: Record<string, unknown>[][] = [];
    const closedSocks: boolean[] = [];
    const exposedTicks: number[] = [];
    const host: EpisodeHost = {
      async advance(n) {
        episode.advance(n);
        return episode.sample();
      },
      async append(commands, until) {
        episode.append(commands, until);
      },
      async expose(options) {
        expect(options).toEqual({ tcanvas: true });
        exposedTicks.push(episode.tick);
        return { tick: episode.tick, jpeg: tcanvasJpeg, camera: fixture.camera };
      },
    };
    const connect = async (): Promise<Exchange> => {
      const idx = sentBySock.length;
      const sid = BigInt(0x1000 + idx);
      const log: Record<string, unknown>[] = [];
      sentBySock.push(log);
      closedSocks.push(false);
      return {
        greeting: Promise.resolve(liveTcanvasMeta),
        async ask(msg, onRoundTrip) {
          log.push({ ...msg, atTick: episode.tick });
          if (msg.type === 'end_session') return { type: 'session_ended', session_id: sid };
          const step = Number(msg.step_id);
          onRoundTrip?.(25);
          return {
            type: 'action',
            session_id: sid,
            step_id: step,
            action: prediction((idx + step) % 2),
          };
        },
        close() {
          closedSocks[idx] = true;
        },
      };
    };

    const run = new RemotePolicyRun(
      task,
      42,
      'natura-1-tcanvas',
      spec,
      geometry,
      initial,
      host,
      connect,
      () => {},
      'ymir-studio@1',
      'async'
    );
    // Step 20 ticks at a time like app.ts does in real-time playback.
    while (episode.tick < 1200) await run.advance(20);
    expect(run.asyncActive).toBe(true);
    expect(run.cleanup).toBe('session_ended');
    expect(sentBySock.length).toBe(2);
    expect(closedSocks).toEqual([true, true]);

    const obsA = sentBySock[0].filter((m) => m.type !== 'end_session');
    const obsB = sentBySock[1].filter((m) => m.type !== 'end_session');
    expect(sentBySock[0].filter((m) => m.type === 'end_session').length).toBe(1);
    expect(sentBySock[1].filter((m) => m.type === 'end_session').length).toBe(1);
    expect(obsA.map((m) => [m.atTick, m.step_id])).toEqual([
      [0, 0],
      [480, 1],
      [960, 2],
    ]);
    expect(obsB.map((m) => [m.atTick, m.step_id])).toEqual([
      [240, 0],
      [720, 1],
    ]);
    expect(obsA[0].prefix_action).toBeUndefined();
    expect((obsB[0].prefix_action as { shape: number[] }).shape).toEqual([2, 81]);
    const a1Prefix = obsA[1].prefix_action as { shape: number[]; data: Uint8Array };
    expect(a1Prefix.shape).toEqual([3, 81]);
    const a1Rows = floatRows(a1Prefix.data, 3, 81);
    expect(a1Rows[0].slice(72, 81)).toEqual(geometry.head_pose9.map(Math.fround));
    expect(a1Rows[1].slice(72, 81)).toEqual([0, 0, 0, 1, 0, 0, 0, 1, 0]);
    expect(a1Rows[2].slice(72, 81)).toEqual([0, 0, 0, 1, 0, 0, 0, 1, 0]);
    expect(exposedTicks).toEqual([0, 120, 240, 360, 480, 600, 720, 840, 960, 1080, 1200]);

    const trace = run.trace!;
    expect(trace.mode).toBe('async');
    expect(trace.sensor).toBe('tcanvas_rgb');
    expect(trace.blockState).toBe(true);
    expect(trace.blocks.map((b) => [b.startTick, b.endTick])).toEqual([
      [0, 360],
      [360, 600],
      [600, 840],
      [840, 1080],
      [1080, 1200],
    ]);
    expect(trace.blocks.map((b) => b.frames.map((f) => f.tick))).toEqual([
      [0],
      [240],
      [120, 240, 360, 480],
      [360, 480, 600, 720],
      [600, 720, 840, 960],
    ]);

    const recording = JSON.parse(JSON.stringify(episode.recording(trace)));
    const parsed = readRecording(recording, spec, readTrace);
    const replay = replayEpisode(world, parsed);
    replay.advance(1200);
    expect(compareRecording(parsed, replay.recording()).matches).toBe(true);

    const badPrefix = structuredClone(recording);
    delete badPrefix.natura1.blocks[1].prefixAction;
    expect(() => readRecording(badPrefix, spec, readTrace)).toThrow('/natura-1/prefixAction');

    // Legacy 448×256 models ignore 'async' and run on a single Sync socket.
    let legacySockets = 0;
    let legacyTick = 0;
    const legacyHost: EpisodeHost = {
      async advance(n) {
        legacyTick += n;
        return { tick: legacyTick, joints: fixture.measured };
      },
      async expose(options) {
        expect(options).toBeUndefined();
        return { tick: legacyTick, jpeg, camera: fixture.camera };
      },
      async append() {},
    };
    const legacyRun = new RemotePolicyRun(
      instantiate(resolveTask({ ...taskFile, horizonTicks: 1600 }, spec), 42),
      42,
      'legacy-256',
      spec,
      geometry,
      { tick: 0, targets: fixture.held, joints: fixture.measured, objectPoses: [] },
      legacyHost,
      async () => {
        legacySockets++;
        return {
          greeting: Promise.resolve(meta),
          async ask(msg) {
            return response(msg);
          },
          close() {},
        };
      },
      () => {},
      'ymir-studio@1',
      'async'
    );
    await legacyRun.advance(1600);
    expect(legacyRun.asyncActive).toBe(false);
    expect(legacySockets).toBe(1);
    expect(legacyRun.trace!.sensor).toBe('head_rgb');
    expect(legacyRun.trace!.mode).toBeUndefined();
  } finally {
    world.close();
  }
});

test('sync and async stop mid-block, close every session and replay exactly through the last measured tick', async () => {
  const world = await localPhysics(spec);
  const image = await jpegOf({ width: 448, height: 384, pixels: new Uint8Array(448 * 384 * 3) });
  const resolved = resolveTask({ ...drop, horizonTicks: 1200, success: { ...drop.success, anytime: true } }, spec);
  try {
    const reference = openEpisode(world, resolved, 42);
    reference.advance(resolved.horizonTicks);
    const first = reference.result().successTick!;
    for (const [mode, stop] of [['sync', 240], ['sync', 521], ['async', 240], ['async', 267], ['async', 521], ['async', 621]] as const) {
      const episode = openEpisode(world, resolved, 42, {
        policy: stationPolicy(spec),
        capture: true,
        // The last admitted segment can cross a replan tick with no further request due.
        horizonTicks: stop === 521 ? 550 : resolved.horizonTicks,
        endAfterSuccess: { settleTicks: stop - first },
      });
      const captures: number[] = [];
      const host: EpisodeHost = {
        async advance(n) {
          expect(n).toBeGreaterThan(0);
          episode.advance(n);
          return { ...episode.sample(), done: episode.done };
        },
        async append(commands, until) {
          episode.append(commands, until);
        },
        async expose() {
          captures.push(episode.tick);
          return { tick: episode.tick, jpeg: image, camera: fixture.camera };
        },
        async startExpose() {
          if (stop === 240) throw new Error('unused frame');
          return host.expose();
        },
      };
      const opened = new Set<bigint>();
      const ended: bigint[] = [];
      let next = 1n;
      const connect = async (): Promise<Exchange> => {
        const sid = next++;
        return {
          greeting: Promise.resolve({ ...meta, frame_height: 384, block_state: true }),
          async ask(msg) {
            if (msg.type === 'end_session') {
              expect(msg.session_id).toBe(sid);
              ended.push(sid);
              return { type: 'session_ended', session_id: sid };
            }
            if (sid === 2n) await Bun.sleep(5);
            opened.add(sid);
            return { type: 'action', session_id: sid, step_id: msg.step_id, action: prediction(0) };
          },
          close() {},
        };
      };
      const run = new RemotePolicyRun(episode.spec, 42, 'fixture', spec, geometry, episode.sample(), host, connect,
        undefined, 'ymir-studio@1', mode);
      await run.advance(resolved.horizonTicks);
      await run.cancel();
      expect(episode.done).toBe(true);
      expect(run.tick).toBe(stop);
      expect(run.cleanup).toBe('session_ended');
      expect(ended).toEqual([...opened]);
      expect(ended.length).toBe(mode === 'async' && stop > 240 ? 2 : 1);
      expect(captures.every((tick) => tick < stop)).toBe(true);
      const source = readRecording(JSON.parse(JSON.stringify(episode.recording(run.trace))), spec, readTrace);
      const last = traceOf(source)!.blocks.at(-1)!;
      expect(last.endTick).toBe(stop);
      expect(last.submitted.length).toBe(Math.ceil((stop - last.startTick) / publicationTicks));
      expect(source.measuredJoints!.shape).toEqual([stop + 1, spec.joints.length]);
      const replay = replayEpisode(world, source);
      replay.advance(resolved.horizonTicks);
      const recorded = replay.recording();
      expect(recorded.measuredJoints!.data).toBe(source.measuredJoints!.data);
      expect(compareRecording(source, recorded).matches).toBe(true);
    }
  } finally {
    world.close();
  }
}, 30_000);
