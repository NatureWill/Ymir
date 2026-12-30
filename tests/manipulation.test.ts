import { afterAll, beforeAll, expect, test } from 'bun:test';
import { localManifest, localPhysics } from '../src/host/local';
import type { Physics } from '../src/physics/mujoco';
import { manipulationPolicy, policies, type Vec3, type Workcell } from '../src/sim/contract';
import { compareRecording, readRecording } from '../src/sim/recording';
import { readTrace } from '../src/policy/remote-policy/recording';
import { openEpisode, replayEpisode } from '../src/task/open';
import { resolveTask } from '../src/task/task';
import { readIntent, readTeleopProgram, TeleopController, type ManipulationIntent } from '../src/task/teleop';
import { axesAngleRad, stepAxes } from '../src/task/manipulation/motion';
import { length, scale, sub, type Axes } from '../src/task/teachers/limb';
import stack from '../examples/stack.json';
import push from '../examples/push.json';

let spec: Workcell, world: Physics;
beforeAll(async () => {
  spec = await localManifest();
  world = await localPhysics(spec);
});
afterAll(() => world.close());

function hover(side: 'left' | 'right' = 'left') {
  const e = openEpisode(world, resolveTask(push, spec), 42, { policy: manipulationPolicy, unlimited: true, capture: true });
  const c = e.controller as TeleopController;
  e.advance(120);
  c.apply({ type: 'move', side, center: [0.5, side === 'left' ? 0.16 : -0.16, 0.68], motion: 'arc' });
  e.advance(1800);
  expect(c.state()[side].stopReason).toBe('reached');
  return { e, c };
}

test('coordinated travel respects the workspace at every sample and reports the original residual', () => {
  const { e, c } = hover();
  const action = {
    type: 'nudge', side: 'left', deltaM: [0, 0, -0.29], wrist: { pivot: 'grip', swayDeg: 3 },
  } satisfies ManipulationIntent;
  const preview = c.preview(action, world.joints());
  expect(preview.limited).toContain('workspace');
  const id = c.submit(action);
  e.advance(1);
  expect(c.state().left.target).toEqual(preview.end.center);
  expect(c.state().left.target[2]).toBeCloseTo(0.48, 6);
  expect(c.status(id)?.limited).toContain('workspace');
  for (let i = 0; i < 240 && !c.status(id)?.endTick; i++) {
    e.advance(20);
    expect(c.state().left.reference[2]).toBeGreaterThanOrEqual(0.48 - 1e-8);
  }
  expect(c.status(id)?.phase).toBe('finished');
  expect(c.status(id)?.progress.left?.remainingM).toBeGreaterThan(0.08);
  expect(c.status(id)?.reason).not.toBe('reached');
});

test('settling at a clipped target reports limited with the missing travel', () => {
  const { e, c } = hover();
  const deltaM = sub([0.08, 0.32, 0.68], c.state().left.measured);
  const id = c.submit({ type: 'nudge', side: 'left', deltaM });
  e.advance(3000);
  expect(c.status(id)?.reason).toBe('limited');
  expect(c.status(id)?.progress.left?.remainingM).toBeCloseTo(0.04, 3);
});

test('a measured 3 mm nudge settles before completion and rejects competing commands', () => {
  const { e, c } = hover();
  const start = c.state().left.measured;
  const id = c.submit({ type: 'nudge', side: 'left', deltaM: [0.003, 0, 0], profile: 'slow' });
  const busy = c.submit({ type: 'grip', side: 'left', mode: 'wrap' });
  e.advance(20);
  expect(c.status(id)?.phase).toBe('running');
  expect(c.status(busy)?.reason).toBe('busy');
  expect(c.state().left.mode).toBe('pinch');
  e.advance(600);
  expect(c.status(id)?.reason).toBe('reached');
  expect(length(sub(sub(c.state().left.measured, start), [0.003, 0, 0]))).toBeLessThan(0.0005);
});

test('draft previews are isolated and a manual jog cannot overwrite a queued or running action', () => {
  const { e, c } = hover();
  const before = c.state(), joints = world.joints();
  const draft = {
    type: 'nudge', side: 'left', deltaM: [0.003, 0, 0], wrist: { swayDeg: 6, pivot: 'grip' },
    fingers: [{ digits: ['middle'], tipDeg: 6 }],
  } satisfies ManipulationIntent;
  const preview = c.preview(draft, joints);
  expect(preview.end.axes).not.toEqual(preview.start.axes);
  expect(preview.command[preview.slots[12]]).toBeGreaterThan(joints[preview.slots[12]]);
  expect(world.joints()).toEqual(joints);
  expect(c.state()).toEqual(before);
  const id = c.submit(draft);
  const grip = { type: 'grip', side: 'left', mode: 'wrap' } as const;
  c.apply(grip);
  expect(c.state().left.mode).toBe('pinch');
  e.advance(20);
  expect(c.status(id)?.phase).toBe('running');
  c.apply(grip);
  expect(c.state().left.mode).toBe('pinch');
  e.advance(1000);
  expect(c.status(id)?.reason).toBe('reached');
  c.apply(grip);
  expect(c.state().left.mode).toBe('wrap');
  expect(c.state().left.operation).toBeUndefined();
  expect(c.state().latest).toBeUndefined();
  expect(c.status(id)?.reason).toBe('reached');
});

test('stop cancels the finger ramp before declaring measured stillness', () => {
  const { e, c } = hover();
  const grasp = c.submit({ type: 'grip', side: 'left', mode: 'wrap', closure: 1 });
  e.advance(80);
  const stop = c.stop('left');
  e.advance(1);
  expect(c.status(grasp)?.reason).toBe('replaced');
  expect(c.status(stop)?.phase).toBe('stopping');
  const issued = e.snapshot().issued.length;
  e.advance(600);
  expect(c.status(stop)?.reason).toBe('stopped');
  expect(e.snapshot().issued.length).toBe(issued);
  const move = c.submit({ type: 'nudge', side: 'left', deltaM: [0, 0, 0.1], profile: 'creep', timeoutS: 0.1 });
  e.advance(100);
  expect(c.status(move)?.reason).toBe('timeout');
  expect(c.status(move)?.progress.left!.remainingM).toBeGreaterThan(0.08);
});

test('teleop program reports outcomes and replays the targets admitted by the drivers', () => {
  const teleop = readTeleopProgram({ format: 'ymir-teleop@1', steps: [
    { tick: 60, action: { type: 'move', side: 'left', center: [0.50, 0.16, 0.68] } },
    { tick: 1900, action: { type: 'nudge', side: 'left', wrist: { pivot: 'grip', swayDeg: 10 } } },
  ] });
  const e = openEpisode(world, resolveTask(push, spec), 42, { teleop, horizonTicks: 3100, capture: true });
  e.advance(3100);
  expect(e.controller.steps?.map(s => s.outcome)).toEqual(['reached', 'reached']);
  const rec = readRecording(e.recording(), spec, readTrace);
  expect(rec.policy).toEqual(policies.teleop);
  const replay = replayEpisode(world, rec);
  replay.advance(rec.spec.horizonTicks);
  expect(compareRecording(rec, replay.recording()).matches).toBe(true);
}, 20000);

test('slow turns maintain a virtual pivot across both hands and two lever lengths', () => {
  const peaks: number[] = [];
  const period = Math.round(spec.physicsHz * spec.handTracker.segmentS);
  for (const side of ['left', 'right'] as const) for (const rollDeg of [60, -60, 32, -32]) {
    for (const pivotOffsetM of [0.06, 0.12]) {
      const { e, c } = hover(side);
      const point = (): Vec3 => {
        const h = c.state()[side];
        return sub(h.measured, scale(h.measuredAxes[2], pivotOffsetM));
      };
      const origin = point();
      const id = c.submit({ type: 'orient', side, rollDeg, pivotOffsetM, profile: 'slow' });
      let max = 0, peakSpeed = 0, previous = c.state()[side].measured;
      for (let i = 0; i < 4 * spec.physicsHz; i++) {
        e.advance(1);
        max = Math.max(max, length(sub(point(), origin)));
        if (i % period === 0) {
          const ref = c.state()[side].reference;
          peakSpeed = Math.max(peakSpeed, length(sub(ref, previous)) * spec.physicsHz / period);
          previous = ref;
        }
        if (e.tick > (c.status(id)?.endTick ?? Infinity) + spec.physicsHz) break;
      }
      expect(c.status(id)?.reason).toBe('reached');
      expect(peakSpeed).toBeLessThanOrEqual(0.090001);
      peaks.push(max);
    }
  }
  peaks.sort((a, b) => a - b);
  expect((peaks[7] + peaks[8]) / 2).toBeLessThanOrEqual(0.010);
  expect(peaks[15]).toBeLessThanOrEqual(0.012);
}, 90000);

test('a 180 degree orient takes bounded intermediate steps', () => {
  const from: Axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const to: Axes = [[-1, 0, 0], [0, -1, 0], [0, 0, 1]];
  const next = stepAxes(from, to, 0.01);
  expect(axesAngleRad(from, next)).toBeCloseTo(0.01, 7);
  expect(axesAngleRad(next, to)).toBeCloseTo(Math.PI - 0.01, 7);
});

test('precision validation rejects ambiguous groups, unknown fields and unstable support definitions', () => {
  const action = { type: 'nudge', side: 'left', deltaM: [0, 0, 0.02] };
  const index = { digits: ['index'], tipDeg: 5 };
  for (const extra of [
    { profile: ['slow'] }, { fingers: [index, index] }, { fingers: [{ ...index, typo: 0 }] },
    { support: { all: ['thumb'], of: ['thumb'], min: 1 } },
    { support: { of: ['ring'], min: 2 } }, { contactDigits: ['middle'] },
    { wrist: { pivot: 'a22', swayDeg: 3 } }, { wrist: { bendDeg: 3 }, deltaYawDeg: 2 },
  ]) expect(() => readIntent({ ...action, ...extra })).toThrow();
});

test('touches on separate objects cannot establish a grasp or qualify as support', () => {
  const { e, c } = hover();
  const touch = (...robot: string[]) => ({ ...e.measured.objects[0], robot });
  const id = c.submit({
    type: 'nudge', side: 'left', deltaM: [0.01, 0, 0], support: { all: ['thumb'], of: ['index'], min: 1 },
  });
  c.next(e.tick, { objects: [touch('l_thumb'), touch('l_index_finger')] });
  expect(c.state().left.freshContacts).toEqual(['thumb', 'index']);
  expect(c.state().left.held).toBeFalse();
  expect(c.status(id)?.reason).toBe('support_missing');
  const period = Math.round(spec.physicsHz * spec.handTracker.segmentS);
  c.next(e.tick + period, { objects: [touch('l_thumb', 'l_index_finger'), touch()] });
  expect(c.state().left.held).toBeTrue();
});

test('one command moves the selected point and both digit groups on the first control tick', () => {
  const { e, c } = hover();
  const initial = c.state().left;
  const before = e.commanded().slice();
  const id = c.submit({
    type: 'nudge', side: 'left', profile: 'slow', timeoutS: 4, deltaM: [-0.002, 0.039, 0.01],
    wrist: { pivot: 'grip', bendDeg: 12, swayDeg: -13 },
    fingers: [{ digits: ['index'], curlDelta: -0.1 }, { digits: ['middle'], tipDeg: 6 }],
  });
  e.advance(1);
  const changed = spec.joints.filter((_, i) => e.commanded()[i] !== before[i]);
  expect(changed.some(j => j.kind === 'arm')).toBeTrue();
  for (const name of ['l_index_finger_mcp_flex', 'l_middle_finger_dip'])
    expect(changed.some(j => j.name === name)).toBeTrue();
  e.advance(2300);
  expect(c.status(id)?.reason).toBe('reached');
  const after = c.state().left;
  expect(after.measuredFingersDeg[11] - initial.measuredFingersDeg[11]).toBeCloseTo(6, 0);
  expect(after.measuredFingersDeg[4]).toBeLessThan(initial.measuredFingersDeg[4]);
  expect(c.status(id)?.progress.left?.remainingM).toBeLessThan(0.005);
});

function aboveBlock(mode: 'point' | 'wrap' | 'pinch' | 'hook') {
  const e = openEpisode(world, resolveTask(stack, spec), 42, { policy: manipulationPolicy, unlimited: true });
  const c = e.controller as TeleopController;
  e.advance(120);
  const [x, y, z] = e.measured.objects[0].pose;
  function execute(action: ManipulationIntent) {
    const id = c.submit(action);
    for (let i = 0; i < 120 && c.status(id)?.endTick === undefined; i++) e.advance(20);
    return c.status(id)!;
  }
  expect(execute({ type: 'grip', side: 'left', mode, closure: 0 }).reason).toBe('reached');
  expect(execute({ type: 'move', side: 'left', center: [x, y, z + 0.06] }).reason).toBe('reached');
  return { e, c, execute };
}

test('a probe stops on fresh index contact and reports the unfinished travel', () => {
  const { execute } = aboveBlock('point');
  const s = execute({ type: 'nudge', side: 'left', deltaM: [0, 0, -0.085], until: 'contact', contactDigits: ['index'], profile: 'slow' });
  expect(s.reason).toBe('contact');
  expect(s.contactDigit).toBe('index');
  expect(s.progress.left!.remainingM).toBeGreaterThan(0.02);
});

test('four-digit hook leaves the thumb alone', () => {
  const { c, execute } = aboveBlock('hook');
  const initial = c.state().left.measuredFingersDeg;
  const s = execute({ type: 'nudge', side: 'left', fingers: [{ digits: ['index', 'middle', 'ring', 'pinky'], curlDelta: 0.22 }] });
  expect(s.reason).toBe('reached');
  const after = c.state().left.measuredFingersDeg;
  for (const i of [4, 8, 12, 16]) expect(after[i] - initial[i]).toBeGreaterThan(10);
  expect(after[0]).toBeCloseTo(initial[0], 0);
});

for (const mode of ['pinch', 'wrap'] as const) {
  test(mode + ' maintains thumb and middle contact during an index edit and interrupts on support loss', () => {
    const { c, e, execute } = aboveBlock(mode);
    const step = { type: 'nudge', side: 'left' } as const;
    const support = { all: ['thumb' as const], of: ['middle' as const], min: 1 };
    expect(execute({ ...step, deltaM: [0, 0, -0.065] }).reason).toBe('reached');
    expect(execute({ type: 'grip', side: 'left', closure: 1, force: 'med' }).reason).toBe('reached');
    e.advance(400);
    const before = e.commanded().slice();
    const missing = execute({ ...step, deltaM: [0, 0, 0.1], support: { ...support, of: ['pinky'] } });
    expect(missing.reason).toBe('support_missing');
    expect(e.commanded()).toEqual(before);
    const trim = execute({ ...step, support, fingers: [{ digits: ['index'], curlDelta: -0.08 }] });
    expect(trim.reason).toBe('reached');
    expect(trim.supportSatisfied).toBeTrue();
    const q = c.state().left.measuredFingersDeg[7];
    expect(execute({ ...step, support, deltaM: [0, 0, 0.08], profile: 'slow' }).reason).toBe('reached');
    expect(e.measured.objects[0].table).toBeFalse();
    expect(c.state().left.measuredFingersDeg[7]).toBeCloseTo(q, 0);
    const lost = execute({ ...step, support, deltaM: [0, 0, 0.01], fingers: [{ digits: ['middle'], curlDelta: -0.8 }] });
    expect(lost.reason).toBe('support_lost');
    expect(lost.supportSatisfied).toBeFalse();
    expect(lost.progress.left!.remainingM).toBeGreaterThan(0.003);
  }, 10000);
}
