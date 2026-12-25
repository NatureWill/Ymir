import { afterAll, beforeAll, expect, test } from 'bun:test';
import { installation, localManifest, localPhysics } from '../src/host/local';
import { readTrace } from '../src/policy/natura-1/recording';
import { readWorkcell, type Command, type Workcell } from '../src/sim/contract';
import { openEpisode, replayEpisode } from '../src/task/open';
import { resolveTask, type Actions } from '../src/task/task';
import type { Physics } from '../src/physics/mujoco';
import { ArmExecutor, targetProjector } from '../src/robot/arm';
import { compareRecording, readRecording } from '../src/sim/recording';
import dropInput from '../examples/drop.json';

let spec: Workcell, world: Physics;
beforeAll(async () => {
  spec = await localManifest();
  world = await localPhysics(spec);
});
afterAll(() => world?.close());
const deg = Math.PI / 180;
const left = (i: number) => `left_joint${i + 1}`;
const joint = (commands: Command[]): Actions => ({ format: 'ymir-actions@1', kind: 'joint', commands });

test('the arm angular speed matches the MuJoCo Jacobian of the last link', () => {
  const { mj, model, data } = world;
  const arms = new ArmExecutor(world);
  const jacobian = new mj.DoubleBuffer(3 * model.nv);
  try {
    for (const [side, prefix] of [
      [0, 'left'],
      [1, 'right'],
    ] as const) {
      const joints = Array.from({ length: 7 }, (_, i) =>
        mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT.value, `${prefix}_joint${i + 1}`)
      );
      const home = joints.map((_, i) => spec.joints.find((j) => j.name === `${prefix}_joint${i + 1}`)!.home);
      for (const offset of [0, 0.3, -0.7]) {
        const q = home.map((h, i) => h + offset * Math.sin(1.3 * i + 0.4)),
          v = q.map((_, i) => Math.cos(2.1 * i) - 0.2);
        joints.forEach((joint, i) => ((data.qpos as Float64Array)[model.jnt_qposadr[joint]] = q[i]));
        mj.mj_forward(model, data);
        mj.mj_jacBody(model, data, null, jacobian, model.jnt_bodyid[joints[6]]);
        const rows = jacobian.GetView() as Float64Array;
        const omega = [0, 1, 2].map((r) =>
          joints.reduce((sum, joint, i) => sum + rows[r * model.nv + model.jnt_dofadr[joint]] * v[i], 0)
        );
        expect(arms.angularSpeed(side, q, v)).toBeCloseTo(Math.hypot(...omega), 12);
      }
    }
  } finally {
    jacobian.delete();
  }
});

test('arm admission projects onto box and coupled half-spaces and is idempotent', () => {
  const admit = targetProjector(spec.armTracker.admission);
  // Reference requested and admitted J1-J7 samples across box and J6/J7 coupled boundaries.
  const golden = [
    [
      [1.5708, 1.5708, -1.5708, 2.53, 0, 0, 0],
      [1.5708, 1.5708, -1.5708, 2.399827721492203, 0, 0, 0],
    ],
    [
      [0.1, 0.2, 0.3, 1, 0.4, 0.8726646259971648, 1.3962634015954636],
      [0.1, 0.2, 0.3, 1, 0.4, 0.562499589549307, 1.1163583687034944],
    ],
    [
      [0.1, 0.2, 0.3, 1, 0.4, 1.0297442586766545, -1.5533430342749532],
      [0.1, 0.2, 0.3, 1, 0.4, 0.5603823048829533, -1.1187045490094538],
    ],
    [
      [0.1, 2.09, 0.3, 1, 0.4, -1.0122909661567112, 0.5235987755982988],
      [0.1, 1.8325957145940461, 0.3, 1, 0.4, -0.9162978572970231, 0.5235987755982988],
    ],
    [
      [0, 0, 0, 0, 0, -0.7853981633974483, -1.0471975511965976],
      [0, 0, 0, 0, 0, -0.6969471658627718, -0.9673759192750602],
    ],
  ];
  for (const [requested, expected] of golden) {
    const admitted = admit(requested);
    admitted.forEach((v, i) => expect(v).toBeCloseTo(expected[i], 12));
    expect(admit(admitted)).toEqual(admitted);
  }
});

test('arm targets are admitted, tracked within the stream profile and replayed from admission', () => {
  const requested = { [left(1)]: 0.5, [left(3)]: 2.53, [left(5)]: 50 * deg, [left(6)]: 80 * deg };
  const task = resolveTask({ ...dropInput, horizonTicks: 1200 }, spec);
  const run = openEpisode(world, task, 42, { capture: true, actions: joint([{ tick: 60, targets: requested }]) });
  const slots = Array.from({ length: 7 }, (_, i) => spec.joints.findIndex((j) => j.name === left(i)));
  const { velocityRadS: vmax, accelerationRadS2: amax, jerkRadS3: jmax } = spec.armTracker;
  const h = 1 / spec.physicsHz;
  const history: number[][] = [];
  while (!run.done) {
    run.advance(1);
    history.push(slots.map((s) => run.sample().targets[s]));
  }
  const at = (k: number, j: number) => history[k][j];
  for (let k = 3; k < history.length; k++)
    for (let j = 0; j < 7; j++) {
      const v = (at(k, j) - at(k - 1, j)) / h,
        a = (at(k, j) - 2 * at(k - 1, j) + at(k - 2, j)) / h ** 2,
        jerk = (at(k, j) - 3 * at(k - 1, j) + 3 * at(k - 2, j) - at(k - 3, j)) / h ** 3;
      expect(Math.abs(v)).toBeLessThanOrEqual(vmax[j] * (1 + 1e-6));
      expect(Math.abs(a)).toBeLessThanOrEqual(amax[j] * (1 + 1e-6));
      expect(Math.abs(jerk)).toBeLessThanOrEqual(jmax[j] * (1 + 1e-6));
    }
  // J2 reached its velocity limit, so the tracker, not the reference segment, set the pace.
  expect(Math.max(...history.slice(1).map((q, k) => Math.abs(q[1] - history[k][1]) / h))).toBeGreaterThan(
    vmax[1] * 0.99
  );
  const recording = readRecording(JSON.parse(JSON.stringify(run.recording())), spec, readTrace);
  const admitted = recording.issued[0].targets;
  expect(recording.issued).toHaveLength(1);
  expect(Object.keys(admitted).sort()).toEqual(Object.keys(requested).sort());
  expect(admitted[left(1)]).toBe(0.5);
  expect(admitted[left(3)]).toBeCloseTo(137.5 * deg, 12);
  expect(admitted[left(5)]).toBeCloseTo(0.562499589549307, 12);
  expect(admitted[left(6)]).toBeCloseTo(1.1163583687034944, 12);
  const final = run.sample();
  slots.forEach((s, j) => {
    const target = admitted[left(j)] ?? spec.joints[s].home;
    expect(final.targets[s]).toBeCloseTo(target, 6);
    expect(Math.abs(final.joints[s] - target)).toBeLessThan(0.01);
  });
  const replay = replayEpisode(world, recording);
  replay.advance(1200);
  expect(compareRecording(recording, replay.recording()).matches).toBe(true);
});

test('the end-effector angular speed limit slows a fast wrist motion', async () => {
  const targets = { [left(2)]: 0.0, [left(3)]: 2.2, [left(4)]: -1.5, [left(5)]: -0.5, [left(6)]: -0.9 };
  const task = resolveTask({ ...dropInput, horizonTicks: 300 }, spec),
    actions = joint([{ tick: 20, targets }]);
  const slots = Array.from({ length: 7 }, (_, i) => spec.joints.findIndex((j) => j.name === left(i)));
  const peak = (physics: Physics) => {
    const run = openEpisode(physics, task, 42, { actions }),
      arms = new ArmExecutor(physics);
    let previous = slots.map((s) => run.sample().targets[s]),
      fastest = 0;
    while (!run.done) {
      run.advance(1);
      const q = slots.map((s) => run.sample().targets[s]);
      const v = q.map((x, j) => (x - previous[j]) * spec.physicsHz);
      fastest = Math.max(fastest, arms.angularSpeed(0, previous, v));
      previous = q;
    }
    return fastest;
  };
  const unlimited = await localPhysics({
    ...spec,
    armTracker: { ...spec.armTracker, eefAngularVelocityRadS: 1000 },
  });
  try {
    expect(peak(unlimited)).toBeGreaterThan(5);
  } finally {
    unlimited.close();
  }
  // The tracker scales its velocity goal. Without the driver's output guard the emitted
  // commands can briefly exceed the limit while they settle onto that goal.
  const limited = peak(world);
  expect(limited).toBeGreaterThan(3.9);
  expect(limited).toBeLessThan(spec.armTracker.eefAngularVelocityRadS * 1.05);
});

test('the workcell keeps the arm admission envelope inside the travel and around home', () => {
  const copy = () => structuredClone(spec);
  expect(readWorkcell(copy(), installation)).toEqual(spec);
  const { armTracker, ...missing } = copy();
  expect(() => readWorkcell(missing, installation)).toThrow('/workcell');
  const wide = copy();
  wide.armTracker.admission.upperRad[3] = 3;
  expect(() => readWorkcell(wide, installation)).toThrow('/workcell');
  const short = copy();
  short.armTracker.jerkRadS3 = short.armTracker.jerkRadS3.slice(1);
  expect(() => readWorkcell(short, installation)).toThrow('/workcell');
  const tight = copy();
  tight.armTracker.admission.coupled[0].upperBoundRad = -0.01;
  expect(() => readWorkcell(tight, installation)).toThrow('/workcell');
  expect(spec.armTracker.responseTimeS).toBe(0.0222);
  expect(spec.armTracker.dampingRatio).toBe(2.0);
  expect(spec.armTracker.jerkRadS3).toEqual([8000, 8000, 10000, 10000, 12000, 12000, 12000]);
  expect(spec.armTracker.admission.lowerRad[1]).toBeCloseTo(-105 * deg, 12);
  expect(spec.armTracker.admission.upperRad[1]).toBeCloseTo(105 * deg, 12);
  expect(spec.armTracker.admission.softLowerRad?.[1]).toBeCloseTo(-100 * deg, 12);
  expect(spec.armTracker.admission.softUpperRad?.[1]).toBeCloseTo(100 * deg, 12);
});
