import { afterAll, beforeAll, describe, expect, test } from 'bun:test';
import { localManifest, localPhysics } from '../src/host/local';
import type { Physics } from '../src/physics/mujoco';
import { policies, type Vec3 } from '../src/sim/contract';
import { openEpisode } from '../src/task/open';
import { resolveTask } from '../src/task/task';
import { addTaskTeacher, fingertips } from '../src/task/teachers';
import { DIGITS } from '../src/task/teachers/grip';
import { add, clamp, dot, length, scale, sub } from '../src/task/teachers/limb';
import { scripted, type ScriptedTeacher, type Stage } from '../src/task/teachers/script';
import stack from '../examples/stack.json';

const id = 'fingertips-solve-postures';
addTaskTeacher(id, scripted(function* () {}));

let world: Physics, stage: Stage;
beforeAll(async () => {
  const spec = await localManifest();
  expect(spec.id).toStartWith('rokae-wuji@');
  world = await localPhysics(spec);
  const episode = openEpisode(world, resolveTask({ ...stack, id }, spec), 42, { policy: policies.teacher });
  stage = (episode.controller as ScriptedTeacher).stage;
}, 60_000);
afterAll(() => world?.close());

// One hand, with its fingertips read from the simulator's kinematics apart from the solver.
function handOf(side: 'left' | 'right') {
  const limb = stage[side],
    arm = limb.home.slice(0, 7),
    joints = limb.joints.slice(7),
    frame = limb.frame(limb.fk(limb.home)),
    fk = stage.context.limbOf(DIGITS.map((digit) => digit + '_tip'))(side);
  return {
    joints,
    postures: limb.hand,
    solver: fingertips(stage, limb),
    // The tips in the working frame, thumb first.
    tips: (hand: number[]) =>
      fk([...arm, ...hand])
        .positions.slice(1)
        .map((p) => frame.axes.map((axis) => dot(axis, sub(p, frame.center))) as Vec3),
    turned: (v: Vec3) => frame.axes.reduce((sum, axis, i) => add(sum, scale(axis, v[i])), [0, 0, 0] as Vec3),
    // The engine's Jacobian of a fingertip in world over the four joints of its digit.
    jacobian(hand: number[], digit: number) {
      const own = limb.names.slice(7 + 4 * digit, 11 + 4 * digit),
        others = limb.names.filter((name) => !own.includes(name)),
        q = [...arm, ...hand],
        pose = world.limb([limb.prefix + DIGITS[digit] + '_tip'], [...own, ...others], 4)(
          [...own, ...others].map((name) => q[limb.names.indexOf(name)])
        );
      return pose.jacobian(pose.positions[0]).slice(0, 3);
    },
  };
}
// The position gain of a joint's actuator in the engine's model. The actuator of a joint has the joint's slot.
function gainOf(name: string) {
  const { actuator_gainprm: gains, nu } = world.model;
  return gains[(gains.length / nu) * world.spec.joints.findIndex((j) => j.name === name)] as number;
}
type HandUnderTest = ReturnType<typeof handOf>;
function expectInside({ joints }: HandUnderTest, hand: number[]) {
  hand.forEach((v, j) => {
    expect(v).toBeGreaterThanOrEqual(joints[j].lower + 0.02);
    expect(v).toBeLessThanOrEqual(joints[j].upper - 0.02);
  });
}
function expectReached(hand: HandUnderTest, solved: number[], points: Vec3[]) {
  const tips = hand.tips(solved);
  points.forEach((point, digit) => expect(length(sub(tips[digit], point))).toBeLessThan(1e-3));
}

describe.each(['left', 'right'] as const)('the %s hand', (side) => {
  test('reaches fingertip positions within a millimeter and inside its joint bounds', () => {
    const hand = handOf(side),
      { open, pinch, around, rest, clasp } = hand.postures;
    // The tips of one grasp, solved from another.
    for (const goal of [open, pinch, around, clasp.wrap])
      for (const near of [open, pinch, rest, clasp.spread]) {
        const points = hand.tips(goal),
          given = [...near],
          solved = hand.solver.reach(points, near);
        expect(solved).toHaveLength(20);
        expectReached(hand, solved, points);
        expectInside(hand, solved);
        expect(near).toEqual(given);
      }
    // Tips of postures spread about the pinch, each joint up to 0.3 rad off, from a fixed sequence.
    let state = 7;
    const random = () => (state = (state * 48271) % 2147483647) / 2147483647;
    for (let i = 0; i < 40; i++) {
      const points = hand.tips(
        pinch.map((v, j) => clamp(v + 0.6 * random() - 0.3, hand.joints[j].lower + 0.02, hand.joints[j].upper - 0.02))
      );
      const solved = hand.solver.reach(points, pinch);
      expectReached(hand, solved, points);
      expectInside(hand, solved);
    }
  });

  test('leaves the digits without a point as they were given', () => {
    const hand = handOf(side),
      { open, pinch } = hand.postures,
      points = hand.tips(pinch).slice(0, 2),
      solved = hand.solver.reach(points, open);
    expectReached(hand, solved, points);
    expect(solved.slice(8)).toEqual(open.slice(8));
  });

  test('stays inside its joint bounds for points no digit reaches', () => {
    const hand = handOf(side),
      { pinch } = hand.postures;
    let stopped = 0;
    for (const axis of [0, 1, 2])
      for (const off of [-1, 1]) {
        const points = hand.tips(pinch).map((p) => p.map((v, i) => (i === axis ? v + off : v)) as Vec3),
          solved = hand.solver.reach(points, pinch);
        expectInside(hand, solved);
        stopped += solved.filter((v, j) => v === hand.joints[j].lower + 0.02 || v === hand.joints[j].upper - 0.02).length;
      }
    // The bounds did hold joints back.
    expect(stopped).toBeGreaterThan(0);
  });

  test('leads each fingertip toward the force it is to push with', () => {
    const hand = handOf(side),
      forces: Vec3[] = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], [2, -1, 0.5]];
    for (const posture of [hand.postures.open, hand.postures.pinch, hand.postures.around])
      for (const force of forces) {
        const lead = hand.solver.lead(posture, DIGITS.map(() => force)),
          pushed = hand.turned(force);
        expect(lead).toHaveLength(20);
        expect(lead.every(Number.isFinite)).toBe(true);
        DIGITS.forEach((_, digit) => {
          const jacobian = hand.jacobian(posture, digit),
            dq = lead.slice(4 * digit, 4 * digit + 4),
            moved = jacobian.map((row) => row.reduce((sum, v, k) => sum + v * dq[k], 0)) as Vec3;
          expect(dot(moved, pushed)).toBeGreaterThan(0);
          // Through the joint's position gain in the engine's model, the lead is the torque that holds the force.
          dq.forEach((v, k) => {
            const torque = jacobian.reduce((sum, row, r) => sum + row[k] * pushed[r], 0);
            expect(Math.abs(v * gainOf(hand.joints[4 * digit + k].name) - torque)).toBeLessThan(1e-3 * length(force));
          });
        });
      }
    // A digit without a force adds nothing.
    const thumb = hand.solver.lead(hand.postures.pinch, [[1, 0, 0]]);
    expect(thumb.slice(0, 4).some((v) => v !== 0)).toBe(true);
    expect(thumb.slice(4).every((v) => v === 0)).toBe(true);
  });
});

test('the solver runs the same in Bun and in a browser', async () => {
  const source = await Bun.file(new URL('../src/task/teachers/fingertips.ts', import.meta.url)).text();
  // Trigonometry rounds differently between hosts. Square roots and the arithmetic operators do not.
  expect([...source.matchAll(/\bMath\s*(?:\.\s*(\w+)|\[)/g)].filter(([, name]) => name !== 'sqrt')).toEqual([]);
  expect(source).not.toMatch(/\b(?:process|Bun|require)\s*[.(]|\bimport\s*\(|\bimport\.meta\b/);
  const imports = [...source.matchAll(/\bfrom\s+['"]([^'"]+)['"]/g)].map(([, path]) => path);
  expect(imports.sort()).toEqual(['../../sim/contract', './grip', './limb', './script']);
});
