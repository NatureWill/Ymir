import { expect, test } from 'bun:test';
import { localManifest, localPhysics } from '../src/host/local';
import { motionOf } from '../src/host/motion';
import { policies } from '../src/sim/contract';
import { openEpisode } from '../src/task/open';
import { resolveTask } from '../src/task/task';
import { addTaskTeacher } from '../src/task/teachers';
import { scripted, type ScriptedTeacher } from '../src/task/teachers/script';
import { Pinch } from '../src/task/teachers/steps';
import stack from '../examples/stack.json';

// A task's own teacher, written as a script: it takes the blue block and carries it 10 cm toward the robot.
const block = 'blue_block';
addTaskTeacher(
  'script-carries-the-block',
  scripted(function* (stage) {
    const hand = new Pinch(stage, stage.near(block)),
      [x, y] = stage.object(block).pose;
    yield* hand.reach(block);
    if (!(yield* hand.close(block))) return 'missed';
    yield* hand.carry(block, [x - 0.1, y, stage.context.tableTopM + 0.002], stage.context.tableTopM + 0.1);
    yield* hand.open(block);
    yield* hand.retract(stage.context.tableTopM + 0.2);
    return 'carried';
  })
);

test("a task's own teacher runs its script, and the run tells how each step went and how the robot moved", async () => {
  const spec = await localManifest();
  const world = await localPhysics(spec);
  try {
    const task = resolveTask({ ...stack, id: 'script-carries-the-block', horizonTicks: 3600 }, spec);
    const episode = openEpisode(world, task, 42, { policy: policies.teacher, capture: true });
    const start = episode.measured.objects[task.scene.objects.findIndex((o) => o.name === block)].pose;
    episode.advance(3600);
    const { steps } = episode.controller as ScriptedTeacher;
    expect(steps.map((step) => [step.name, step.outcome])).toEqual([
      [`reach ${block}`, 'done'],
      [`close on ${block}`, 'done'],
      [`carry ${block}`, 'done'],
      [`let go of ${block}`, 'done'],
      ['retract', 'done'],
    ]);
    // Each step begins where the one before ended, and no part of the robot came down onto the table.
    steps.slice(1).forEach((step, i) => expect(step.from).toBe(steps[i].to!));
    expect(steps.every((step) => step.onTable === undefined)).toBe(true);
    expect(episode.controller.phase).toBe('hold');
    const motion = motionOf(world, episode.recording()),
      moved = motion.objects.find((o) => o.name === block)!,
      working = motion.hands.find((hand) => hand.pathM > 0)!;
    expect(moved).toMatchObject({ robotTouched: true });
    expect(moved.movedM).toBeGreaterThan(0.09);
    expect(moved.movedM).toBeLessThan(0.11);
    // The hand let the block go within a centimeter of the table.
    expect(moved.dropM!).toBeLessThan(0.01);
    expect(working.peakSpeedMS).toBeGreaterThan(0.2);
    expect(working.peakSpeedMS).toBeLessThan(1.5);
    // The wrist is fastest while the hand moves, on its way to the block or with it.
    expect(working.peakSpeedAtS!).toBeGreaterThan(working.movesFromS!);
    expect(working.peakSpeedAtS!).toBeLessThanOrEqual(working.movesUntilS!);
    // The other objects stayed where they were.
    for (const other of motion.objects.filter((o) => o.name !== block)) expect(other.robotTouched).toBe(false);
    expect(start[0] - episode.measured.objects[task.scene.objects.findIndex((o) => o.name === block)].pose[0]).toBeGreaterThan(0.09);
    // A movement that continues the last one starts where the working frame was last asked to stand, which the arm
    // does not reach a meter out. Once the arm is posed another way, it starts where the frame is commanded.
    const limb = (episode.controller as ScriptedTeacher).stage.left,
      at = limb.frame(),
      far = { center: [at.center[0] + 1, at.center[1], at.center[2]] as [number, number, number], axes: at.axes };
    const off = () => Math.hypot(...limb.start().center.map((v, i) => v - at.center[i]));
    expect(off()).toBeLessThan(1e-6);
    expect(limb.postureAt(far)).not.toEqual(limb.q.slice(0, 7));
    expect(limb.frame()).toEqual(at);
    expect(off()).toBeLessThan(1e-6);
    limb.follow(far);
    expect(limb.start()).toBe(far);
    expect(limb.frame().center[0]).toBeLessThan(far.center[0] - 0.3);
    limb.q[0] += 0.01;
    expect(limb.start()).toEqual(limb.frame());
  } finally {
    world.close();
  }
}, 120_000);
