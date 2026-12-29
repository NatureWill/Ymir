import type { Physics } from '../physics/mujoco';
import type { Recording } from '../sim/recording';

const round = (value: number, digits = 4) => Number(value.toFixed(digits)) + 0;
const apart = (a: number[], b: number[]) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

// How the robot moved and what it did to the objects in a recording, as numbers to judge a demonstration by beside
// its verdict: how fast and how far each wrist travelled, how fast the joints turned, and for each object how far
// it went, how fast, whether the robot touched it, and from what height it was let go. The wrists are placed by
// the model's kinematics at the recorded joints, and rates are differences between samples. Each peak of a hand
// comes with the time of the sample that ends it, which the steps of a teacher's result place in the script.
export function motionOf(world: Physics, source: Recording) {
  const { samples, contacts, sampleStride } = source,
    { spec } = world,
    hz = spec.physicsHz,
    dt = sampleStride / hz,
    seconds = (tick: number) => round(tick / hz, 3);
  const names = source.spec.scene.objects.map((o) => o.name);
  world.scene(source.spec.scene.ground, source.spec.scene.objects);
  // A sample's time step is the stride, but for the last sample of an episode that ends between two.
  const steps = samples.slice(1).map((sample, i) => (sample.tick - samples[i].tick) / hz);
  const rates = (values: number[][]) => values.slice(1).map((row, i) => row.map((v, j) => (v - values[i][j]) / steps[i]));
  const peak = (rows: number[][]) => rows.reduce((most, row) => Math.max(most, Math.hypot(...row)), 0);
  // The row with the largest size, a rate over the samples from `first`, and the time of the sample that ends it.
  const peakAt = (rows: number[][], first: number, size: (row: number[]) => number = (row) => Math.hypot(...row)) => {
    const sizes = rows.map(size),
      value = Math.max(0, ...sizes);
    return { value, atS: seconds(samples[Math.max(0, sizes.indexOf(value)) + first].tick) };
  };
  const hands = (['left', 'right'] as const).map((side) => {
    const prefix = side === 'left' ? 'l_' : 'r_',
      slots = spec.joints.flatMap((j, slot) => (j.name.startsWith(j.kind === 'arm' ? side : prefix) ? [slot] : [])),
      arm = slots.filter((slot) => spec.joints[slot].kind === 'arm'),
      fingers = slots.filter((slot) => spec.joints[slot].kind === 'hand');
    const wristOf = world.limb(
      [prefix + 'wrist'],
      slots.map((slot) => spec.joints[slot].name),
      7
    );
    const wrist = samples.map((sample) => wristOf(slots.map((slot) => sample.joints[slot])).positions[0] as number[]),
      velocity = rates(wrist),
      turning = (among: number[]) =>
        peakAt(rates(samples.map((sample) => among.map((slot) => sample.joints[slot]))), 1, (row) =>
          Math.max(...row.map(Math.abs))
        ),
      fastest = peakAt(velocity, 1),
      hardest = peakAt(rates(velocity), 2),
      [armTurn, fingerTurn] = [turning(arm), turning(fingers)];
    const moving = velocity.flatMap((v, i) => (Math.hypot(...v) > 0.01 ? [samples[i].tick] : []));
    return {
      side,
      pathM: round(wrist.slice(1).reduce((sum, at, i) => sum + apart(at, wrist[i]), 0)),
      peakSpeedMS: round(fastest.value),
      peakAccelerationMS2: round(hardest.value, 2),
      peakArmJointSpeedRadS: round(armTurn.value, 3),
      peakFingerJointSpeedRadS: round(fingerTurn.value, 3),
      // For a hand that moves: when each peak occurs, and the first and last moments the wrist travels faster than
      // 1 cm/s.
      ...(moving.length && {
        peakSpeedAtS: fastest.atS,
        peakAccelerationAtS: hardest.atS,
        peakArmJointSpeedAtS: armTurn.atS,
        peakFingerJointSpeedAtS: fingerTurn.atS,
        movesFromS: seconds(moving[0]),
        movesUntilS: seconds(moving.at(-1)! + sampleStride),
      }),
    };
  });
  const goal = JSON.stringify(source.goal ?? '');
  const objects = names.map((name, k) => {
    const poses = samples.map((sample) => sample.objectPoses[k]),
      held = contacts.filter((event) => event.objects[k].robot.length),
      // The last contact event with the robot on the object, and the first after it without.
      last = held.at(-1),
      released = last && contacts.find((event) => event.tick > last.tick && !event.objects[k].robot.length);
    const at = (tick: number) => poses[Math.min(poses.length - 1, Math.ceil(tick / sampleStride))];
    return {
      name,
      // Whether the success rule names the object.
      inGoal: goal.includes(`"${name}"`),
      movedM: round(apart(poses[0], poses.at(-1)!)),
      peakSpeedMS: round(peak(rates(poses.map((pose) => pose.slice(0, 3))))),
      robotTouched: held.length > 0,
      ...(held.length && { firstTouchS: seconds(held[0].tick) }),
      // When the robot let go for the last time, and how far the object then came down to where it ended.
      ...(released && {
        releasedS: seconds(released.tick),
        dropM: round(at(released.tick)[2] - poses.at(-1)![2]),
      }),
    };
  });
  const { successTick } = source.result as { successTick?: number };
  return {
    task: source.spec.task,
    seed: source.spec.seed,
    seconds: seconds(samples.at(-1)!.tick),
    success: source.result.success,
    ...(successTick !== undefined && { successS: seconds(successTick) }),
    hands,
    objects,
  };
}

// The numbers of one recording's motion that a batch lists beside its verdict: the larger peak of the two hands, how
// far each object the robot let go then dropped, and the farthest an object moved that the robot never touched.
export function motionSummaryOf({ hands, objects }: ReturnType<typeof motionOf>) {
  const untouched = objects.filter((o) => !o.robotTouched).map((o) => o.movedM);
  return {
    maxWristSpeedMS: Math.max(...hands.map((hand) => hand.peakSpeedMS)),
    maxWristAccelerationMS2: Math.max(...hands.map((hand) => hand.peakAccelerationMS2)),
    maxFingerSpeedRadS: Math.max(...hands.map((hand) => hand.peakFingerJointSpeedRadS)),
    dropMByObject: Object.fromEntries(objects.flatMap((o) => (o.dropM === undefined ? [] : [[o.name, o.dropM]]))),
    ...(untouched.length && { untouchedMaxMovedM: Math.max(...untouched) }),
  };
}
export type MotionSummary = ReturnType<typeof motionSummaryOf>;
// The largest of each number over several episodes. `onTableEpisodes` counts those with a step that ran the robot
// onto the table. Only a scripted teacher reports steps, so without any the count is left out, not zero.
export function largestMotion(episodes: { motion?: MotionSummary; steps?: { onTable?: string[] }[] }[]) {
  const measured = episodes.flatMap((episode) => (episode.motion ? [{ ...episode, motion: episode.motion }] : []));
  if (!measured.length) return undefined;
  const largest = (of: (motion: MotionSummary) => number) => Math.max(...measured.map(({ motion }) => of(motion)));
  const drops: Record<string, number> = {};
  for (const { motion } of measured)
    for (const [name, dropM] of Object.entries(motion.dropMByObject))
      drops[name] = Math.max(drops[name] ?? dropM, dropM) + 0;
  const scripted = measured.filter(({ steps }) => steps),
    untouched = measured.flatMap(({ motion }) => motion.untouchedMaxMovedM ?? []);
  return {
    // The episodes these numbers cover.
    episodes: measured.length,
    maxWristSpeedMS: largest((motion) => motion.maxWristSpeedMS),
    maxWristAccelerationMS2: largest((motion) => motion.maxWristAccelerationMS2),
    maxFingerSpeedRadS: largest((motion) => motion.maxFingerSpeedRadS),
    maxDropMByObject: drops,
    ...(scripted.length && {
      onTableEpisodes: scripted.filter(({ steps }) => steps!.some((step) => step.onTable?.length)).length,
    }),
    ...(untouched.length && { untouchedMaxMovedM: Math.max(...untouched) }),
  };
}
