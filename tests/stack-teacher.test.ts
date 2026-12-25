import { afterAll, beforeAll, expect, test } from 'bun:test';
import { localManifest, localPhysics } from '../src/host/local';
import { readTrace } from '../src/policy/natura-1/recording';
import { policies, type Workcell } from '../src/sim/contract';
import { openEpisode, replayEpisode } from '../src/task/open';
import { resolveTask, seedsOf } from '../src/task/task';
import type { Physics } from '../src/physics/mujoco';
import { compareRecording, readRecording } from '../src/sim/recording';
import stackInput from '../examples/stack.json';
import threeInput from '../examples/stack-three.json';
import orderedInput from '../examples/stack-ordered.json';
// The example tasks register their teachers.
import '../examples';

let spec: Workcell, world: Physics;
beforeAll(async () => {
  spec = await localManifest();
  world = await localPhysics(spec);
});
afterAll(() => world?.close());

// Ten simulated seconds, enough for a three-block tower and the return home.
const horizonTicks = 6000;
const pads = /^[lr]_(thumb|index_finger|middle_finger)_(distal|tip_sensor_frame)_collision_\d+$/;

test(
  'the stack teacher builds each example tower with thumb, index and middle pads',
  async () => {
    for (const [input, hands] of [
      [stackInput, ['l_']],
      [threeInput, ['l_', 'r_']],
      [orderedInput, ['l_', 'r_']],
    ] as const) {
      const task = resolveTask(input, spec);
      const run = openEpisode(world, task, 42, { capture: true, policy: policies.teacher, horizonTicks });
      expect(run.controller.phase).toBe('wait');
      run.advance(horizonTicks);
      expect(run.controller.phase).toBe('hold');
      const rec = await readRecording(run.recording(), spec, readTrace);
      expect(rec.result).toMatchObject({ success: true, reason: 'stacked_at_rest' });
      expect(rec.result.stackOffsetM!).toBeLessThan(0.01);
      if ('ordered' in task.success!) expect(rec.result.orderedLevels).toBe(task.scene.objects.length);
      // Only the three pinching pads ever touch a block, and each hand takes the blocks on its side.
      expect(rec.result.robotGeoms!.every((geom) => pads.test(geom))).toBe(true);
      expect([...new Set(rec.result.robotGeoms!.map((geom) => geom.slice(0, 2)))].sort()).toEqual([...hands]);
      // Targets leave once per 30 Hz Action period, and both arms end at home.
      expect(rec.issued.every((command) => command.tick % 20 === 0)).toBe(true);
      const last = rec.samples.at(-1)!;
      spec.joints.forEach((joint, i) => {
        if (joint.kind === 'arm') expect(Math.abs(last.joints[i] - joint.home)).toBeLessThan(0.01);
      });
      const replay = replayEpisode(world, rec);
      replay.advance(horizonTicks);
      expect(compareRecording(rec, replay.recording()).matches).toBe(true);
    }
  },
  120000
);

test(
  'the stack teacher follows jittered and turned blocks and retries a block it cannot hold',
  () => {
    const objects = threeInput.scene.objects.map((object, i) => ({
      ...object,
      jitterXYM: 0.02,
      yawRad: 0.3 * (i - 1),
    }));
    const task = resolveTask({ ...threeInput, episodes: { seeds: [3, 8] }, scene: { ...threeInput.scene, objects } }, spec);
    const firstTargets = [];
    for (const seed of seedsOf(task)) {
      const run = openEpisode(world, task, seed, { capture: true, policy: policies.teacher, horizonTicks });
      run.advance(horizonTicks);
      expect(run.result()).toMatchObject({ success: true, reason: 'stacked_at_rest' });
      firstTargets.push(run.recording().issued.slice(0, 30));
    }
    expect(firstTargets[0]).not.toEqual(firstTargets[1]);
    // A block beyond the arm's reach is tried three times and left where it is.
    const far = resolveTask(
      {
        ...stackInput,
        scene: {
          ...stackInput.scene,
          objects: [{ ...stackInput.scene.objects[0], positionM: [0.94, 0.48, 0.525] }, stackInput.scene.objects[1]],
        },
      },
      spec
    );
    const lost = openEpisode(world, far, 42, { policy: policies.teacher, horizonTicks: 12000 });
    lost.advance(12000);
    expect(lost.result()).toMatchObject({ success: false, reason: 'not_stacked' });
    expect(lost.controller.phase).toBe('hold');
  },
  120000
);
