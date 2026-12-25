import { afterAll, beforeAll, expect, test } from 'bun:test';
import { localManifest, localPhysics } from '../src/host/local';
import type { Physics } from '../src/physics/mujoco';
import type { Workcell } from '../src/sim/contract';
import { checkStart } from '../src/task/check';
import { resolveTask, seedsOf } from '../src/task/task';
import stackInput from '../examples/stack.json';

let spec: Workcell, world: Physics;
beforeAll(async () => {
  spec = await localManifest();
  world = await localPhysics(spec);
});
afterAll(() => world?.close());

test('the check of a start reports a block that falls over and seeds that start alike', () => {
  const start = (blue: object, seeds: number[]) => {
    const objects = [
      { name: 'blue_block', positionM: [0.55, 0.17, 0.525], ...blue },
      { name: 'red_block', positionM: [0.5, -0.1, 0.525] },
    ];
    const task = resolveTask({ ...stackInput, scene: { ...stackInput.scene, objects }, episodes: { seeds } }, spec);
    return checkStart(world, task, seedsOf(task), 600);
  };
  // Two blocks at rest on the table, in the camera's frame, and one layout for one seed.
  const rest = start({}, [42]);
  expect(rest.objects.map((o) => o.findings)).toEqual([[], []]);
  expect(rest.objects[0].inView.value).toBe(1);
  expect(rest.objects.map((o) => o.inSight.value)).toEqual([1, 1]);
  // A block under the right hand at home is in the camera's frame and behind the wrist.
  const under = start({ positionM: [0.44, -0.26, 0.525] }, [42]);
  expect(under.objects[0].inView.value).toBe(1);
  expect(under.objects[0].inSight.value).toBeLessThan(0.5);
  expect(under.objects[0].findings).toEqual(['hidden_by_robot']);
  expect(rest.findings).toEqual([]);
  // A block leaned 0.5 rad on an edge, 20 mm up, falls flat: it drops, slides and turns, and has come to rest.
  const leaned = start({ positionM: [0.55, 0.17, 0.57], pitchRad: 0.5 }, [42]);
  expect(leaned.objects[0].findings).toEqual(['falls_at_start', 'moves_at_start', 'turns_at_start']);
  expect(leaned.objects[0].turnedRad.value).toBeCloseTo(0.5, 1);
  expect(leaned.objects[1].findings).toEqual([]);
  // The blocks are not stacked while the robot holds still. A block set on the other is, with nothing done.
  expect(rest.passed).toEqual([]);
  expect(start({ positionM: [0.5, -0.1, 0.576] }, [42])).toMatchObject({
    passed: [42],
    findings: ['passes_without_robot'],
  });
  // Seeds without jitter start from one layout. With jitter each has its own.
  expect(start({}, [1, 2, 3])).toMatchObject({ layouts: 1, findings: ['seeds_alike'] });
  expect(start({ jitterXYM: 0.01 }, [1, 2, 3])).toMatchObject({ layouts: 3, findings: [] });
});
