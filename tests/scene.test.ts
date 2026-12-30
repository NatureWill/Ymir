import { expect, test } from 'bun:test';
import { installation, localManifest, localPhysics } from '../src/host/local';
import { policies, type Workcell } from '../src/sim/contract';
import { hold } from '../src/sim/controllers/actions';
import { Episode } from '../src/sim/episode';
import type { SceneGround } from '../src/sim/scene';
import { openEpisode } from '../src/task/open';
import { instantiate, resolveTask, seedsOf } from '../src/task/task';
import dropInput from '../examples/drop.json';
import stackInput from '../examples/stack-three.json';

async function packages() {
  const specs = new Map<string, Workcell>();
  for (const station of Object.keys(installation().stations)) {
    const spec = await localManifest(station);
    specs.set(spec.packageSha256, spec);
  }
  return [...specs.values()];
}

test('a scene holds the objects of its task in task order and recompiles only when they change', async () => {
  const [spec] = await packages();
  const world = await localPhysics(spec);
  try {
    const task = resolveTask(stackInput, spec);
    const [seed] = seedsOf(task);
    const episode = openEpisode(world, task, seed);
    const model = world.model;
    expect(world.objects.map((o) => o.name)).toEqual(task.scene.objects.map((o) => o.name));
    expect(world.model.nq).toBe(spec.joints.length + 7 * task.scene.objects.length);
    episode.advance(10);
    openEpisode(world, task, seed);
    expect(world.model).toBe(model);
    const reversed = { ...task, scene: { ...task.scene, objects: [...task.scene.objects].reverse() } };
    openEpisode(world, reversed, seed);
    expect(world.model).not.toBe(model);
    expect(world.objects.map((o) => o.name)).toEqual(reversed.scene.objects.map((o) => o.name));
    expect(() => world.scene(undefined, ['blue_block', 'blue_block'])).toThrow('Unknown or repeated workcell object');
    expect(() => world.reset([{ name: 'another_block', positionM: [0.5, 0, 0.6] }])).toThrow(
      'Unknown or repeated workcell object'
    );
  } finally {
    world.close();
  }
});

test('an episode stands on the ground its scene states, or on the installation’s', async () => {
  const [spec] = await packages();
  const world = await localPhysics(spec);
  try {
    expect(world.ground).toBe(world.base);
    // A table 5 cm below the workstation's, on the same fixtures.
    const [table] = world.base.surfaces,
      low: SceneGround = { ...world.base, surfaces: [{ ...table, topM: 0.45 }] };
    const episode = instantiate(resolveTask(dropInput, spec), 42),
      still = { controller: () => hold, policy: policies.hold };
    const run = new Episode(world, { ...episode, scene: { ...episode.scene, ground: low } }, still);
    expect(world.ground).toBe(low);
    const top = world.geomNames.indexOf('table_top');
    expect(world.model.geom_pos[3 * top + 2] + world.model.geom_size[3 * top + 2]).toBeCloseTo(0.45, 12);
    run.advance(episode.horizonTicks);
    expect(run.measured.objects[0].pose[2]).toBeCloseTo(0.45 + 0.025, 3);
    expect(run.measured.objects[0].table).toBe(true);
    // A scene without a ground of its own stands on the installation's, and the same ground composes once.
    new Episode(world, episode, still);
    expect(world.ground).toEqual({
      surfaces: world.base.surfaces,
      fixtures: world.base.fixtures,
      contact: world.base.contact,
    });
    const model = world.model;
    new Episode(world, { ...episode, scene: { ...episode.scene, ground: { ...world.base } } }, still);
    expect(world.model).toBe(model);
  } finally {
    world.close();
  }
});
