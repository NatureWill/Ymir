import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterAll, beforeAll, expect, test } from 'bun:test';
import loadMuJoCo from '@mujoco/mujoco';
import { groundOf, installation, localManifest, localPhysics, localReplayManifest, workcellDir } from '../src/host/local';
import { readTrace } from '../src/policy/remote-policy/recording';
import { recordedManifestPaths, type Workcell } from '../src/sim/contract';
import { Physics } from '../src/physics/mujoco';
import { compareRecording, readRecording } from '../src/sim/recording';
import { handOf } from '../src/sim/rules/rule';
import { openEpisode, replayEpisode } from '../src/task/open';
import { resolveTask } from '../src/task/task';

// A program that embeds the simulator builds its own objects into a library and adds it to a station's. Here it is
// the library `fixtures`, which `bun run test` builds from tests/fixtures/objects. Its `folding_arm` is a fixed base, a
// part on it, a part on that part, and two named points.
let spec: Workcell, world: Physics, tableTopM: number;
beforeAll(async () => {
  spec = await localManifest('nominal', ['fixtures']);
  world = await localPhysics(spec);
  tableTopM = groundOf().surfaces[0].topM;
});
afterAll(() => world?.close());

test('a station offers the objects of its installation’s library and then of each added one', async () => {
  expect(spec.libraries.map((l) => l.id)).toEqual(['objects', 'fixtures']);
  expect(spec.objects.find((o) => o.name === 'folding_arm')).toMatchObject({
    name: 'folding_arm',
    fixed: true,
    joints: [
      { name: 'upper', kind: 'hinge' },
      { name: 'fore', parent: 'upper', kind: 'hinge' },
    ],
    sites: [
      { name: 'foot', posM: [0.05, 0, 0] },
      { name: 'tip', part: 'fore', posM: [0, 0, 0.08], axis: [0, 0, 1] },
    ],
  });
  const own = await localManifest();
  expect(own.libraries.map((l) => l.id)).toEqual(['objects']);
  expect(own.objects).toEqual(spec.objects.slice(0, own.objects.length));
  expect(spec.objects.slice(own.objects.length).map((o) => o.name)).toEqual(['folding_arm', 'hinged_box', 'spring_button']);
  // A name belongs to one object, and a library that is not prepared is named.
  expect(localManifest('nominal', ['objects'])).rejects.toThrow('both hold the object');
  expect(localManifest('nominal', ['missing'])).rejects.toThrow('Prepare the object library missing');
});

test('a scene places objects of both libraries, and its recording replays on both', async () => {
  const task = resolveTask(
    {
      schemaVersion: 1,
      id: 'two-libraries',
      robot: 'rokae-wuji',
      scene: {
        extends: 'workstation',
        objects: [
          { name: 'blue_block', positionM: [0.55, -0.15, tableTopM + 0.05] },
          { name: 'folding_arm', positionM: [0.68, 0.15, tableTopM], joints: { upper: 0.5, fore: 0.3 } },
        ],
      },
      success: { type: 'settle@1' },
      episodes: { seeds: [1] },
    },
    spec
  );
  const episode = openEpisode(world, task, 1, { horizonTicks: 600, capture: true });
  episode.advance(600);
  expect(episode.result()).toMatchObject({ success: true });
  const recorded = JSON.parse(JSON.stringify(episode.recording()));
  expect(recordedManifestPaths(recorded, installation()).libraries).toEqual(
    spec.libraries.map((l) => `libraries/${l.packageSha256}.json`)
  );
  // The replay finds the package and both libraries by their digests.
  const stored = await localReplayManifest(recorded);
  expect(stored.libraries).toEqual(spec.libraries);
  const recording = readRecording(recorded, stored, readTrace),
    replay = replayEpisode(world, recording);
  replay.advance(600);
  expect(compareRecording(recording, replay.recording())).toMatchObject({ matches: true, objectJointError: 0 });
  // The station without the added library does not know the object.
  const input = { ...task, scene: { extends: 'workstation', objects: task.scene.objects } };
  expect(() => resolveTask(input, spec)).not.toThrow();
  expect(() => resolveTask(input, { ...spec, objects: spec.objects.filter((o) => o.name !== 'folding_arm') })).toThrow();
});

test('a part hangs on a part, and a measurement gives the object’s named points in the world', () => {
  world.scene(undefined, ['folding_arm']);
  const at = [0.68, 0.15, tableTopM] as [number, number, number],
    [a, b] = [0.5, 0.3];
  world.reset([{ name: 'folding_arm', positionM: at, joints: { upper: a, fore: b } }]);
  const [arm] = world.measure().objects;
  expect(arm.joints).toEqual([a, b]);
  // The upper part turns on the base 20 mm up, the fore part on the upper 100 mm along it, and the tip lies 80 mm
  // along the fore part, which the two angles turn together.
  const tip = [0.1 * Math.sin(a) + 0.08 * Math.sin(a + b), 0, 0.02 + 0.1 * Math.cos(a) + 0.08 * Math.cos(a + b)];
  expect(arm.sites!.tip.positionM.map((v, k) => v - at[k])).toEqual(tip.map((v) => expect.closeTo(v, 9)));
  expect(arm.sites!.tip.axis).toEqual([expect.closeTo(Math.sin(a + b), 9), expect.closeTo(0, 9), expect.closeTo(Math.cos(a + b), 9)]);
  expect(arm.sites!.foot.positionM.map((v, k) => v - at[k])).toEqual([expect.closeTo(0.05, 9), expect.closeTo(0, 9), expect.closeTo(0, 9)]);
  expect(arm.sites!.foot.axis).toBeUndefined();
});

test('a measurement gives how far each hand stands from an object when read, and the manifest names the hands', () => {
  world.scene(undefined, ['blue_block']);
  const distance = (positionM: [number, number, number]) => {
    world.reset([{ name: 'blue_block', positionM }]);
    const [block] = world.measure().objects;
    // The distance is taken when read and stays out of what a recording copies.
    expect(Object.keys(block)).not.toContain('handDistanceM');
    return block.handDistanceM!;
  };
  // The hands hang over the table at home: a block under the left one is nearer to it, and one far off stands at
  // the cap of 0.5 m.
  const near = distance([0.45, 0.25, tableTopM + 0.05]);
  expect(near.left).toBeLessThan(near.right);
  expect(near.left).toBeLessThan(0.5);
  expect(distance([1.6, 0, tableTopM + 0.05])).toEqual({ left: 0.5, right: 0.5 });
  expect(handOf(spec, spec.hands.left.tips[0])).toEqual({ side: 'left', of: 'tip' });
  expect(handOf(spec, spec.hands.right.palm[0])).toEqual({ side: 'right', of: 'palm' });
  expect(handOf(spec, 'table_top')).toBeUndefined();
});

test('per-object libraries load only the objects a scene requests and verify each digest', async () => {
  const mj = await loadMuJoCo({ print: console.error, printErr: console.error });
  const robot = await Bun.file(resolve(workcellDir, spec.partsFile)).bytes();
  const reads: string[] = [];
  const lazy = await Physics.compose(
    mj,
    spec,
    robot,
    {
      read: async (path) => {
        reads.push(path);
        return Bun.file(resolve(workcellDir, path)).bytes();
      },
      readSync: (path, expected) => {
        reads.push(path);
        const bytes = new Uint8Array(readFileSync(resolve(workcellDir, path)));
        const actual = new Bun.CryptoHasher('sha256').update(bytes).digest('hex');
        if (actual !== expected) throw new Error('Object library checksum mismatch');
        return bytes;
      },
    },
    groundOf()
  );
  try {
    expect(reads).toEqual([]);
    lazy.scene(undefined, ['blue_block']);
    expect(reads).toHaveLength(1);
    expect(reads[0]).toMatch(/\/objects\/blue_block\.bin$/);
    await lazy.ensureObjects(['blue_block', 'folding_arm']);
    expect(reads).toHaveLength(2);
    expect(reads[1]).toMatch(/\/objects\/folding_arm\.bin$/);
    const bad = {
      ...spec,
      libraries: spec.libraries.map((l) =>
        l.objectParts?.spring_button ? { ...l, objectParts: { ...l.objectParts, spring_button: '0'.repeat(64) } } : l
      ),
    };
    const tampered = await Physics.compose(
      mj,
      bad,
      robot,
      { read: (path) => Bun.file(resolve(workcellDir, path)).bytes() },
      groundOf()
    );
    try {
      await expect(tampered.ensureObjects(['spring_button'])).rejects.toThrow('Object library checksum mismatch');
    } finally {
      tampered.close();
    }
  } finally {
    lazy.close();
  }
});
