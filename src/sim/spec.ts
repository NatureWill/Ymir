import { checkedHorizon, InputError, isObject, seamJoints, type Placement, type Workcell } from './contract';
import { readGround, type SceneGround } from './scene';

// One episode as it is run: every value settled, with nothing left to sample, default or look up. An episode reads
// this and nothing of the task it came from.
export interface EpisodeSpec {
  // What the result names the episode by. An episode does not read them otherwise.
  task: string;
  seed: number;
  horizonTicks: number;
  // The instruction a policy receives.
  prompt?: string;
  scene: {
    // The fixed part of the scene: its work surface and fixtures.
    ground: SceneGround;
    // The objects in the order every per-object list follows, each where it starts.
    objects: Placement[];
  };
}

const finite = (v: unknown, count: number): v is number[] =>
  Array.isArray(v) && v.length === count && v.every(Number.isFinite);
// A spec as a recording carries it, checked against the workcell it ran on.
export function readSpec(value: unknown, workcell: Workcell): EpisodeSpec {
  const spec = value as EpisodeSpec,
    scene = spec?.scene,
    fail = (field: string, message: string) => new InputError('/spec' + field, message);
  if (!isObject(value) || typeof spec.task !== 'string' || !Number.isSafeInteger(spec.seed) || spec.seed < 0)
    throw fail('', 'Expected the episode a recording ran');
  checkedHorizon(spec.horizonTicks);
  if (spec.prompt !== undefined && typeof spec.prompt !== 'string') throw fail('/prompt', 'Expected text');
  if (!isObject(scene) || !Array.isArray(scene.objects)) throw fail('/scene', 'Expected a scene');
  readGround(scene.ground, '/spec/scene/ground');
  scene.objects.forEach((object, i) => {
    const entry = workcell.objects.find((o) => o.name === object?.name);
    if (
      !entry ||
      scene.objects.findIndex((o) => o.name === object.name) !== i ||
      !finite(object.positionM, 3) ||
      !(object.yawRad === undefined || Number.isFinite(object.yawRad)) ||
      !(object.rollRad === undefined || Number.isFinite(object.rollRad)) ||
      !(object.pitchRad === undefined || Number.isFinite(object.pitchRad)) ||
      !Object.entries(object.joints ?? {}).every(([name, position]) => {
        const range = entry.joints?.find((j) => j.name === name)?.range;
        return (
          range !== undefined &&
          position >= range[0] &&
          position <= range[1] &&
          (position === 0 || !seamJoints(entry).includes(name))
        );
      })
    )
      throw fail(`/scene/objects/${i}`, 'Expected an object of the workcell, once, at a pose');
  });
  return spec;
}
