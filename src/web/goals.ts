import { workbenchFeatures } from './features';
import { assetOf, isObject, type Workcell } from '../sim/contract';
import type { Result } from '../sim/recording';
import { rules, type Goal } from '../sim/rules';
import { resolveScene, type SceneFile } from '../sim/scene';
import { loadBuiltin } from '../task/task';
import type { Key } from './locale';

// Names and quantities as the workbench writes them, in the current language and workcell. `asset` gives the catalog
// object a scene's object is an instance of, by the object's name in the scene, or nothing for a name it does not
// know: a catalog object under its own name.
export function wording(
  locale: () => Record<Key, string>,
  spec: () => Workcell,
  asset: (name: string) => string | undefined = () => undefined
) {
  // A string names the model policy as `{policy}`, which reads as the label the workbench is configured with.
  const t = (key: Key) => locale()[key].replaceAll('{policy}', workbenchFeatures().policyLabel);
  // The display name of an object: the locale's for its name, or else that of the catalog object it is an instance
  // of, or else the name itself.
  function objectName(name: string): string {
    const key = `object_${name}` as Key;
    if (Object.hasOwn(locale(), key)) return t(key);
    const catalog = asset(name);
    return catalog !== undefined && catalog !== name ? objectName(catalog) : name.replaceAll('_', ' ');
  }
  // The display name of a moving part, and a position of its joint in degrees or millimeters.
  function partName(name: string) {
    const key = `part_${name}` as Key;
    return Object.hasOwn(locale(), key) ? t(key) : name.replaceAll('_', ' ');
  }
  function jointValue(object: string, joint: string, value: number | null = 0) {
    const catalog = asset(object) ?? object,
      kind = spec().objects.find((o) => o.name === catalog)?.joints?.find((j) => j.name === joint)?.kind;
    return kind === 'slide' ? String(Number(((value ?? 0) * 1000).toFixed(1))) + ' mm' : degrees(value) + '°';
  }
  // The range a goal or step gives a joint, in degrees or millimeters.
  function jointRange(object: string, joint: string, { min, max }: Record<string, unknown>) {
    const value = (v: unknown) => jointValue(object, joint, Number(v));
    return min === undefined
      ? t('rangeAtMost').replace('{max}', value(max))
      : max === undefined
        ? t('rangeAtLeast').replace('{min}', value(min))
        : t('rangeBetween').replace('{min}', value(min)).replace('{max}', value(max));
  }
  return {
    t,
    spec,
    objectName,
    partName,
    jointValue,
    jointRange,
    // The same words for the objects of one scene, which names the instances it places.
    within: (objects: readonly { name: string; asset?: string }[]): Words => {
      const assets = new Map(objects.map((o) => [o.name, assetOf(o)]));
      return wording(locale, spec, (name) => assets.get(name) ?? asset(name));
    },
  };
}
export interface Words {
  t(key: Key): string;
  spec(): Workcell;
  objectName(name: string): string;
  partName(name: string): string;
  jointValue(object: string, joint: string, value?: number | null): string;
  jointRange(object: string, joint: string, range: Record<string, unknown>): string;
  within(objects: readonly { name: string; asset?: string }[]): Words;
}
export const degrees = (radians: number | null = 0) => String(Number((((radians ?? 0) * 180) / Math.PI).toFixed(1)));
export const mm = (meters: number | null = 0) => String(Number(((meters ?? 0) * 1000).toFixed(1)));
const count = (list: unknown) => String(Array.isArray(list) ? list.length : 0);

// The goal of a task in the list, which may be an unresolved file: its success fields as written and the
// names of its declared objects that are not markers.
export interface Listed {
  success: Record<string, unknown>;
  names: string[];
  // The object the goal names, or the first declared one.
  object: string;
}
// How the workbench presents one success rule.
export interface Presentation<G> {
  // The goal in a sentence, or in the few words of the task list.
  goal(words: Words, listed: Listed, short: boolean): string;
  // The result card's line of measurements.
  metric(words: Words, goal: G, result: Result): string;
}
type Presentations = { [K in keyof typeof rules]: Presentation<Extract<Goal, { type: K }>> };

// One entry per built-in success rule. A new rule adds its entry here and its strings to both locales.
export const goals: Presentations = {
  'settle@1': {
    goal: ({ t, objectName }, { object }, short) =>
      t(short ? 'goalSettleShort' : 'goalSettle').replace('{object}', objectName(object)),
    metric: ({ t }, _goal, result) => t('fellBy').replace('{mm}', mm(result.fallM)),
  },
  'push@1': {
    goal: ({ t, objectName }, { success, object }, short) =>
      t(short ? 'goalPushShort' : 'goalPush')
        .replace('{object}', objectName(object))
        .replace('{cm}', String(Number((Number(success.minTravelM) * 100).toFixed(2)))),
    metric: ({ t }, goal, result) =>
      t('pushedBy').replace('{mm}', mm(result.pushM)).replace('{goal}', mm(goal.minTravelM)),
  },
  'stack@1': {
    goal({ t, objectName }, { success, names }, short) {
      if (success.ordered === true) {
        const order = Array.isArray(success.objects) ? success.objects : names;
        return t(short ? 'goalStackOrderedShort' : 'goalStackOrdered').replace(
          '{order}',
          order.map((name) => objectName(String(name))).join(' → ')
        );
      }
      const n = Array.isArray(success.objects) ? success.objects.length : names.length;
      return n > 2
        ? t(short ? 'goalStackManyShort' : 'goalStackMany').replace('{n}', String(n))
        : t(short ? 'goalStackShort' : 'goalStack');
    },
    metric({ t }, goal, result) {
      // An ordered stack reports how many levels from the bottom follow its order.
      if (goal.ordered)
        return t('orderedLevels')
          .replace('{n}', String(result.orderedLevels ?? 0))
          .replace('{total}', String(goal.objects.length));
      return t(goal.objects.length > 2 ? 'stackOffsetMany' : 'stackOffset').replace('{mm}', mm(result.stackOffsetM));
    },
  },
};
// How the workbench presents a rule that a program added, which adds the rule's strings to both locales with
// `addStrings`. Without one, the workbench names the rule's type and shows no measurements.
const added = new Map<string, Presentation<Goal>>();
export function addPresentation<G>(type: string, presentation: Presentation<G>) {
  if (Object.hasOwn(goals, type) || added.has(type)) throw new Error(`The rule ${type} is presented already`);
  added.set(type, presentation as unknown as Presentation<Goal>);
}
function presentationOf(type: string) {
  return Object.hasOwn(goals, type) ? (goals[type as keyof typeof goals] as Presentation<Goal>) : added.get(type);
}
// The objects of a task's scene as its file states it, each with its name and the catalog object it is an instance
// of: the scene itself, or one of the repository's.
function sceneObjects(scene: unknown) {
  try {
    const found = typeof scene === 'string' ? loadBuiltin(scene) : isObject(scene) ? { scene: scene as SceneFile, load: loadBuiltin } : undefined;
    return found
      ? resolveScene(found.scene, found.load).objects.map((o) => ({
          name: String(o.name),
          ...(typeof o.asset === 'string' && { asset: o.asset }),
        }))
      : [];
  } catch {
    return [];
  }
}
// Tasks in the list may be unresolved files, so the goal falls back to the scene's objects.
export function goalText(words: Words, input: unknown, short: boolean) {
  if (!isObject(input) || !isObject(input.success)) return words.t('noGoal');
  const success: Record<string, unknown> = input.success,
    objects = sceneObjects(input.scene),
    names = objects
      .filter((object) => !words.spec().objects.find((o) => o.name === assetOf(object))?.marker)
      .map((object) => object.name);
  const type = String(success.type),
    presentation = presentationOf(type);
  if (!presentation) return type;
  const object = typeof success.object === 'string' ? success.object : (names[0] ?? '');
  // An instance the locale does not name reads as its catalog object.
  return presentation.goal(words.within(objects), { success, names, object }, short);
}
export function resultMetric(words: Words, goal: Goal, result: Result) {
  return presentationOf(goal.type)?.metric(words, goal, result) ?? '';
}

