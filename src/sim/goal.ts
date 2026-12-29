import { Ajv, type ValidateFunction } from 'ajv';
import { catalogEntry, InputError, instanceEntry, type Workcell } from './contract';
import { addedGoals, ruleOf, type Goal } from './rules';
import taskSchema from './task.schema.json';

// The goals a task may state: those of the built-in rules and of the rules added beside them.
export const goalSchemas = () => ({ oneOf: [...taskSchema.properties.success.oneOf, ...addedGoals()] });
let compiled: { goals: number; goal: ValidateFunction } | undefined;
// The first problem of a goal against the schemas of the rules, or nothing.
export function validGoal(value: unknown) {
  const success = goalSchemas();
  if (compiled?.goals !== success.oneOf.length)
    compiled = {
      goals: success.oneOf.length,
      goal: new Ajv({ allErrors: false }).compile({ definitions: taskSchema.definitions, ...success }),
    };
  return compiled.goal(value) ? undefined : compiled.goal.errors![0];
}
// The objects of a scene as a goal is checked against them: their names, or the objects themselves, of which those
// that are instances of a catalog object name it as their asset.
export type GoalObjects = (string | { name: string; asset?: string; color?: string })[];
// A goal with its rule's defaults and the objects it scores, checked by its rule against the scene's objects.
// `objects` gives the scene's objects in order. The rule reads each one's catalog entry under the object's own name.
export function resolveGoal(value: Goal, objects: GoalObjects, workcell: Workcell, at = '/success'): Goal {
  const declared = objects.map((object) => {
      const ref = typeof object === 'string' ? { name: object } : object;
      return instanceEntry(catalogEntry(workcell, ref)!, ref);
    }),
    // A goal scores the objects and names a fixed marker only as its target.
    names = declared.filter((entry) => !entry.marker).map((entry) => entry.name);
  const rule = ruleOf(value),
    goal = { ...value } as Record<string, unknown>;
  for (const [key, fallback] of Object.entries(rule.defaults ?? {})) goal[key] ??= fallback;
  if (goal.anytime === false) delete goal.anytime;
  if (rule.names === 'object') {
    goal.object ??= names[0];
    if (!names.includes(goal.object as string)) throw new InputError(`${at}/object`, 'Name an object the scene places');
  } else {
    const field = goal.objects ? `${at}/objects` : '/scene/objects',
      list = (goal.objects ??= names) as string[];
    if (list.some((name, i) => !names.includes(name) || list.indexOf(name) !== i))
      throw new InputError(field, 'Name distinct objects the scene places');
    if (list.length < (rule.minObjects ?? 1))
      throw new InputError(field, `This goal needs at least ${rule.minObjects} objects`);
  }
  const problem = rule.check?.(goal as unknown as Goal, declared);
  if (problem) throw new InputError(problem[0].replace('/success', at), problem[1]);
  return goal as unknown as Goal;
}
// A success rule given alone, as a run gives it beside a scene or a recording keeps it.
export function readGoal(value: unknown, objects: GoalObjects, workcell: Workcell, at = '/success'): Goal {
  const error = validGoal(value);
  if (error) throw new InputError(at + error.instancePath, error.message || 'Invalid goal');
  return resolveGoal(value as Goal, objects, workcell, at);
}
