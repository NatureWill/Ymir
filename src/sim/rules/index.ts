import { push } from './push';
import type { Rule, RuleScorer, Scene } from './rule';
import { settle } from './settle';
import { stack } from './stack';

// Success rules by goal type. A new rule adds its module here and its goal to task.schema.json.
export const rules = {
  'settle@1': settle,
  'push@1': push,
  'stack@1': stack,
};
// The rules a program that embeds the simulator adds, by goal type, for the types alone: a program that declares
// its rules here, by merging into this interface, reads their goals in `Goal` and their metrics in a result.
export interface AddedRules {}
type Rules = typeof rules & AddedRules;
type GoalOf<R> = R extends Rule<infer G, string> ? G : never;
type MetricsOf<R> = R extends Rule<unknown, infer M, infer O> ? M | O : never;
// Every goal may set `anytime`: the scorer then keeps the rule's verdict from the first tick it reports
// success. Resolution drops `anytime: false`, so such a task keeps the hash it has without the field.
export type Goal = { [K in keyof Rules]: GoalOf<Rules[K]> }[keyof Rules] & { anytime?: boolean };
export type Metric = { [K in keyof Rules]: MetricsOf<Rules[K]> }[keyof Rules];
// A rule a program that embeds the simulator adds beside these, as a benchmark does to score its tasks by its own
// tests. `goal` is the JSON Schema of the rule's goal, which a task then validates against as it does against the
// goals task.schema.json lists.
export interface AddedGoal {
  type: string;
}
const added = new Map<string, { rule: Rule<never, string>; goal: object }>();
export function addRule<G extends AddedGoal>(type: string, rule: Rule<G, string>, goal: object) {
  if (Object.hasOwn(rules, type) || added.has(type)) throw new Error(`The rule ${type} exists already`);
  added.set(type, { rule: rule as unknown as Rule<never, string>, goal });
}
export const addedGoals = () => [...added.values()].map((a) => a.goal);
export function ruleOf(goal: Pick<Goal, 'type'>): Rule<Goal, Metric> {
  const type: string = goal.type;
  return (added.get(type)?.rule ?? rules[type as keyof typeof rules]) as unknown as Rule<Goal, Metric>;
}
export function startRule(goal: Goal, scene: Scene): RuleScorer<Metric> {
  return ruleOf(goal).start(goal, scene);
}
// The position, among a scene's object names, of the object the goal names first, or the first object's.
export function primaryObject(goal: Goal | undefined, names: string[]) {
  if (!goal) return names.length ? 0 : -1;
  // A goal of an added rule may name neither, and then has no first object.
  const named = goal as { object?: string; objects?: string[] };
  return names.indexOf(named.object ?? named.objects?.[0] ?? '');
}
