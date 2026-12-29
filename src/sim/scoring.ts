import { catalogEntry, instanceEntry, type Workcell } from './contract';
import type { Measurement } from './measurement';
import { startRule, type Goal, type Metric } from './rules';
import type { RuleScorer, Scene, Verdict } from './rules/rule';
import type { EpisodeSpec } from './spec';

// The task's success rule, with the robot contacts and final poses every result reports. An anytime goal
// also reports successTick, the first tick at which the rule reported success, or null if it never did.
export type Outcome = {
  success: boolean;
  reason: string;
  successTick?: number | null;
  firstRobotTick: number | null;
  robotGeoms: string[];
  finalObjectPoses: number[][];
} & { [K in Metric]?: number | null };
// The scene a rule scores: the top of the work surface, and each object with the catalog entry of its asset, under
// the object's own name, and where it starts.
export function sceneOf({ scene }: EpisodeSpec, spec: Workcell): Scene {
  return {
    spec,
    tableTopM: scene.ground.surfaces[0].topM,
    objects: scene.objects.map((object) => ({
      name: object.name,
      catalog: instanceEntry(catalogEntry(spec, object)!, object),
      initial: object.positionM,
    })),
  };
}
export class Scorer {
  firstRobotTick: number | null = null;
  readonly links = new Set<string>();
  private readonly rule: RuleScorer<Metric>;
  private readonly anytime: boolean;
  // An anytime goal's verdict from the first tick at which the rule reported success.
  private decided?: Verdict<Metric> & { tick: number };
  constructor(goal: Goal, scene: Scene) {
    this.rule = startRule(goal, scene);
    this.anytime = goal.anytime === true;
  }
  // Whether an anytime goal has succeeded, which no later tick undoes.
  get succeeded() {
    return this.decided !== undefined;
  }
  observe(tick: number, m: Measurement) {
    const robot = m.objects.flatMap((o) => o.robot);
    if (robot.length && this.firstRobotTick === null) this.firstRobotTick = tick;
    robot.forEach((name) => this.links.add(name));
    this.rule.observe(tick, m);
    if (this.anytime && !this.decided) {
      const verdict = this.rule.summary(m);
      if (verdict.success) this.decided = { ...verdict, tick };
    }
  }
  summary(m: Measurement): Outcome {
    const { success, reason, metrics } = this.decided ?? this.rule.summary(m);
    return {
      success,
      reason,
      ...metrics,
      ...(this.anytime && { successTick: this.decided?.tick ?? null }),
      firstRobotTick: this.firstRobotTick,
      robotGeoms: [...this.links].sort(),
      finalObjectPoses: m.objects.map((o) => [...o.pose]),
    };
  }
}
