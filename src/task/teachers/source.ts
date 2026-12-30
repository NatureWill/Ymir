import {
  catalogEntry,
  InputError,
  instanceEntry,
  policies,
  teacherStyles,
  type TeacherStyle,
  type Vec3,
  type Workcell,
} from '../../sim/contract';
import type { Physics } from '../../physics/mujoco';
import { remotePolicyBrand } from '../../policy/remote-policy/registry';
import type { LimbPose } from '../../sim/measurement';
import { primaryObject, type Goal } from '../../sim/rules';
import type { EpisodeSpec } from '../../sim/spec';
import { taskTeachers } from './index';
import type { ActionSource } from '../../sim/controllers/actions';

export type { ActionSource };

// What a local teacher reads to plan an episode: the world and its manifest, the scene's objects by name with where
// each starts, the object its goal names first, and the teacher's decision rate.
export interface TeacherContext {
  // The goal of the episode: the task's success rule as this seed states it.
  readonly goal: Goal;
  readonly world: Physics;
  readonly spec: Workcell;
  readonly names: string[];
  readonly primary: number;
  readonly initial: Vec3[];
  readonly decisionHz: number;
  // The top of the work surface.
  readonly tableTopM: number;
  // How the teacher moves the robot, `baseline` unless given.
  readonly teacherStyle?: TeacherStyle;
  // What of the episode the human style draws its variation and its pace from.
  readonly seed: number;
  readonly task: string;
  readonly horizonTicks: number;
  // The forward kinematics of one hand's wrist and the named bodies of the hand, over its arm and hand joints.
  limbOf(bodies: string[]): (side: 'left' | 'right') => (q: number[]) => LimbPose;
  // A hand that reads where its thumb, index and middle fingertips stand.
  pinching(side: 'left' | 'right'): (q: number[]) => LimbPose;
  // The position of an object among the scene's, and the manifest entry of its catalog object under its own name.
  slotOf(name: string): number;
  entryOf(name: string): Workcell['objects'][number];
}
// Whether a task has a teacher.
export const teaches = (task: string) => taskTeachers.has(task);
// The style a run asks for: the one it names, or else the one YMIR_TEACHER_STYLE holds, where an empty value counts as
// none.
export function readTeacherStyle(option: string | undefined, environment: string | undefined): TeacherStyle {
  const named = option ?? (environment || 'baseline');
  const style = teacherStyles.find((s) => s === named);
  if (!style)
    throw new InputError(
      '/teacher-style',
      `Choose ${teacherStyles.join(' or ')}${option === undefined ? `. YMIR_TEACHER_STYLE is ${environment}` : ''}`
    );
  return style;
}
// The controller of the episode's task's teacher. A task without a teacher is refused.
export function teacherFor(goal: Goal, world: Physics, episode: EpisodeSpec, teacherStyle: TeacherStyle = 'baseline'): ActionSource {
  const own = taskTeachers.get(episode.task);
  if (!own) throw new InputError('/policy', `This task has no teacher. Hold still, play actions or choose ${remotePolicyBrand().id}`);
  const names = episode.scene.objects.map((o) => o.name);
  // A grasping teacher steers the wrist and reads where a few bodies of the hand stand.
  const limbOf = (bodies: string[]) => (side: 'left' | 'right') => {
    const hand = side === 'left' ? 'l_' : 'r_';
    return world.limb(
      ['wrist', ...bodies].map((body) => hand + body),
      world.spec.joints.filter((j) => j.name.startsWith(j.kind === 'arm' ? side : hand)).map((j) => j.name),
      7
    );
  };
  const context: TeacherContext = {
    goal,
    world,
    spec: world.spec,
    names,
    primary: primaryObject(goal, names),
    initial: episode.scene.objects.map((o) => o.positionM),
    decisionHz: policies.teacher.decisionHz,
    tableTopM: episode.scene.ground.surfaces[0].topM,
    teacherStyle,
    seed: episode.seed,
    task: episode.task,
    horizonTicks: episode.horizonTicks,
    limbOf,
    pinching: limbOf(['thumb_tip', 'index_finger_tip', 'middle_finger_tip']),
    slotOf: (name) => names.indexOf(name),
    entryOf: (name) => {
      const object = episode.scene.objects[names.indexOf(name)];
      return instanceEntry(catalogEntry(world.spec, object)!, object);
    },
  };
  return own(context);
}
