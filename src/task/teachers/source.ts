import {
  catalogEntry,
  InputError,
  instanceEntry,
  policies,
  teacherStyles,
  type TeacherStyle,
} from '../../sim/contract';
import type { Physics } from '../../physics/mujoco';
import { remotePolicyBrand } from '../../sim/brand';
import { primaryObject, type Goal } from '../../sim/rules';
import type { EpisodeSpec } from '../../sim/spec';
import type { TeacherContext } from '../../ir/context';
import { taskTeachers } from './index';
import type { ActionSource } from '../../sim/controllers/actions';

export type { ActionSource, TeacherContext };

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
