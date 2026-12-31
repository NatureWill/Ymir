import type { TeacherContext } from '../../ir/context';
import type { ActionSource } from '../../sim/controllers/actions';

export { fingertips } from './fingertips';

// The teachers by the id of the task each performs. A program that embeds the simulator adds its tasks' teachers
// here, and the example tasks add theirs.
export const taskTeachers = new Map<string, (context: TeacherContext) => ActionSource>();
export function addTaskTeacher(task: string, create: (context: TeacherContext) => ActionSource) {
  if (taskTeachers.has(task)) throw new Error(`The task ${task} has a teacher already`);
  taskTeachers.set(task, create);
}
