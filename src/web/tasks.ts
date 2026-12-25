import { examples } from '../../examples';
import type { Key } from './locale';

// A task file as written: the workbench reads its id and robot, and resolves the rest when it opens the task.
type TaskFile = { id: string; robot: string; [field: string]: unknown };
// The tasks the workbench lists, each under its title's locale key: the repository's examples that have a title, then
// those a program adds. The list shows the tasks of the loaded station's robot and chooses each by its task id.
export const listed: { task: TaskFile; title: Key }[] = examples.flatMap(({ task, title }) =>
  title ? [{ task, title }] : []
);
// Lists a task of a program that embeds the workbench. Its scene is one of the repository's by name, or written out.
export function addTask(task: TaskFile, title: Key) {
  if (listed.some((e) => e.task.id === task.id && e.task.robot === task.robot))
    throw new Error(`The task ${task.id} is listed already`);
  listed.push({ task, title });
}
