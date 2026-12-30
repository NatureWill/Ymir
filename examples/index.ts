import type { Key } from '../src/web/locale';
import { addTaskTeacher } from '../src/task/teachers';
import type { ActionSource, TeacherContext } from '../src/task/teachers/source';
import { stackTeacher } from '../src/task/teachers/stack-teacher';
import { pushTeacher, settleTeacher } from '../src/task/teachers/teacher';
import drop from './drop.json';
import push from './push.json';
import remotePolicyPush from './remote-policy-push.json';
import stack from './stack.json';
import stackThree from './stack-three.json';
import stackOrdered from './stack-ordered.json';

// The built-in examples in the order the CLI lists them, each with its teacher. The workbench lists those with a
// title that run on the loaded station's workcell, under the title's locale key, and chooses each by its task id. The
// drop and the push have no title: they stay examples of the CLI and fixtures of the tests. The imports stay static
// for the web bundle.
export const examples: {
  path: string;
  task: { id: string; robot: string };
  title?: Key;
  teacher: (context: TeacherContext) => ActionSource;
}[] = [
  { path: 'examples/drop.json', task: drop, teacher: settleTeacher },
  { path: 'examples/push.json', task: push, teacher: pushTeacher },
  { path: 'examples/remote-policy-push.json', task: remotePolicyPush, teacher: pushTeacher },
  { path: 'examples/stack.json', task: stack, title: 'stack', teacher: stackTeacher },
  { path: 'examples/stack-three.json', task: stackThree, title: 'stackThree', teacher: stackTeacher },
  { path: 'examples/stack-ordered.json', task: stackOrdered, title: 'stackOrdered', teacher: stackTeacher },
];
for (const { task, teacher } of examples) addTaskTeacher(task.id, teacher);
