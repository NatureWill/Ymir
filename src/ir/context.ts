import type { TeacherStyle, Vec3, Workcell } from '../sim/contract';
import type { Physics } from '../physics/mujoco';
import type { LimbPose } from '../sim/measurement';
import type { Goal } from '../sim/rules';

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
