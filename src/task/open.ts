import { InputError, isRemotePolicy, policies, type PolicyProfile, type RemotePolicy } from '../sim/contract';
import { AppendedActions, hold, playback } from '../sim/controllers/actions';
import { teacherFor } from './teachers/source';
import { TeleopController, type TeleopProgram } from './teleop';
import { Episode, type EndAfterSuccessOptions } from '../sim/episode';
import type { Dynamics } from '../physics/backend';
import type { GloveGrip } from '../physics/glove-grip';
import type { Physics } from '../physics/mujoco';
import { traceOf, type Recording } from '../sim/recording';
import { Scorer, sceneOf } from '../sim/scoring';
import type { EpisodeSpec } from '../sim/spec';
import { goalOf, instantiate, type Actions, type Task } from './task';

export interface OpenOptions {
  endAfterSuccess?: EndAfterSuccessOptions;
  // What controls the robot: the task's teacher, a remote policy session, or interactive/scripted teleoperation.
  // Without it the episode plays the actions it is given, or holds still.
  policy?: Extract<PolicyProfile, { id: 'teacher' | 'teleop' }> | RemotePolicy;
  actions?: Actions;
  // Scripted atomic teleoperation program, or a callback receiving the live TeleopController.
  teleop?: TeleopProgram;
  // The run's time limit in ticks, in place of the horizon the task suggests.
  horizonTicks?: number;
  capture?: boolean;
  // Run without stopping at horizonTicks (for free-sandbox teleoperation).
  unlimited?: boolean;
  dynamics?: Dynamics;
  gloveGrip?: GloveGrip;
}
// The episode of one seed of a task under what a run chose: its controller, and the task's rule as its judge.
export function openEpisode(world: Physics, task: Task, seed: number, options: OpenOptions = {}) {
  const { policy, actions, teleop, capture, unlimited, dynamics, gloveGrip } = options,
    goal = goalOf(task, seed),
    spec = instantiate(task, seed, options.horizonTicks);
  if ((policy && actions) || (teleop && actions) || (teleop && policy && policy.id !== 'teleop'))
    throw new InputError('/policy', 'Choose one control source: a policy, actions, or teleop');
  if (policy?.id === 'teacher' && !goal) throw new InputError('/policy', 'The teacher performs a success rule. Give the run one');
  const resolvedPolicy: PolicyProfile = teleop ? policies.teleop : (policy ?? (actions ? policies.actions : policies.hold));
  return new Episode(world, spec, {
    policy: resolvedPolicy,
    controller: (world) =>
      isRemotePolicy(resolvedPolicy)
        ? new AppendedActions()
        : resolvedPolicy.id === 'teleop'
          ? new TeleopController(world, spec.scene.ground.surfaces[0].topM, teleop)
          : resolvedPolicy.id === 'teacher'
            ? teacherFor(goal!, world, spec, 'style' in resolvedPolicy ? 'human' : 'baseline')
            : actions
              ? playback(actions.commands)
              : hold,
    ...judged(world, spec, goal),
    capture,
    unlimited,
    endAfterSuccess: options.endAfterSuccess,
    dynamics,
    gloveGrip,
  });
}
// The episode a recording ran, driven again by the targets it kept, under its own policy's name.
export function replayEpisode(world: Physics, source: Recording, options: Pick<OpenOptions, 'dynamics'> = {}) {
  return new Episode(world, source.spec, {
    policy: source.policy,
    controller: () => playback(source.issued),
    ...judged(world, source.spec, source.goal),
    capture: true,
    trace: traceOf(source),
    dynamics: options.dynamics,
    gloveGrip: source.gloveGrip,
  });
}
const judged = (world: Physics, spec: EpisodeSpec, goal: Task['success']) =>
  goal && { goal, judge: () => new Scorer(goal, sceneOf(spec, world.spec)) };
