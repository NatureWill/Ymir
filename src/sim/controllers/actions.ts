import { brandLabel } from '../../policy/remote-policy/registry';
import type { Command } from '../contract';
import type { Measurement } from '../measurement';

// What a controller that works in stages reports it is doing.
export type TeacherPhase =
  | 'hold'
  | 'wait'
  | 'approach'
  | 'push'
  | 'retract'
  | 'reach'
  | 'grasp'
  | 'carry'
  | 'place'
  | 'release'
  | 'lift'
  | 'keep'
  | 'play'
  | 'open'
  | 'close'
  | 'strike'
  | 'pour';

// What an episode asks its controller each tick: the joint targets that take effect from this tick, by name, or
// nothing to keep the targets that stand.
export interface ActionSource {
  readonly phase?: TeacherPhase;
  // What a controller that works in named steps has done so far: each step's ticks and how it ended.
  readonly steps?: readonly { name: string; from: number; to?: number; outcome?: string }[];
  next(tick: number, measured: Measurement): Command['targets'] | undefined;
}

export class AppendedActions implements ActionSource {
  private commands: Command[] = [];
  private cursor = 0;
  until = 0;
  // Hold the previous targets until the first publication, or for the entire empty block.
  append(commands: Command[], until: number) {
    if (
      this.cursor !== this.commands.length ||
      (commands.length > 0 && commands[0].tick < this.until) ||
      until <= this.until
    )
      throw new Error('Action block does not continue the current episode');
    this.commands = commands;
    this.cursor = 0;
    this.until = until;
  }
  next(tick: number) {
    if (tick >= this.until) throw new Error(`${brandLabel()} has no action for this tick`);
    const command = this.commands[this.cursor];
    if (command?.tick === tick) {
      this.cursor++;
      return command.targets;
    }
  }
}

// Holds the targets that stand: the start pose, for an episode that issues none.
export const hold: ActionSource = { next: () => undefined };
// Plays back joint targets at their ticks, without feedback: actions a run was given, or the targets a recording
// kept as the drivers admitted them.
export function playback(commands: Command[]): ActionSource {
  let cursor = 0;
  return {
    next(tick) {
      const command = commands[cursor];
      if (command?.tick !== tick) return;
      cursor++;
      return command.targets;
    },
  };
}
