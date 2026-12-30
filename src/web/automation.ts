import type { EpisodeHost } from '../policy/remote-policy/run';
import type { Command, TeacherStyle, Vec3 } from '../sim/contract';
import type { EndAfterSuccessOptions } from '../sim/episode';
import type { RemotePolicyTrace, Recording } from '../sim/recording';
import type { ManipulationIR } from '../ir/schema';
import type { ManipulationIntent } from '../task/teleop';
import type { CompiledPreviewReply, Frame, Session } from './protocol';
import type { KeySounds } from './sound';
import type { ViewMode, WorkcellView } from './view';

// The page publishes this on window.ymir once the workbench is ready. The CLI drives it through Chromium.
export interface WorkbenchAPI {
  // Without a policy the robot plays the joint actions, or holds still. The remote policy goes by any id its brand
  // accepts.
  load: (
    input: unknown,
    seed?: number,
    policy?: 'teacher' | 'teleop' | (string & {}),
    horizonTicks?: number,
    actions?: { commands: Command[] },
    teacherStyle?: TeacherStyle,
    endAfterSuccess?: EndAfterSuccessOptions,
  ) => Promise<Session>;
  teleop: (action: ManipulationIntent) => Promise<Frame>;
  compileIR: (program: ManipulationIR) => Promise<CompiledPreviewReply>;
  execIR: (program: ManipulationIR) => Promise<Frame>;
  readonly physicsHz: number;
  step: (ticks: number) => Promise<Frame['sample']>;
  state: () => Frame;
  host: EpisodeHost;
  recording: (trace?: RemotePolicyTrace, options?: { partial?: boolean; asActions?: boolean }) => Promise<Recording>;
  orbitCapture: WorkcellView['orbitCapture'];
  renderPosesPng: WorkcellView['renderPosesPng'];
  capture: (
    mode: ViewMode,
    pose?: { eye: Vec3; lookAt: Vec3 },
  ) => ReturnType<WorkcellView['capture']> & { tick: number };
  // The key sounds of the page: whether they are muted, the audio output's state, the notes started so far and the
  // output level now.
  sound: () => ReturnType<KeySounds['state']>;
}
declare global {
  interface Window {
    ymir?: WorkbenchAPI;
  }
}
