import type { EpisodeHost } from '../policy/natura-1/run';
import type { Command, TeacherStyle, Vec3 } from '../sim/contract';
import type { EndAfterSuccessOptions } from '../sim/episode';
import type { Natura1Trace, Recording } from '../sim/recording';
import type { ManipulationIR } from '../ir/schema';
import type { ManipulationIntent } from '../task/teleop';
import type { CompiledPreviewReply, Frame, Session } from './protocol';
import type { KeySounds } from './sound';
import type { ViewMode, WorkcellView } from './view';

// The page publishes this on window.ymir once the workbench is ready. The CLI drives it through Chromium.
export interface WorkbenchAPI {
  // Without a policy the robot plays the joint actions, or holds still.
  load: (
    input: unknown,
    seed?: number,
    policy?: 'teacher' | 'natura-1' | 'teleop',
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
  recording: (trace?: Natura1Trace, options?: { partial?: boolean; asActions?: boolean }) => Promise<Recording>;
  orbitCapture: WorkcellView['orbitCapture'];
  renderPosesPng: WorkcellView['renderPosesPng'];
  // Dresses the orbit view in the decorative housing, which is off when the page opens. It resolves once the housing
  // has loaded, so a capture taken after it shows it.
  housing: (on: boolean) => Promise<void>;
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
