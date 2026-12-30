import type { Backend } from '../physics/backend';
import type { Command, PolicyProfile, TeacherStyle, Vec3, Workcell } from '../sim/contract';
import type { CompiledModePreview } from '../ir/compiler';
import type { Diagnostic, ManipulationIR } from '../ir/schema';
import type { EndAfterSuccessOptions } from '../sim/episode';
import type { Goal } from '../sim/rules';
import type { Task } from '../task/task';
import type {
  Digit,
  DigitRole,
  GripForce,
  GripMode,
  ManipulationIntent,
  MotionFrame,
  TeleopController,
  TeleopSide,
  TeleopState,
} from '../task/teleop';
import type { TeacherPhase } from '../task/teachers/teacher';
import type { compareRecording, RemotePolicyTrace, Recording, Result, Sample } from '../sim/recording';

import type { Geometry } from '../render/geometry';
export type { Finish, Geometry, Shape, Skin, Surface, Texture } from '../render/geometry';

// The shapes of a scene's environment and objects, which change with the scene.
export interface SceneGeometry extends Geometry {
  // The top of the scene's work surface, which the view frames.
  tableTopM: number;
  // The catalog names of the scene's objects, in model order.
  objects: string[];
}
// Drawn geometry of one catalog object at its rest pose, used to render 3D asset catalog thumbnails.
export interface ObjectPreview extends Geometry {
  name: string;
  poses: Float64Array<ArrayBuffer>;
}
export interface Frame {
  sample: Sample;
  poses: Float64Array<ArrayBuffer>;
  head: Float64Array<ArrayBuffer>;
  // Left and right arm link7 world poses (2 × 12 doubles: pos + row-major 3×3) for calibrated wrist cameras.
  wrists?: Float64Array<ArrayBuffer>;
  // Left and right arm link5 world poses (2 × 12 doubles) for wrist camera forearm anti-clipping guard.
  armLink5?: Float64Array<ArrayBuffer>;
  // The policy's joint command, and the poses the shapes with a joint would have at that command.
  command: number[];
  commandPoses: Float64Array<ArrayBuffer>;
  // One row per sample tick and four values per row: left arm, left hand, right arm and right hand.
  // Each is the largest gap between command and measured angle in that group, NaN until simulated.
  activity: Float32Array<ArrayBuffer>;
  // Contacts of the object the success rule names first.
  table: boolean;
  robot: string[];
  playing: boolean;
  done: boolean;
  result: Result;
  phase?: TeacherPhase;
  teleop?: TeleopState;
  comparison?: ReturnType<typeof compareRecording>;
}
export type WorkspaceMode = 'evaluation' | 'teleop' | 'agent' | 'replay';
export interface Session {
  horizonTicks: number;
  endAfterSuccess?: EndAfterSuccessOptions;
  unlimited?: boolean;
  model?: string;
  // The task run, or the task a replayed recording amounts to.
  task: Task;
  seed: number;
  // The instruction and the success rule of this seed's episode.
  prompt?: string;
  goal?: Goal;
  // The joint targets a run without a policy plays, which Script debug edits.
  actions?: Command[];
  replay: boolean;
  policy: PolicyProfile;
  // The engine a recording names when it ran on another engine. The workbench then plays its samples back.
  physics?: Backend;
  // Ticks at which a recorded model policy run started its entry move and each action block.
  marks?: number[];
}
export type HandPreview = Omit<ReturnType<TeleopController['preview']>, 'command'> & {
  poses: Float64Array<ArrayBuffer>;
};
export interface CompiledPreviewReply {
  ok: boolean;
  sides: TeleopSide[];
  estimatedDurationS: number;
  diagnostics: Diagnostic[];
  resolvedCenters: Record<string, Vec3>;
  previewHands: Partial<Record<TeleopSide, CompiledModePreview>>;
  poses: Float64Array<ArrayBuffer>;
}
export interface LiveStreamCommand {
  side: 'left' | 'right' | 'coop';
  frame?: MotionFrame;
  velocityMps?: Vec3;
  turnRateDegS?: { bend?: number; sway?: number; twist?: number };
  apertureM?: number;
  synergy?: GripMode;
  force?: GripForce;
  digitRole?: { digit: Digit; role: DigitRole };
}
export type Request =
  | { type: 'init'; station?: string; gloveGrip?: string }
  | {
      type: 'load' | 'validateLoad';
      input: unknown;
      seed?: number;
      // Without a policy the robot plays `actions`, or holds still.
      policy?: 'teacher' | 'remote-policy' | 'teleop';
      teacherStyle?: TeacherStyle;
      workspace?: WorkspaceMode;
      actions?: Command[];
      horizonTicks?: number;
      endAfterSuccess?: EndAfterSuccessOptions;
      unlimited?: boolean;
    }
  | { type: 'workspace'; mode: WorkspaceMode }
  | { type: 'reset' | 'play' | 'pause' }
  | { type: 'record'; trace?: RemotePolicyTrace; partial?: boolean; asActions?: boolean }
  | { type: 'append'; commands: Command[]; until: number }
  | { type: 'step'; ticks: number }
  | { type: 'target'; command: Command }
  | { type: 'previewTeleop'; action: ManipulationIntent }
  | { type: 'teleop'; action: ManipulationIntent; jog?: boolean }
  | { type: 'compileIR'; program: ManipulationIR; camera?: number[] }
  | { type: 'execIR'; program: ManipulationIR; camera?: number[] }
  | { type: 'streamLive'; command: LiveStreamCommand }
  | { type: 'previewObjects'; names: string[] };
export type Reply =
  | { type: 'preview'; hand: HandPreview }
  | { type: 'compiled'; result: CompiledPreviewReply }
  | { type: 'objectPreviews'; previews: ObjectPreview[] }
  | { type: 'ready'; spec: Workcell; geometry: Geometry }
  // `scene` comes with the first session in a scene, and the frame's poses list its shapes after the others.
  | { type: 'session'; session: Session; spec: Workcell; frame: Frame; scene?: SceneGeometry; workspace?: WorkspaceMode }
  | { type: 'frame'; frame: Frame }
  | { type: 'record'; recording: Recording }
  | { type: 'empty' | 'validated' }
  // First-load download progress in bytes on the wire. The total is 0 until every response has a length.
  | { type: 'progress'; loaded: number; total: number }
  | { type: 'error'; message: string };
export interface Envelope {
  id: number;
  reply: Reply;
}
