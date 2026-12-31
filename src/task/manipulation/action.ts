import type { DigitRole, ExecutionReceipt } from '../../ir/schema';
import type {
  ApproachMode,
  Digit,
  GripForce,
  GripMode,
  SpeedProfile,
  StopReason,
  TeleopSide,
  TeleopTargetSide,
} from '../../ir/intent';
import type { Vec3 } from '../../sim/contract';
import type { Axes } from '../../robot/limb';

// The vocabulary of an intent and its readers live with the IR, which lowers them. They are stated again here
// beside the state the manipulation runtime reports of its operations and its hands.
export * from '../../ir/intent';

// What an operation has come to across the limbs that take part in it.
export interface OperationStatus {
  id: number;
  side: TeleopTargetSide;
  phase: 'pending' | 'running' | 'settling' | 'stopping' | 'finished' | 'rejected';
  reason?: string;
  startTick?: number;
  endTick?: number;
  limited: string[];
  supportSatisfied?: boolean;
  contactDigit?: string;
  progress: Partial<Record<TeleopSide, { deltaM: Vec3; remainingM: number; remainingDeg: number; fingerErrorDeg?: number }>>;
}

export interface TeleopHandState {
  side: TeleopSide;
  active: boolean;
  mode: GripMode;
  force: GripForce;
  approach: ApproachMode;
  profile: SpeedProfile;
  closure: number;
  apertureM: number;
  digitRoles: [DigitRole, DigitRole, DigitRole, DigitRole, DigitRole];
  actual: Vec3;
  reference: Vec3;
  measured: Vec3;
  measuredAxes: Axes;
  operation?: OperationStatus;
  target: Vec3;
  axes: Axes;
  yawDeg: number;
  pitchDeg: number;
  rollDeg: number;
  reachable: boolean;
  errorM: number;
  lagM: number;
  contact: boolean;
  // Per-digit contact in DIGITS order: thumb, index, middle, ring, pinky.
  digitsContact: [boolean, boolean, boolean, boolean, boolean];
  freshContacts: Digit[];
  measuredFingersDeg: number[];
  // True when opposed grasp contact is achieved (thumb + opposing finger, or 2+ hook/cup fingers).
  held: boolean;
  moving: boolean;
  stopReason: StopReason;
  stopDetail?: string;
}
export interface TeleopState {
  latest?: OperationStatus;
  execution?: ExecutionReceipt;
  left: TeleopHandState;
  right: TeleopHandState;
}
