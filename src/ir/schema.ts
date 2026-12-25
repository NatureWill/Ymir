import { Type, type Static } from '@sinclair/typebox';
import { Value } from '@sinclair/typebox/value';
import { InputError, isObject, type Vec3 } from '../sim/contract';
import {
  approachModes,
  digits,
  gripForces,
  gripModes,
  motionFrames,
  speedProfiles,
  type Digit,
  type TeleopSide,
} from '../task/manipulation/action';

const SideSchema = Type.Union([Type.Literal('left'), Type.Literal('right')]);
const ArmSideSchema = Type.Union([Type.Literal('left'), Type.Literal('right'), Type.Literal('coop')]);
const DigitSchema = Type.Union(digits.map((d) => Type.Literal(d)));
const DigitListSchema = Type.Array(DigitSchema, { minItems: 1, maxItems: 5, uniqueItems: true });
const Vec3Schema = Type.Tuple([Type.Number(), Type.Number(), Type.Number()]);
const PixelSchema = Type.Tuple([
  Type.Number({ minimum: 0, maximum: 1000 }),
  Type.Number({ minimum: 0, maximum: 1000 }),
]);

export const digitRoles = ['support', 'active', 'probe', 'tuck'] as const;
export type DigitRole = (typeof digitRoles)[number];
const DigitRoleSchema = Type.Union(digitRoles.map((r) => Type.Literal(r)));

export const frameRefs = [...motionFrames, 'anchor'] as const;
export type FrameRef = (typeof frameRefs)[number];
const FrameRefSchema = Type.Union(frameRefs.map((f) => Type.Literal(f)));

const ApproachSchema = Type.Union(approachModes.map((m) => Type.Literal(m)));
const SpeedProfileSchema = Type.Union(speedProfiles.map((p) => Type.Literal(p)));
const GripModeSchema = Type.Union(gripModes.map((m) => Type.Literal(m)));
const GripForceSchema = Type.Union(gripForces.map((f) => Type.Literal(f)));

export const namedDirections = ['down', 'up', 'forward', 'back', 'inward', 'outward'] as const;
export type NamedDirection = (typeof namedDirections)[number];
export const DirRefSchema = Type.Union([
  ...namedDirections.map((d) => Type.Literal(d)),
  Vec3Schema,
]);
export type DirRef = Static<typeof DirRefSchema>;

export const ComplianceAxisSchema = Type.Union([Type.Literal('x'), Type.Literal('y'), Type.Literal('z')]);
export type ComplianceAxis = Static<typeof ComplianceAxisSchema>;
export const ArmComplianceSchema = Type.Object(
  {
    frame: Type.Optional(FrameRefSchema),
    axes: Type.Array(ComplianceAxisSchema, { minItems: 1, maxItems: 3, uniqueItems: true }),
    gain: Type.Optional(Type.Number({ exclusiveMinimum: 0, maximum: 1 })),
    maxYieldM: Type.Optional(Type.Number({ exclusiveMinimum: 0, maximum: 0.25 })),
  },
  { additionalProperties: false },
);
export type ArmCompliance = Static<typeof ArmComplianceSchema>;

export const TiltTowardSchema = Type.Object(
  {
    target: Type.Union([Vec3Schema, PixelSchema]),
    angleDeg: Type.Number({ minimum: -150, maximum: 150 }),
  },
  { additionalProperties: false },
);
export type TiltToward = Static<typeof TiltTowardSchema>;

export const AnchorRefSchema = Type.Union([
  Type.Literal('wrist'),
  Type.Literal('grasp'),
  Type.Object({ tip: DigitSchema }, { additionalProperties: false }),
  Type.Object({ offset: Vec3Schema }, { additionalProperties: false }),
]);
export type AnchorRef = Static<typeof AnchorRefSchema>;

export const ArmMoveSchema = Type.Union([
  Type.Object(
    {
      to: Vec3Schema,
      path: Type.Optional(Type.Union([Type.Literal('arc'), Type.Literal('direct'), Type.Literal('joint')])),
    },
    { additionalProperties: false },
  ),
  Type.Object(
    {
      pixel: PixelSchema,
      heightAboveTableM: Type.Number({ minimum: -0.02, maximum: 0.65 }),
      path: Type.Optional(Type.Union([Type.Literal('arc'), Type.Literal('direct'), Type.Literal('joint')])),
    },
    { additionalProperties: false },
  ),
  Type.Object(
    {
      delta: Vec3Schema,
      spiralSearch: Type.Optional(
        Type.Object(
          {
            radiusM: Type.Optional(Type.Number({ minimum: 0.001, maximum: 0.025 })),
            freqHz: Type.Optional(Type.Number({ minimum: 0.2, maximum: 3 })),
          },
          { additionalProperties: false },
        ),
      ),
    },
    { additionalProperties: false },
  ),
  Type.Object({ velocity: Vec3Schema }, { additionalProperties: false }),
  Type.Object(
    {
      orbit: Type.Object(
        {
          pivot: Vec3Schema,
          axis: Vec3Schema,
          angleDeg: Type.Number({ minimum: -180, maximum: 180 }),
        },
        { additionalProperties: false },
      ),
    },
    { additionalProperties: false },
  ),
]);
export type ArmMove = Static<typeof ArmMoveSchema>;

export const ArmTurnSchema = Type.Union([
  Type.Object(
    {
      approach: Type.Optional(ApproachSchema),
      yawDeg: Type.Optional(Type.Number({ minimum: -180, maximum: 180 })),
      pitchDeg: Type.Optional(Type.Number({ minimum: -90, maximum: 90 })),
      rollDeg: Type.Optional(Type.Number({ minimum: -135, maximum: 135 })),
    },
    { additionalProperties: false },
  ),
  Type.Object(
    {
      palm: Type.Optional(DirRefSchema),
      fingers: Type.Optional(DirRefSchema),
      tiltToward: Type.Optional(TiltTowardSchema),
    },
    { additionalProperties: false },
  ),
  Type.Object(
    {
      delta: Type.Object(
        {
          bendDeg: Type.Optional(Type.Number({ minimum: -90, maximum: 90 })),
          swayDeg: Type.Optional(Type.Number({ minimum: -90, maximum: 90 })),
          twistDeg: Type.Optional(Type.Number({ minimum: -120, maximum: 120 })),
        },
        { additionalProperties: false },
      ),
    },
    { additionalProperties: false },
  ),
  Type.Object(
    {
      rateDegS: Type.Object(
        {
          bend: Type.Optional(Type.Number({ minimum: -180, maximum: 180 })),
          sway: Type.Optional(Type.Number({ minimum: -180, maximum: 180 })),
          twist: Type.Optional(Type.Number({ minimum: -240, maximum: 240 })),
        },
        { additionalProperties: false },
      ),
    },
    { additionalProperties: false },
  ),
]);
export type ArmTurn = Static<typeof ArmTurnSchema>;

export const ArmObjectiveSchema = Type.Object(
  {
    side: ArmSideSchema,
    anchor: Type.Optional(AnchorRefSchema),
    frame: Type.Optional(FrameRefSchema),
    move: Type.Optional(ArmMoveSchema),
    turn: Type.Optional(ArmTurnSchema),
    compliance: Type.Optional(ArmComplianceSchema),
    profile: Type.Optional(SpeedProfileSchema),
    speed: Type.Optional(Type.Number({ exclusiveMinimum: 0, maximum: 4 })),
  },
  { additionalProperties: false },
);
export type ArmObjective = Static<typeof ArmObjectiveSchema>;

export const DigitObjectiveSchema = Type.Object(
  {
    digits: DigitListSchema,
    role: Type.Optional(DigitRoleSchema),
    tipDeltaM: Type.Optional(Vec3Schema),
    apertureDeltaM: Type.Optional(Type.Number({ minimum: -0.14, maximum: 0.14 })),
    trim: Type.Optional(
      Type.Object(
        {
          curl: Type.Optional(Type.Number({ minimum: -1, maximum: 1 })),
          spreadDeg: Type.Optional(Type.Number({ minimum: -25, maximum: 25 })),
          tipDeg: Type.Optional(Type.Number({ minimum: -35, maximum: 35 })),
        },
        { additionalProperties: false },
      ),
    ),
  },
  { additionalProperties: false },
);
export type DigitObjective = Static<typeof DigitObjectiveSchema>;

export const HandObjectiveSchema = Type.Object(
  {
    side: SideSchema,
    synergy: Type.Optional(GripModeSchema),
    apertureM: Type.Optional(Type.Number({ minimum: 0, maximum: 0.16 })),
    closure: Type.Optional(Type.Number({ minimum: 0, maximum: 1 })),
    force: Type.Optional(GripForceSchema),
    tuckUnused: Type.Optional(Type.Boolean()),
    conform: Type.Optional(
      Type.Object(
        {
          press: Type.Optional(Type.Number({ minimum: 0.05, maximum: 0.9 })),
          maxClosure: Type.Optional(Type.Number({ minimum: 0.5, maximum: 1 })),
        },
        { additionalProperties: false },
      ),
    ),
    unpress: Type.Optional(
      Type.Object(
        {
          easeS: Type.Optional(Type.Number({ minimum: 0.05, maximum: 1.0 })),
        },
        { additionalProperties: false },
      ),
    ),
    digits: Type.Optional(Type.Array(DigitObjectiveSchema, { minItems: 1, maxItems: 5 })),
  },
  { additionalProperties: false },
);
export type HandObjective = Static<typeof HandObjectiveSchema>;

export const InvariantSchema = Type.Union([
  Type.Object(
    {
      kind: Type.Literal('support'),
      side: SideSchema,
      all: Type.Optional(DigitListSchema),
      of: DigitListSchema,
      min: Type.Integer({ minimum: 1, maximum: 5 }),
    },
    { additionalProperties: false },
  ),
  Type.Object({ kind: Type.Literal('no_slip'), side: SideSchema }, { additionalProperties: false }),
  Type.Object(
    { kind: Type.Literal('no_collision'), enabled: Type.Optional(Type.Boolean()) },
    { additionalProperties: false },
  ),
  Type.Object(
    { kind: Type.Literal('within_reach'), enabled: Type.Optional(Type.Boolean()) },
    { additionalProperties: false },
  ),
  Type.Object(
    { kind: Type.Literal('no_stall'), enabled: Type.Optional(Type.Boolean()) },
    { additionalProperties: false },
  ),
]);
export type Invariant = Static<typeof InvariantSchema>;

export const trapCodes = [
  'BUSY',
  'SUPPORT_MISSING',
  'SUPPORT_LOST',
  'SLIPPED',
  'COLLISION',
  'UNREACHABLE',
  'STALL',
  'TIMEOUT',
  'NO_CONTACT',
  'LIMITED',
  'USER_STOP',
  'CUSTOM',
] as const;
export type TrapCode = (typeof trapCodes)[number];
const TrapCodeSchema = Type.Union(trapCodes.map((c) => Type.Literal(c)));

export const TransitionWhenSchema = Type.Union([
  Type.Object({ kind: Type.Literal('reached') }, { additionalProperties: false }),
  Type.Object(
    {
      kind: Type.Literal('contact'),
      side: SideSchema,
      digits: Type.Optional(DigitListSchema),
    },
    { additionalProperties: false },
  ),
  Type.Object({ kind: Type.Literal('held'), side: SideSchema }, { additionalProperties: false }),
  Type.Object({ kind: Type.Literal('released'), side: SideSchema }, { additionalProperties: false }),
  Type.Object(
    { kind: Type.Literal('timeout'), seconds: Type.Number({ minimum: 0.05, maximum: 30 }) },
    { additionalProperties: false },
  ),
]);
export type TransitionWhen = Static<typeof TransitionWhenSchema>;

export const TransitionTargetSchema = Type.Union([
  Type.Object({ mode: Type.String({ minLength: 1, maxLength: 64 }) }, { additionalProperties: false }),
  Type.Object({ done: Type.Literal(true) }, { additionalProperties: false }),
  Type.Object(
    {
      trap: TrapCodeSchema,
      message: Type.Optional(Type.String({ maxLength: 240 })),
    },
    { additionalProperties: false },
  ),
]);
export type TransitionTarget = Static<typeof TransitionTargetSchema>;

export const TransitionSchema = Type.Object(
  {
    when: TransitionWhenSchema,
    to: TransitionTargetSchema,
  },
  { additionalProperties: false },
);
export type Transition = Static<typeof TransitionSchema>;

export const ControlLawSchema = Type.Union([
  Type.Object({ kind: Type.Literal('posture_qp') }, { additionalProperties: false }),
  Type.Object(
    {
      kind: Type.Literal('policy'),
      id: Type.String({ minLength: 1, maxLength: 128 }),
      prompt: Type.Optional(Type.String({ maxLength: 1000 })),
    },
    { additionalProperties: false },
  ),
  Type.Object(
    {
      kind: Type.Literal('home'),
      side: Type.Union([Type.Literal('left'), Type.Literal('right'), Type.Literal('both')]),
      profile: Type.Optional(SpeedProfileSchema),
      speed: Type.Optional(Type.Number({ exclusiveMinimum: 0, maximum: 4 })),
    },
    { additionalProperties: false },
  ),
  Type.Object(
    {
      kind: Type.Literal('stop'),
      side: Type.Union([Type.Literal('left'), Type.Literal('right'), Type.Literal('both')]),
    },
    { additionalProperties: false },
  ),
]);
export type ControlLaw = Static<typeof ControlLawSchema>;

export const ControlModeSchema = Type.Object(
  {
    arms: Type.Optional(Type.Array(ArmObjectiveSchema, { minItems: 1, maxItems: 2 })),
    hands: Type.Optional(Type.Array(HandObjectiveSchema, { minItems: 1, maxItems: 2 })),
    // Direct joint-space escape hatch (joint name -> target angle in radians), still bounded by hardware limiters.
    joints: Type.Optional(Type.Record(Type.String({ minLength: 1, maxLength: 64 }), Type.Number())),
    law: Type.Optional(ControlLawSchema),
    while: Type.Optional(Type.Array(InvariantSchema, { maxItems: 12 })),
    on: Type.Optional(Type.Array(TransitionSchema, { maxItems: 12 })),
    timeoutS: Type.Optional(Type.Number({ minimum: 0.05, maximum: 30 })),
  },
  { additionalProperties: false },
);
export type ControlMode = Static<typeof ControlModeSchema>;

export const ManipulationIRSchema = Type.Object(
  {
    format: Type.Literal('ymir-ir@1'),
    name: Type.Optional(Type.String({ minLength: 1, maxLength: 120 })),
    replace: Type.Optional(Type.Boolean()),
    entry: Type.String({ minLength: 1, maxLength: 64 }),
    modes: Type.Record(Type.String({ minLength: 1, maxLength: 64 }), ControlModeSchema, {
      minProperties: 1,
      maxProperties: 32,
    }),
  },
  { additionalProperties: false },
);
export type ManipulationIR = Static<typeof ManipulationIRSchema>;

export interface Diagnostic {
  severity: 'error' | 'warning';
  code: string;
  mode?: string;
  path?: string;
  message: string;
  marginM?: number;
}

export interface ModeTrace {
  mode: string;
  startTick: number;
  endTick?: number;
  outcome?: string;
  nextMode?: string;
}

export interface PhysicalTrap {
  code: TrapCode;
  mode: string;
  tick: number;
  detail?: string;
  contactDigit?: Digit;
  supportSatisfied?: boolean;
}

export interface ExecutionReceipt {
  id: number;
  name?: string;
  status: 'pending' | 'running' | 'settling' | 'stopping' | 'done' | 'trapped' | 'rejected';
  activeMode?: string;
  reason?: string;
  startTick?: number;
  endTick?: number;
  limited: string[];
  supportSatisfied?: boolean;
  contactDigit?: Digit;
  trap?: PhysicalTrap;
  modeHistory: ModeTrace[];
  progress: Partial<
    Record<TeleopSide, { deltaM: Vec3; remainingM: number; remainingDeg: number; fingerErrorDeg?: number }>
  >;
}

function isFiniteVec3(v: unknown): v is Vec3 {
  return Array.isArray(v) && v.length === 3 && v.every((n) => typeof n === 'number' && Number.isFinite(n));
}

export function readManipulationIR(input: unknown, field = '/program'): ManipulationIR {
  if (!isObject(input) || !Value.Check(ManipulationIRSchema, input)) {
    const first = [...Value.Errors(ManipulationIRSchema, input)][0];
    const detail = first ? `${first.path || '/'}: ${first.message}` : 'Expected a ymir-ir@1 program';
    throw new InputError(field, `Invalid ManipulationIR (${detail})`);
  }
  const ir = structuredClone(input) as ManipulationIR;
  if (!Object.hasOwn(ir.modes, ir.entry)) {
    throw new InputError(`${field}/entry`, `Entry mode "${ir.entry}" is not defined in modes`);
  }
  for (const [modeName, mode] of Object.entries(ir.modes)) {
    for (const arm of mode.arms ?? []) {
      if (arm.anchor && typeof arm.anchor === 'object' && 'offset' in arm.anchor) {
        if (!isFiniteVec3(arm.anchor.offset) || Math.hypot(...arm.anchor.offset) > 0.25 + 1e-9) {
          throw new InputError(`${field}/modes/${modeName}/arms`, 'Anchor offset must be finite and within 0.25 m');
        }
      }
      if (arm.move) {
        if ('to' in arm.move && !isFiniteVec3(arm.move.to)) {
          throw new InputError(`${field}/modes/${modeName}/arms`, 'Move target must be finite Vec3');
        }
        if ('delta' in arm.move && !isFiniteVec3(arm.move.delta)) {
          throw new InputError(`${field}/modes/${modeName}/arms`, 'Move delta must be finite Vec3');
        }
        if ('velocity' in arm.move && (!isFiniteVec3(arm.move.velocity) || Math.hypot(...arm.move.velocity) > 0.6)) {
          throw new InputError(`${field}/modes/${modeName}/arms`, 'Velocity must be finite and <= 0.6 m/s');
        }
      }
    }
    for (const hand of mode.hands ?? []) {
      if (hand.apertureM !== undefined && hand.closure !== undefined) {
        throw new InputError(`${field}/modes/${modeName}/hands`, 'Specify either apertureM or closure, not both');
      }
      for (const d of hand.digits ?? []) {
        if (d.tipDeltaM && (!isFiniteVec3(d.tipDeltaM) || Math.hypot(...d.tipDeltaM) > 0.08 + 1e-9)) {
          throw new InputError(`${field}/modes/${modeName}/hands`, 'tipDeltaM must be finite and within 0.08 m');
        }
      }
    }
  }
  return ir;
}
