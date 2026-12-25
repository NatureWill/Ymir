import { Type, type Static } from '@sinclair/typebox';
import { Value } from '@sinclair/typebox/value';
import type { DigitRole, ExecutionReceipt } from '../../ir/schema';
import type { OperationStatus } from './operations';
import { InputError, isObject, type Vec3 } from '../../sim/contract';
import type { Axes } from '../teachers/limb';

export type TeleopSide = 'left' | 'right';
export type TeleopTargetSide = TeleopSide | 'both';
export const gripModes = ['tip', 'pinch', 'wrap', 'clasp', 'point', 'hook', 'cup', 'blade'] as const;
export type GripMode = (typeof gripModes)[number];
export const gripForces = ['soft', 'med', 'firm'] as const;
export type GripForce = (typeof gripForces)[number];
export const approachModes = ['top', 'upright', 'side'] as const;
export type ApproachMode = (typeof approachModes)[number];
export const speedProfiles = ['creep', 'slow', 'normal', 'fast'] as const;
export type SpeedProfile = (typeof speedProfiles)[number];
export const motionFrames = ['table', 'hand', 'camera'] as const;
export type MotionFrame = (typeof motionFrames)[number];
export const stopConditions = ['reached', 'contact'] as const;
export type StopCondition = (typeof stopConditions)[number];
export const stopReasons = [
  'idle',
  'moving',
  'reached',
  'contact',
  'unreachable',
  'collision',
  'stall',
  'slipped',
  'stopping',
  'stopped',
  'timeout',
  'no_contact',
  'support_lost',
  'limited',
] as const;
export type StopReason = (typeof stopReasons)[number];

export type TeleopAction =
  | {
      type: 'move';
      side: TeleopSide;
      center: Vec3;
      yawDeg?: number;
      pitchDeg?: number;
      rollDeg?: number;
      approach?: ApproachMode;
      motion?: 'arc' | 'direct';
      profile?: SpeedProfile;
      speed?: number;
      until?: StopCondition;
      stopOnSlip?: boolean;
      guardReach?: boolean;
      guardCollision?: boolean;
      guardStall?: boolean;
    }
  | {
      type: 'nudge';
      side: TeleopTargetSide;
      deltaM?: Vec3;
      frame?: MotionFrame;
      deltaYawDeg?: number;
      deltaPitchDeg?: number;
      deltaRollDeg?: number;
      pivotOffsetM?: number;
      profile?: SpeedProfile;
      speed?: number;
      until?: StopCondition;
      stopOnSlip?: boolean;
      guardReach?: boolean;
      guardCollision?: boolean;
      guardStall?: boolean;
      coupled?: boolean;
    }
  | {
      type: 'orient';
      side: TeleopTargetSide;
      yawDeg?: number;
      pitchDeg?: number;
      rollDeg?: number;
      approach?: ApproachMode;
      pivotOffsetM?: number;
      profile?: SpeedProfile;
      speed?: number;
      stopOnSlip?: boolean;
      guardReach?: boolean;
      guardCollision?: boolean;
      guardStall?: boolean;
      coupled?: boolean;
    }
  | {
      type: 'grip';
      side: TeleopTargetSide;
      closure?: number;
      mode?: GripMode;
      force?: GripForce;
      retractM?: number;
    }
  | {
      type: 'home';
      side: TeleopTargetSide;
      profile?: SpeedProfile;
      speed?: number;
    }
  | {
      type: 'stop';
      side: TeleopTargetSide;
    };

export const timingFields = {
  replace: Type.Optional(Type.Boolean({ description: 'Interrupt the current action on this side.' })),
  timeoutS: Type.Optional(Type.Number({ minimum: 0.1, maximum: 30, description: 'Simulation deadline. Independent of wait.' })),
};

export const wristSchema = Type.Object({
  twistDeg: Type.Optional(Type.Number({ minimum: -90, maximum: 90, description: 'Outward forearm twist.' })),
  bendDeg: Type.Optional(Type.Number({ minimum: -60, maximum: 60, description: 'Flex toward the palm.' })),
  swayDeg: Type.Optional(Type.Number({ minimum: -60, maximum: 60, description: 'Deviation toward the little finger.' })),
  pivot: Type.Optional(Type.Union([
    Type.Literal('wrist'), Type.Literal('grip'),
    Type.Array(Type.Number(), { minItems: 3, maxItems: 3 }),
  ], { description: 'Wrist (default), grip, or wrist-local XYZ offset in meters, up to 0.2 m.' })),
}, { additionalProperties: false });

export const digits = ['thumb', 'index', 'middle', 'ring', 'pinky'] as const;
export type Digit = typeof digits[number];
const digitList = Type.Array(Type.Union(digits.map(d => Type.Literal(d))), {
  minItems: 1, maxItems: 5, uniqueItems: true,
});
const group = Type.Object({
  digits: digitList,
  curlDelta: Type.Optional(Type.Number({ minimum: -1, maximum: 1, description: 'Signed fraction of finger flexion or thumb opposition.' })),
  spreadDeg: Type.Optional(Type.Number({ minimum: -25, maximum: 25, description: 'Change in abduction.' })),
  tipDeg: Type.Optional(Type.Number({ minimum: -35, maximum: 35, description: 'Change in distal flexion.' })),
}, { additionalProperties: false });

export const precisionFields = {
  fingers: Type.Optional(Type.Array(group, {
    minItems: 1, maxItems: 5, description: 'Disjoint groups. Unmentioned fingers keep their controls.',
  })),
  support: Type.Optional(Type.Object({
    all: Type.Optional(digitList), of: digitList, min: Type.Integer({ minimum: 1, maximum: 5 }),
  }, { additionalProperties: false, description: 'Maintain all required digits and at least min of the other digits on one object.' })),
  contactDigits: Type.Optional(Type.Array(digitList.items, {
    minItems: 1, maxItems: 5, uniqueItems: true, description: 'Stop on first new touch by these digits. Requires until=contact.',
  })),
  wrist: Type.Optional(wristSchema),
};
const timingSchema = Type.Object(timingFields, { additionalProperties: false });
const fineSchema = Type.Object(precisionFields, { additionalProperties: false });
export type Precision = Static<typeof fineSchema>;
export type ManipulationIntent = TeleopAction & Static<typeof timingSchema> & Precision;

export interface TeleopStep {
  tick: number;
  action: ManipulationIntent;
}
export interface TeleopProgram {
  format: 'ymir-jog@1' | 'ymir-teleop@1';
  steps: TeleopStep[];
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

function isVec3(value: unknown): value is Vec3 {
  return Array.isArray(value) && value.length === 3 && value.every((n) => typeof n === 'number' && Number.isFinite(n));
}
function isSide(value: unknown): value is TeleopSide {
  return value === 'left' || value === 'right';
}
function isTargetSide(value: unknown): value is TeleopTargetSide {
  return value === 'left' || value === 'right' || value === 'both';
}
function isFiniteOpt(value: unknown): value is number | undefined {
  return value === undefined || (typeof value === 'number' && Number.isFinite(value));
}
function isBoolOpt(value: unknown): value is boolean | undefined {
  return value === undefined || typeof value === 'boolean';
}

const motionKeys = ['profile', 'speed', 'stopOnSlip', 'guardReach', 'guardCollision', 'guardStall'];
const poseKeys = ['approach', 'yawDeg', 'pitchDeg', 'rollDeg'];
const fields: Record<TeleopAction['type'], string[]> = {
  move: [...motionKeys, ...poseKeys, 'motion', 'until', 'center'],
  nudge: [...motionKeys, 'deltaM', 'frame', 'deltaYawDeg', 'deltaPitchDeg', 'deltaRollDeg', 'pivotOffsetM', 'until', 'coupled'],
  orient: [...motionKeys, ...poseKeys, 'pivotOffsetM', 'coupled'],
  grip: ['closure', 'mode', 'force', 'retractM'],
  home: ['profile', 'speed'],
  stop: [],
};

export function readTeleopAction(input: unknown, field = '/action'): TeleopAction {
  if (!isObject(input) || typeof input.type !== 'string') throw new InputError(field, 'Expected a teleop action object');
  if (!Object.hasOwn(fields, input.type)) throw new InputError(field, 'Unknown action type');
  for (const key of Object.keys(input)) {
    if (key !== 'type' && key !== 'side' && !fields[input.type as TeleopAction['type']].includes(key))
      throw new InputError(field + '/' + key, 'Unknown action field');
  }
  const speed = input.speed;
  if (speed !== undefined && (typeof speed !== 'number' || !Number.isFinite(speed) || speed <= 0 || speed > 4))
    throw new InputError(`${field}/speed`, 'Expected a speed multiplier between 0 and 4');
  const checkApproach = (val: unknown) => {
    if (val !== undefined && (typeof val !== 'string' || !(approachModes as readonly string[]).includes(val)))
      throw new InputError(`${field}/approach`, 'Expected ' + approachModes.join(', '));
    return val as ApproachMode | undefined;
  };
  const checkProfile = (val: unknown) => {
    if (val !== undefined && (typeof val !== 'string' || !(speedProfiles as readonly string[]).includes(val)))
      throw new InputError(`${field}/profile`, 'Expected ' + speedProfiles.join(', '));
    return val as SpeedProfile | undefined;
  };
  const checkFrame = (val: unknown) => {
    if (val !== undefined && (typeof val !== 'string' || !(motionFrames as readonly string[]).includes(val)))
      throw new InputError(`${field}/frame`, 'Expected ' + motionFrames.join(', '));
    return val as MotionFrame | undefined;
  };
  const checkUntil = (val: unknown) => {
    if (val !== undefined && (typeof val !== 'string' || !(stopConditions as readonly string[]).includes(val)))
      throw new InputError(`${field}/until`, 'Expected ' + stopConditions.join(', '));
    return val as StopCondition | undefined;
  };
  const checkBounds = (val: unknown, name: string, max: number) => {
    if (val !== undefined && (typeof val !== 'number' || !Number.isFinite(val) || val < 0 || val > max))
      throw new InputError(`${field}/${name}`, `Expected ${name} between 0 and ${max}`);
    return val as number | undefined;
  };
  const checkGuardFlags = (allowCoupled = false) => {
    const { stopOnSlip, guardReach, guardCollision, guardStall, coupled } = input;
    if (!isBoolOpt(stopOnSlip)) throw new InputError(`${field}/stopOnSlip`, 'Expected boolean');
    if (!isBoolOpt(guardReach)) throw new InputError(`${field}/guardReach`, 'Expected boolean');
    if (!isBoolOpt(guardCollision)) throw new InputError(`${field}/guardCollision`, 'Expected boolean');
    if (!isBoolOpt(guardStall)) throw new InputError(`${field}/guardStall`, 'Expected boolean');
    if (allowCoupled && !isBoolOpt(coupled)) throw new InputError(`${field}/coupled`, 'Expected boolean');
    return {
      ...(stopOnSlip !== undefined && { stopOnSlip }),
      ...(guardReach !== undefined && { guardReach }),
      ...(guardCollision !== undefined && { guardCollision }),
      ...(guardStall !== undefined && { guardStall }),
      ...(allowCoupled && typeof coupled === 'boolean' && { coupled }),
    };
  };

  switch (input.type) {
    case 'move': {
      if (!isSide(input.side)) throw new InputError(`${field}/side`, 'Expected left or right');
      if (!isVec3(input.center)) throw new InputError(`${field}/center`, 'Expected a 3D position in meters');
      if (!isFiniteOpt(input.yawDeg) || !isFiniteOpt(input.pitchDeg) || !isFiniteOpt(input.rollDeg))
        throw new InputError(`${field}`, 'Expected finite orientation angles in degrees');
      if (input.motion !== undefined && input.motion !== 'arc' && input.motion !== 'direct')
        throw new InputError(`${field}/motion`, 'Expected arc or direct');
      const guards = checkGuardFlags(false);
      const approach = checkApproach(input.approach);
      const profile = checkProfile(input.profile);
      const until = checkUntil(input.until);
      return {
        type: 'move',
        side: input.side,
        center: [...input.center] as Vec3,
        ...(input.yawDeg !== undefined && { yawDeg: input.yawDeg }),
        ...(input.pitchDeg !== undefined && { pitchDeg: input.pitchDeg }),
        ...(input.rollDeg !== undefined && { rollDeg: input.rollDeg }),
        ...(approach !== undefined && { approach }),
        ...(input.motion !== undefined && { motion: input.motion }),
        ...(profile !== undefined && { profile }),
        ...(speed !== undefined && { speed }),
        ...(until !== undefined && { until }),
        ...guards,
      };
    }
    case 'nudge': {
      if (!isTargetSide(input.side)) throw new InputError(`${field}/side`, 'Expected left, right or both');
      if (input.deltaM !== undefined && !isVec3(input.deltaM))
        throw new InputError(`${field}/deltaM`, 'Expected a 3D offset in meters');
      if (
        !isFiniteOpt(input.deltaYawDeg) ||
        !isFiniteOpt(input.deltaPitchDeg) ||
        !isFiniteOpt(input.deltaRollDeg)
      )
        throw new InputError(`${field}`, 'Expected finite angle deltas in degrees');
      const guards = checkGuardFlags(true);
      const frame = checkFrame(input.frame);
      const profile = checkProfile(input.profile);
      const until = checkUntil(input.until);
      const pivotOffsetM = checkBounds(input.pivotOffsetM, 'pivotOffsetM', 0.15);
      return {
        type: 'nudge',
        side: input.side,
        ...(input.deltaM !== undefined && { deltaM: [...input.deltaM] as Vec3 }),
        ...(frame !== undefined && { frame }),
        ...(input.deltaYawDeg !== undefined && { deltaYawDeg: input.deltaYawDeg }),
        ...(input.deltaPitchDeg !== undefined && { deltaPitchDeg: input.deltaPitchDeg }),
        ...(input.deltaRollDeg !== undefined && { deltaRollDeg: input.deltaRollDeg }),
        ...(pivotOffsetM !== undefined && { pivotOffsetM }),
        ...(profile !== undefined && { profile }),
        ...(speed !== undefined && { speed }),
        ...(until !== undefined && { until }),
        ...guards,
      };
    }
    case 'orient': {
      if (!isTargetSide(input.side)) throw new InputError(`${field}/side`, 'Expected left, right or both');
      if (!isFiniteOpt(input.yawDeg) || !isFiniteOpt(input.pitchDeg) || !isFiniteOpt(input.rollDeg))
        throw new InputError(`${field}`, 'Expected finite orientation angles in degrees');
      const guards = checkGuardFlags(true);
      const approach = checkApproach(input.approach);
      const profile = checkProfile(input.profile);
      const pivotOffsetM = checkBounds(input.pivotOffsetM, 'pivotOffsetM', 0.15);
      return {
        type: 'orient',
        side: input.side,
        ...(input.yawDeg !== undefined && { yawDeg: input.yawDeg }),
        ...(input.pitchDeg !== undefined && { pitchDeg: input.pitchDeg }),
        ...(input.rollDeg !== undefined && { rollDeg: input.rollDeg }),
        ...(approach !== undefined && { approach }),
        ...(pivotOffsetM !== undefined && { pivotOffsetM }),
        ...(profile !== undefined && { profile }),
        ...(speed !== undefined && { speed }),
        ...guards,
      };
    }
    case 'grip': {
      if (!isTargetSide(input.side)) throw new InputError(`${field}/side`, 'Expected left, right or both');
      if (
        input.closure !== undefined &&
        (typeof input.closure !== 'number' || !Number.isFinite(input.closure) || input.closure < 0 || input.closure > 1)
      )
        throw new InputError(`${field}/closure`, 'Expected closure between 0 and 1');
      if (input.mode !== undefined && (typeof input.mode !== 'string' || !(gripModes as readonly string[]).includes(input.mode)))
        throw new InputError(`${field}/mode`, 'Expected ' + gripModes.join(', '));
      if (input.force !== undefined && (typeof input.force !== 'string' || !(gripForces as readonly string[]).includes(input.force)))
        throw new InputError(`${field}/force`, 'Expected ' + gripForces.join(', '));
      const retractM = checkBounds(input.retractM, 'retractM', 0.15);
      return {
        type: 'grip',
        side: input.side,
        ...(input.closure !== undefined && { closure: input.closure }),
        ...(input.mode !== undefined && { mode: input.mode as GripMode }),
        ...(input.force !== undefined && { force: input.force as GripForce }),
        ...(retractM !== undefined && { retractM }),
      };
    }
    case 'home': {
      if (!isTargetSide(input.side)) throw new InputError(`${field}/side`, 'Expected left, right or both');
      const profile = checkProfile(input.profile);
      return {
        type: 'home',
        side: input.side,
        ...(profile !== undefined && { profile }),
        ...(speed !== undefined && { speed }),
      };
    }
    case 'stop':
      if (!isTargetSide(input.side)) throw new InputError(`${field}/side`, 'Expected left, right or both');
      return { type: 'stop', side: input.side };
    default:
      throw new InputError(field, `Unknown teleop action type: ${input.type}`);
  }
}

export function readIntent(input: unknown, field = '/action'): ManipulationIntent {
  if (!isObject(input)) throw new InputError(field, 'Expected an action');
  const { replace, timeoutS, wrist, fingers, support, contactDigits, ...base } = input;
  const timing = { ...(replace !== undefined && { replace }), ...(timeoutS !== undefined && { timeoutS }) };
  const precision = {
    ...(wrist !== undefined && { wrist }), ...(fingers !== undefined && { fingers }),
    ...(support !== undefined && { support }), ...(contactDigits !== undefined && { contactDigits }),
  };
  if (!Value.Check(timingSchema, timing) || !Value.Check(fineSchema, precision))
    throw new InputError(field, 'Invalid motion parameters');
  const action = readTeleopAction(base, field);
  if (Object.keys(precision).length && (action.type !== 'nudge' || action.side === 'both'))
    throw new InputError(field, 'Precision controls require a single-hand nudge');
  if (action.type === 'nudge') {
    if (precision.contactDigits && action.until !== 'contact')
      throw new InputError(field, 'contactDigits requires until=contact');
    const rule = precision.support;
    if (rule && (rule.min > rule.of.length || rule.all?.some(d => rule.of.includes(d))))
      throw new InputError(field, 'Support groups must be disjoint and achievable');
    const selected = new Set<Digit>();
    for (const g of precision.fingers ?? []) {
      if (![g.curlDelta, g.spreadDeg, g.tipDeg].some(Boolean)) throw new InputError(field, 'Empty digit change');
      for (const d of g.digits) {
        if (selected.has(d)) throw new InputError(field, 'A digit may occur only once');
        selected.add(d);
      }
    }
    const w = precision.wrist;
    const legacy = [action.deltaRollDeg, action.deltaYawDeg, action.deltaPitchDeg];
    if (w && (action.pivotOffsetM !== undefined || legacy.some(x => x !== undefined)))
      throw new InputError(field, 'Choose local wrist control or legacy angle deltas');
    if (w && (![w.twistDeg, w.bendDeg, w.swayDeg].some(Boolean) || (Array.isArray(w.pivot) && Math.hypot(...w.pivot) > 0.2)))
      throw new InputError(field, 'Expected a nonzero wrist turn and a pivot within 0.2 m');
    if (!w && !selected.size && !action.deltaM?.some(Boolean) && !legacy.some(Boolean))
      throw new InputError(field, 'Empty nudge');
  }
  return { ...action, ...timing, ...structuredClone(precision) };
}

export function readTeleopProgram(input: unknown): TeleopProgram {
  if (!isObject(input) || (input.format !== 'ymir-jog@1' && input.format !== 'ymir-teleop@1') || !Array.isArray(input.steps))
    throw new InputError('/teleop', 'Expected a ymir-teleop@1 or ymir-jog@1 program with a steps array');
  if (Object.keys(input).some(key => key !== 'format' && key !== 'steps'))
    throw new InputError('/teleop', 'Unknown program field');
  let previous = -1;
  const steps = input.steps.map((entry, i) => {
    if (!isObject(entry) || typeof entry.tick !== 'number' || !Number.isSafeInteger(entry.tick) || entry.tick < 0)
      throw new InputError(`/teleop/steps/${i}/tick`, 'Expected a nonnegative integer tick');
    if (Object.keys(entry).some(key => key !== 'tick' && key !== 'action'))
      throw new InputError(`/teleop/steps/${i}`, 'Unknown step field');
    if (entry.tick < previous)
      throw new InputError(`/teleop/steps/${i}/tick`, 'Expected nondecreasing step ticks');
    previous = entry.tick;
    return { tick: entry.tick, action: (input.format === 'ymir-teleop@1' ? readIntent : readTeleopAction)(entry.action, `/teleop/steps/${i}/action`) };
  });
  return { format: input.format, steps };
}
