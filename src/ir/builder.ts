import type { Vec3 } from '../sim/contract';
import type { Digit, GripForce, GripMode, SpeedProfile, TeleopSide } from '../task/manipulation/action';
import type {
  AnchorRef,
  ArmObjective,
  ControlMode,
  FrameRef,
  ManipulationIR,
  TransitionTarget,
  TrapCode,
} from './schema';

export const goto = (mode: string): TransitionTarget => ({ mode });
export const done = (): TransitionTarget => ({ done: true });
export const trap = (code: TrapCode, message?: string): TransitionTarget =>
  message === undefined ? { trap: code } : { trap: code, message };

// Fluent TypeScript frontend for constructing ManipulationIR (ymir-ir@1) programs.
export class ProgramBuilder {
  private readonly modes: Record<string, ControlMode> = {};
  private entryMode?: string;

  constructor(
    private readonly name?: string,
    private readonly replace?: boolean,
  ) {}

  mode(id: string, spec: ControlMode): this {
    if (!this.entryMode) this.entryMode = id;
    this.modes[id] = spec;
    return this;
  }

  entry(id: string): this {
    this.entryMode = id;
    return this;
  }

  build(): ManipulationIR {
    if (!this.entryMode) throw new Error('Program must define at least one mode');
    return {
      format: 'ymir-ir@1',
      ...(this.name && { name: this.name }),
      ...(this.replace !== undefined && { replace: this.replace }),
      entry: this.entryMode,
      modes: this.modes,
    };
  }
}

export function program(name?: string, opts?: { replace?: boolean }) {
  return new ProgramBuilder(name, opts?.replace);
}

// Sequential combinator: chains modes on `reached` unless a mode already specifies a `reached` transition.
export function seq(
  name: string,
  steps: { id: string; mode: ControlMode }[],
  opts?: { replace?: boolean },
): ManipulationIR {
  const b = program(name, opts);
  for (let i = 0; i < steps.length; i++) {
    const { id, mode } = steps[i];
    const nextTarget: TransitionTarget = i < steps.length - 1 ? goto(steps[i + 1].id) : done();
    const transitions = mode.on ? [...mode.on] : [];
    if (!transitions.some((t) => t.when.kind === 'reached')) {
      transitions.push({ when: { kind: 'reached' }, to: nextTarget });
    }
    b.mode(id, { ...mode, on: transitions });
  }
  return b.build();
}

// Canonical composable skills expressed purely in ymir-ir@1 (zero hardcoded engine hooks).

export function probeSurface(opts: {
  side: TeleopSide;
  digit?: Digit;
  deltaM?: Vec3;
  frame?: FrameRef;
  profile?: SpeedProfile;
}): ManipulationIR {
  const d = opts.digit ?? 'index';
  return program('probe_surface')
    .mode('probe', {
      arms: [
        {
          side: opts.side,
          anchor: { tip: d },
          frame: opts.frame ?? 'table',
          move: { delta: opts.deltaM ?? [0, 0, -0.05] },
          profile: opts.profile ?? 'slow',
        },
      ],
      hands: [{ side: opts.side, digits: [{ digits: [d], role: 'probe' }] }],
      on: [
        { when: { kind: 'contact', side: opts.side, digits: [d] }, to: done() },
        { when: { kind: 'reached' }, to: trap('NO_CONTACT', `${d} did not make contact`) },
      ],
    })
    .build();
}

export function pourAroundPivot(opts: {
  side: TeleopSide;
  swayDeg?: number;
  bendDeg?: number;
  anchor?: AnchorRef;
  profile?: SpeedProfile;
  stopOnSlip?: boolean;
}): ManipulationIR {
  return program('pour_around_pivot')
    .mode('tilt', {
      arms: [
        {
          side: opts.side,
          anchor: opts.anchor ?? 'grasp',
          turn: { delta: { swayDeg: opts.swayDeg ?? 32, ...(opts.bendDeg !== undefined && { bendDeg: opts.bendDeg }) } },
          profile: opts.profile ?? 'slow',
        },
      ],
      while: opts.stopOnSlip !== false ? [{ kind: 'no_slip', side: opts.side }] : undefined,
      on: [{ when: { kind: 'reached' }, to: done() }],
    })
    .build();
}

export function pickAndLift(opts: {
  side: TeleopSide;
  target: Vec3 | { pixel: [number, number]; heightAboveTableM?: number };
  synergy?: GripMode;
  apertureM?: number;
  force?: GripForce;
  descendM?: number;
  liftM?: number;
}): ManipulationIR {
  const hoverMove = Array.isArray(opts.target)
    ? { to: opts.target, path: 'arc' as const }
    : { pixel: opts.target.pixel, heightAboveTableM: opts.target.heightAboveTableM ?? 0.08, path: 'arc' as const };
  const descend = opts.descendM ?? 0.075;
  const lift = opts.liftM ?? 0.1;
  return program('pick_and_lift')
    .mode('hover', {
      arms: [{ side: opts.side, anchor: 'grasp', move: hoverMove, profile: 'normal' }],
      hands: [
        {
          side: opts.side,
          synergy: opts.synergy ?? 'pinch',
          ...(opts.apertureM !== undefined ? { apertureM: opts.apertureM } : { closure: 0 }),
        },
      ],
      on: [{ when: { kind: 'reached' }, to: goto('descend') }],
    })
    .mode('descend', {
      arms: [{ side: opts.side, anchor: 'grasp', frame: 'table', move: { delta: [0, 0, -descend] }, profile: 'slow' }],
      on: [
        { when: { kind: 'contact', side: opts.side }, to: goto('close') },
        { when: { kind: 'reached' }, to: goto('close') },
      ],
    })
    .mode('close', {
      hands: [{ side: opts.side, closure: 1, force: opts.force ?? 'med' }],
      on: [
        { when: { kind: 'held', side: opts.side }, to: goto('lift') },
        { when: { kind: 'timeout', seconds: 2.2 }, to: trap('NO_CONTACT', 'Object not held after closing') },
      ],
    })
    .mode('lift', {
      arms: [{ side: opts.side, anchor: 'grasp', frame: 'table', move: { delta: [0, 0, lift] }, profile: 'slow' }],
      while: [{ kind: 'no_slip', side: opts.side }],
      on: [{ when: { kind: 'reached' }, to: done() }],
    })
    .build();
}

export function inHandSwap(opts: {
  side: TeleopSide;
  deltaM?: Vec3;
  bendDeg?: number;
  swayDeg?: number;
  supportAll?: Digit[];
  supportOf?: Digit[];
  supportMin?: number;
  activeDigit?: Digit;
  tipDeltaM?: Vec3;
}): ManipulationIR {
  return program('in_hand_swap')
    .mode('swap', {
      arms: [
        {
          side: opts.side,
          anchor: 'grasp',
          frame: 'table',
          ...(opts.deltaM && { move: { delta: opts.deltaM } }),
          ...(opts.bendDeg !== undefined || opts.swayDeg !== undefined
            ? { turn: { delta: { bendDeg: opts.bendDeg ?? 0, swayDeg: opts.swayDeg ?? 0 } } }
            : {}),
          profile: 'slow',
        },
      ],
      hands: [
        {
          side: opts.side,
          digits: [
            { digits: opts.supportAll ?? ['thumb'], role: 'support' },
            {
              digits: [opts.activeDigit ?? 'index'],
              role: 'active',
              ...(opts.tipDeltaM ? { tipDeltaM: opts.tipDeltaM } : { trim: { curl: -0.1 } }),
            },
          ],
        },
      ],
      while: [
        {
          kind: 'support',
          side: opts.side,
          all: opts.supportAll ?? ['thumb'],
          of: opts.supportOf ?? ['ring', 'pinky'],
          min: opts.supportMin ?? 1,
        },
      ],
      on: [{ when: { kind: 'reached' }, to: done() }],
    })
    .build();
}

export function orbitMove(opts: {
  side: TeleopSide;
  pivot: Vec3;
  axis: Vec3;
  angleDeg: number;
  profile?: SpeedProfile;
  compliance?: ArmObjective['compliance'];
}): ManipulationIR {
  return program('orbit_move')
    .mode('orbit', {
      arms: [
        {
          side: opts.side,
          move: { orbit: { pivot: opts.pivot, axis: opts.axis, angleDeg: opts.angleDeg } },
          ...(opts.compliance && { compliance: opts.compliance }),
          profile: opts.profile ?? 'slow',
        },
      ],
      on: [{ when: { kind: 'reached' }, to: done() }],
    })
    .build();
}

export function spiralInsert(opts: {
  side: TeleopSide;
  depthM?: number;
  radiusM?: number;
  freqHz?: number;
  profile?: SpeedProfile;
}): ManipulationIR {
  return program('spiral_insert')
    .mode('insert', {
      arms: [
        {
          side: opts.side,
          frame: 'table',
          move: {
            delta: [0, 0, -(opts.depthM ?? 0.06)],
            spiralSearch: { radiusM: opts.radiusM ?? 0.005, freqHz: opts.freqHz ?? 1.2 },
          },
          compliance: { frame: 'table', axes: ['x', 'y'], gain: 0.55, maxYieldM: 0.025 },
          profile: opts.profile ?? 'creep',
        },
      ],
      while: [{ kind: 'no_slip', side: opts.side }],
      on: [{ when: { kind: 'reached' }, to: done() }],
    })
    .build();
}
