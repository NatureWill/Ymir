import type { Vec3 } from '../../sim/contract';
import type {
  ArmObjective,
  ControlMode,
  ExecutionReceipt,
  HandObjective,
  Invariant,
  TransitionTarget,
  TrapCode,
} from '../../ir/schema';
import type { CompiledProgram } from '../../ir/compiler';
import { cosSin, orbitFrame } from '../../ir/motion';
import { digits, type Digit, type TeleopSide } from './action';
import { ContactGuard } from './feedback';
import { MAX_SYNERGY, type TeleopLimb } from '../../ir/hand';
import {
  DEG,
  PROFILE_PARAMS,
  at,
  axesAngleRad,
  local,
  rotX,
  rotY,
  rotZ,
  stepAxes,
  world,
  type Path,
} from './motion';
import {
  apertureToClosure,
  computeCoopFramePair,
  isSemanticTurn,
  refractDigits,
  resolveAnchorOffset,
  resolveSemanticAxes,
  solveArmIK,
} from '../../ir/posture';
import {
  Limb,
  add,
  arc,
  clamp,
  ease,
  length,
  mix,
  scale,
  sub,
  turned,
  type Axes,
  type Frame,
} from '../../robot/limb';

export interface PolicyIntrinsic {
  step(tick: number, joints: number[], dt: number): Record<string, number> | undefined;
  done?: () => boolean;
}

export type PolicyIntrinsicFactory = (
  id: string,
  prompt: string | undefined,
  hands: Record<TeleopSide, TeleopLimb>,
) => PolicyIntrinsic;

interface ModeTrack {
  hand: TeleopLimb;
  start: Frame;
  goal: Frame;
  offset: Vec3;
  lastQ: number[];
  lastTarget: number[];
  stable: number;
  quietSettled: number;
  fingers?: ReturnType<typeof refractDigits>;
}

const IDENTITY_AXES: Axes = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1],
];

function basisFor(frame: ArmObjective['frame'], handAxes: Axes, cameraBasis: Axes): Axes {
  if (frame === 'camera') return cameraBasis;
  if (frame === 'hand' || frame === 'anchor') return handAxes;
  return IDENTITY_AXES;
}

function stopReasonToTrap(reason: string): TrapCode {
  switch (reason) {
    case 'collision':
      return 'COLLISION';
    case 'unreachable':
      return 'UNREACHABLE';
    case 'stall':
      return 'STALL';
    case 'slipped':
      return 'SLIPPED';
    case 'support_missing':
      return 'SUPPORT_MISSING';
    case 'support_lost':
      return 'SUPPORT_LOST';
    case 'timeout':
      return 'TIMEOUT';
    case 'no_contact':
      return 'NO_CONTACT';
    case 'limited':
      return 'LIMITED';
    case 'busy':
      return 'BUSY';
    case 'stopped':
      return 'USER_STOP';
    default:
      return 'CUSTOM';
  }
}

export const isExecutionTerminal = (r: ExecutionReceipt) =>
  r.status === 'done' || r.status === 'trapped' || r.status === 'rejected';

export interface KernelHost {
  hands: Record<TeleopSide, TeleopLimb>;
  cameraBasis: Axes;
  tableTopM: number;
  shoulderZ: number;
  hz: number;
  period: number;
  clampTarget: (center: Vec3, limited?: string[]) => Vec3;
  policyFactory?: PolicyIntrinsicFactory;
}

// 600Hz Real-Time Mode Graph Executor for compiled ymir-ir@1 programs.
export class ProgramExecution {
  readonly receipt: ExecutionReceipt;
  readonly hands: TeleopLimb[];
  private activeModeName: string;
  private modeDeadline = Infinity;
  private modeStartTick = 0;
  private tracks: ModeTrack[] = [];
  private supportGuards: { side: TeleopSide; guard: ContactGuard }[] = [];
  private contactWatchers: {
    side: TeleopSide;
    digits?: Digit[];
    previous: boolean[];
    target: TransitionTarget;
  }[] = [];
  private pendingTransition?: { target: TransitionTarget; outcome: string; contactDigit?: Digit };
  private intrinsic?: PolicyIntrinsic;
  private jointPlan?: {
    entries: { hand: TeleopLimb; localIdx: number; start: number; delta: number }[];
    periods: number;
    progress: number;
  };

  constructor(
    readonly compiled: CompiledProgram,
    readonly id: number,
    handsMap: Record<TeleopSide, TeleopLimb>,
  ) {
    this.hands = compiled.sides.map((s) => handsMap[s]);
    this.activeModeName = compiled.ir.entry;
    this.receipt = {
      id,
      ...(compiled.ir.name && { name: compiled.ir.name }),
      status: 'pending',
      activeMode: compiled.ir.entry,
      limited: [],
      modeHistory: [],
      progress: {},
    };
  }

  get activeMode(): ControlMode {
    return this.compiled.resolvedModes[this.activeModeName];
  }

  reject(code: TrapCode, reason: string, tick: number) {
    this.receipt.status = 'rejected';
    this.receipt.reason = reason;
    this.receipt.endTick = tick;
    this.receipt.trap = {
      code,
      mode: this.activeModeName,
      tick,
      detail: reason,
    };
  }

  checkEntrySupport(handsMap: Record<TeleopSide, TeleopLimb>): boolean {
    const mode = this.activeMode;
    for (const inv of mode.while ?? []) {
      if (inv.kind !== 'support') continue;
      const hand = handsMap[inv.side];
      const guard = new ContactGuard(hand, {
        support: { all: inv.all, of: inv.of, min: inv.min },
      });
      this.receipt.supportSatisfied = guard.supported;
      if (!guard.supported) return false;
    }
    return true;
  }

  begin(tick: number, joints: number[], host: KernelHost) {
    this.receipt.startTick = tick;
    this.enterMode(this.compiled.ir.entry, tick, joints, host);
  }

  private enterMode(modeName: string, tick: number, joints: number[], host: KernelHost) {
    this.activeModeName = modeName;
    this.modeStartTick = tick;
    this.pendingTransition = undefined;
    this.intrinsic = undefined;
    this.jointPlan = undefined;
    const mode = this.compiled.resolvedModes[modeName];
    this.receipt.activeMode = modeName;
    this.receipt.modeHistory.push({ mode: modeName, startTick: tick });
    const timeoutS = mode.timeoutS ?? 8;
    this.modeDeadline = tick + Math.ceil(timeoutS * host.hz);

    // Clear stale terminal stopReason from previous executions on all hands involved in this mode
    // so e.g. a hand-only `open` mode never re-traps on a prior turn's `slipped` or `timeout` state.
    if (mode.law?.kind !== 'stop') {
      for (const h of this.hands) {
        if (h.stopReason !== 'moving' && h.stopReason !== 'reached' && h.stopReason !== 'idle') {
          h.stopReason = 'idle';
          h.stopDetail = undefined;
        }
      }
    }

    // Setup support invariants & physics-rate contact watchers for this mode.
    this.supportGuards = [];
    let guardCollision = true;
    let guardReach = true;
    let guardStall = true;
    const slipSides = new Set<TeleopSide>();

    for (const inv of mode.while ?? []) {
      if (inv.kind === 'support') {
        const hand = host.hands[inv.side];
        const guard = new ContactGuard(hand, {
          support: { all: inv.all, of: inv.of, min: inv.min },
        });
        this.supportGuards.push({ side: inv.side, guard });
        this.receipt.supportSatisfied = guard.supported;
        if (!guard.supported) {
          this.trap('SUPPORT_MISSING', 'support_missing', tick, 'Support contact missing at mode entry');
          return;
        }
      } else if (inv.kind === 'no_collision' && inv.enabled === false) {
        guardCollision = false;
      } else if (inv.kind === 'within_reach' && inv.enabled === false) {
        guardReach = false;
      } else if (inv.kind === 'no_stall' && inv.enabled === false) {
        guardStall = false;
      } else if (inv.kind === 'no_slip') {
        slipSides.add(inv.side);
      }
    }

    this.contactWatchers = [];
    for (const tr of mode.on ?? []) {
      if (tr.when.kind === 'contact') {
        const hand = host.hands[tr.when.side];
        this.contactWatchers.push({
          side: tr.when.side,
          digits: tr.when.digits,
          previous: [...hand.fresh],
          target: tr.to,
        });
      }
    }

    // Handle system control laws (stop / home / neural policy intrinsic).
    if (mode.law?.kind === 'stop') {
      this.receipt.status = 'stopping';
      const sides: TeleopSide[] = mode.law.side === 'both' ? ['left', 'right'] : [mode.law.side];
      this.tracks = sides.map((s) => {
        const hand = host.hands[s];
        hand.freezeFingers = true;
        hand.haltAt(hand.frame().center, 'stopped');
        const q = hand.jointSlots.map((i) => joints[i]);
        const cur = hand.frame(hand.fk(q));
        return { hand, start: cur, goal: cur, offset: [0, 0, 0], lastQ: q, lastTarget: hand.q.slice(), stable: 0, quietSettled: 0 };
      });
      return;
    }

    if (mode.law?.kind === 'home') {
      this.receipt.status = 'running';
      const sides: TeleopSide[] = mode.law.side === 'both' ? ['left', 'right'] : [mode.law.side];
      this.tracks = sides.map((s) => {
        const hand = host.hands[s];
        hand.freezeFingers = false;
        hand.trims.clear();
        hand.digitRoles.fill('active');
        const from = hand.frame();
        const to = hand.frame(hand.fk(hand.home));
        if (mode.law && mode.law.kind === 'home' && mode.law.profile) hand.profile = mode.law.profile;
        const speed = mode.law && mode.law.kind === 'home' && mode.law.speed ? mode.law.speed : hand.speed;
        const effSpeed = PROFILE_PARAMS[hand.profile].arcSpeed * speed;
        const dist = length(sub(to.center, from.center));
        const qDist = Math.max(...hand.home.slice(0, 7).map((v, j) => Math.abs(v - hand.q[j])));
        const seconds = clamp(Math.max(0.45 + 1.25 * dist, 0.35 + 0.55 * qDist) / effSpeed, 0.35, 3.6);
        hand.active = true;
        hand.homing = true;
        hand.move = undefined;
        hand.path = undefined;
        hand.moveS = 0;
        hand.pendingRetractM = 0;
        hand.approach = 'top';
        hand.targetClosure = 0;
        hand.digitClosure = [0, 0, 0, 0, 0];
        hand.touched = [undefined, undefined, undefined, undefined, undefined];
        hand.streak = [false, false, false, false, false];
        hand.yawDeg = hand.pitchDeg = hand.rollDeg = 0;
        hand.goalCenter = [...to.center];
        hand.goalAxes = to.axes;
        hand.refCenter = [...from.center];
        hand.refAxes = from.axes;
        hand.linVel = [0, 0, 0];
        hand.resetMotionTrackers('reached', false, false, false, false);
        hand.homePlan = {
          startQ: hand.q.slice(0, 7),
          startFingers: hand.q.slice(7),
          ticks: Limb.ticks(seconds, host.hz, host.period),
          elapsed: 0,
        };
        const q = hand.jointSlots.map((i) => joints[i]);
        return { hand, start: from, goal: to, offset: [0, 0, 0], lastQ: q, lastTarget: hand.q.slice(), stable: 0, quietSettled: 0 };
      });
      return;
    }

    if (mode.law?.kind === 'policy') {
      if (!host.policyFactory) {
        this.trap('CUSTOM', 'no_policy_backend', tick, `No policy backend registered for "${mode.law.id}"`);
        return;
      }
      this.intrinsic = host.policyFactory(mode.law.id, mode.law.prompt, host.hands);
      this.receipt.status = 'running';
      this.tracks = this.hands.map((hand) => {
        const q = hand.jointSlots.map((i) => joints[i]);
        const f = hand.frame(hand.fk(q));
        return { hand, start: f, goal: f, offset: [0, 0, 0], lastQ: q, lastTarget: hand.q.slice(), stable: 0, quietSettled: 0 };
      });
      return;
    }

    this.receipt.status = 'running';
    const dt = host.period / host.hz;
    const activeHands = new Map<TeleopSide, ModeTrack>();

    // Dispatch hand objectives (base synergy / aperture / force + per-digit roles & refraction).
    const handMap = new Map<TeleopSide, HandObjective>();
    for (const h of mode.hands ?? []) handMap.set(h.side, h);

    for (const [side, hObj] of handMap) {
      const hand = host.hands[side];
      hand.freezeFingers = false;
      if (hObj.synergy !== undefined && hObj.synergy !== hand.mode) {
        const wasSyn = hand.isSynergyMode(hand.mode);
        const nowSyn = hand.isSynergyMode(hObj.synergy);
        hand.mode = hObj.synergy;
        hand.useTool(hand.toolFor(hObj.synergy));
        hand.touched = [undefined, undefined, undefined, undefined, undefined];
        hand.streak = [false, false, false, false, false];
        // Clear non-support/non-tuck trims only when switching synergy mode.
        for (const [idx] of hand.trims) {
          const d = Math.floor((idx - 7) / 4);
          if (hand.digitRoles[d] !== 'support' && hand.digitRoles[d] !== 'tuck') hand.trims.delete(idx);
        }
        if (wasSyn !== nowSyn) {
          hand.digitClosure = hand.digitClosure.map(() => (nowSyn ? hand.targetClosure * MAX_SYNERGY : hand.targetClosure));
        }
        const cur = hand.frame();
        hand.refCenter = [...cur.center];
        hand.refAxes = cur.axes;
        hand.goalCenter = [...cur.center];
        hand.goalAxes = cur.axes;
      }
      if (hObj.force !== undefined) hand.force = hObj.force;
      if (hObj.conform) {
        hand.pressOverride = hObj.conform.press ?? 0.45;
        hand.softReleaseRate = undefined;
        hand.targetClosure = clamp(hObj.conform.maxClosure ?? 1, 0, 1);
      } else {
        if (hObj.force !== undefined) hand.pressOverride = undefined;
        if (hObj.unpress) {
          const easeS = Math.max(0.05, hObj.unpress.easeS ?? 0.2);
          hand.softReleaseRate = (hand.pressOverride ?? 0.35) / easeS;
        } else {
          hand.softReleaseRate = undefined;
        }
        const closure =
          hObj.apertureM !== undefined
            ? apertureToClosure(hand, hObj.apertureM, hand.mode)
            : hObj.closure;
        if (closure !== undefined) {
          for (const [idx] of hand.trims) {
            const d = Math.floor((idx - 7) / 4);
            if (hand.digitRoles[d] !== 'support' && hand.digitRoles[d] !== 'tuck') hand.trims.delete(idx);
          }
          hand.targetClosure = clamp(closure, 0, 1);
        }
      }

      const q = hand.jointSlots.map((i) => joints[i]);
      const pose = hand.fk(q);
      const start = hand.frame(pose);
      const digitObjectives = hObj.digits ? [...hObj.digits] : [];
      if (hObj.tuckUnused) {
        const unused: Digit[] =
          hand.mode === 'tip' ? ['middle', 'ring', 'pinky'] : hand.mode === 'pinch' ? ['ring', 'pinky'] : [];
        const assigned = new Set(digitObjectives.flatMap((o) => o.digits));
        const toTuck = unused.filter((d) => !assigned.has(d));
        if (toTuck.length) digitObjectives.push({ digits: toTuck, role: 'tuck' });
      }
      let fingersPlan: ReturnType<typeof refractDigits> | undefined;
      if (digitObjectives.length) {
        // Use current commanded hand.q as base so sequential digit edits compose smoothly.
        fingersPlan = refractDigits(hand, hand.q, digitObjectives, start.axes, this.receipt.limited, true);
      }
      activeHands.set(side, {
        hand,
        start,
        goal: { center: [...hand.goalCenter], axes: hand.goalAxes },
        offset: [0, 0, 0],
        lastQ: q,
        lastTarget: hand.q.slice(),
        stable: 0,
        quietSettled: 0,
        fingers: fingersPlan,
      });
    }

    // Dispatch arm objectives (single-arm or cooperative bimanual).
    for (const arm of mode.arms ?? []) {
      if (arm.side === 'coop') {
        this.planCoopArm(arm, joints, host, dt, guardReach, guardCollision, guardStall, slipSides, activeHands);
        continue;
      }
      this.planSingleArm(arm, joints, host, dt, guardReach, guardCollision, guardStall, slipSides, activeHands);
    }

    // For hands that only had digit objectives (no arm objective), schedule a digit-only path.
    for (const [side, track] of activeHands) {
      const { hand, fingers } = track;
      const hasArm = (mode.arms ?? []).some((a) => a.side === side || a.side === 'coop');
      if (!hasArm && fingers && fingers.distance > 0) {
        const { velocityRadS, accelerationRadS2 } = hand.handLimits;
        const seconds = Math.max(
          0.25,
          (1.875 * fingers.distance) / velocityRadS,
          Math.sqrt((5.78 * fingers.distance) / accelerationRadS2),
        );
        hand.active = true;
        hand.coordinated = true;
        hand.move = undefined;
        hand.resetMotionTrackers('reached', guardReach, guardCollision, guardStall, slipSides.has(side));
        hand.path = {
          digitsOnly: true,
          requestedCenter: hand.frame().center,
          periods: Math.max(1, Math.ceil((seconds * host.hz) / host.period)),
          progress: 0,
          offset: [0, 0, 0],
          sample: () => hand.frame(),
          fingers: fingers.sample,
        };
      } else if (hasArm && fingers && hand.path) {
        const { velocityRadS, accelerationRadS2 } = hand.handLimits;
        const seconds = Math.max(
          (1.875 * fingers.distance) / velocityRadS,
          Math.sqrt((5.78 * fingers.distance) / accelerationRadS2),
        );
        hand.path.periods = Math.max(hand.path.periods, Math.ceil((seconds * host.hz) / host.period));
        hand.path.fingers = fingers.sample;
      } else if (hasArm && fingers) {
        // Apply digit trims/tucks immediately when the arm uses an arc or jointGlide (no `hand.path`).
        fingers.sample(1);
      }
    }

    // Direct 54-DOF joint-space escape hatch (smooth minimum-jerk interpolation with hardware limiters).
    if (mode.joints && Object.keys(mode.joints).length) {
      const entries: { hand: TeleopLimb; localIdx: number; start: number; delta: number }[] = [];
      let maxDelta = 0;
      for (const side of ['left', 'right'] as const) {
        const hand = host.hands[side];
        let touchedArm = false;
        let touchedHand = false;
        hand.names.forEach((name, localIdx) => {
          const val = mode.joints![name];
          if (val === undefined) return;
          const j = hand.joints[localIdx];
          const goal = clamp(val, j.lower, j.upper);
          const startVal = hand.q[localIdx];
          entries.push({ hand, localIdx, start: startVal, delta: goal - startVal });
          maxDelta = Math.max(maxDelta, Math.abs(goal - startVal));
          if (localIdx < 7) touchedArm = true;
          else touchedHand = true;
        });
        if (touchedArm || touchedHand) {
          hand.active = false; // prevent IK from overwriting direct joint interpolation
          hand.homing = false;
          hand.move = undefined;
          hand.path = undefined;
          if (touchedHand) hand.freezeFingers = true;
          if (!activeHands.has(side)) {
            const q = hand.jointSlots.map((i) => joints[i]);
            const cur = hand.frame(hand.fk(q));
            activeHands.set(side, {
              hand,
              start: cur,
              goal: cur,
              offset: [0, 0, 0],
              lastQ: q,
              lastTarget: hand.q.slice(),
              stable: 0,
              quietSettled: 0,
            });
          }
        }
      }
      const seconds = clamp(0.35 + maxDelta * 0.65, 0.35, 3.5);
      this.jointPlan = {
        entries,
        periods: Math.max(1, Math.ceil(seconds / dt)),
        progress: 0,
      };
    }

    this.tracks = [...activeHands.values()];
  }

  private planSingleArm(
    arm: ArmObjective,
    joints: number[],
    host: KernelHost,
    dt: number,
    guardReach: boolean,
    guardCollision: boolean,
    guardStall: boolean,
    slipSides: Set<TeleopSide>,
    activeHands: Map<TeleopSide, ModeTrack>,
  ) {
    const side = arm.side as TeleopSide;
    const hand = host.hands[side];
    const q = hand.jointSlots.map((i) => joints[i]);
    const pose = hand.fk(q);
    const start = hand.frame(pose);
    hand.measuredCenter = start.center;
    hand.active = true;
    hand.homing = false;
    hand.homePlan = undefined;
    hand.move = undefined;
    hand.moveS = 0;
    hand.pendingRetractM = 0;
    if (arm.profile !== undefined) hand.profile = arm.profile;
    if (arm.speed !== undefined) hand.speed = arm.speed;

    const buildCompliance = (startAxes: Axes) => {
      if (!arm.compliance) return undefined;
      const basis = basisFor(arm.compliance.frame, startAxes, host.cameraBasis);
      const ax: [boolean, boolean, boolean] = [
        arm.compliance.axes.includes('x'),
        arm.compliance.axes.includes('y'),
        arm.compliance.axes.includes('z'),
      ];
      return {
        basis,
        axes: ax,
        gain: arm.compliance.gain ?? 0.55,
        maxYieldM: arm.compliance.maxYieldM ?? 0.08,
        yielded: [0, 0, 0] as Vec3,
      };
    };

    // Absolute arc/direct `move.to`:
    if (arm.move && 'to' in arm.move) {
      const target = host.clampTarget(arm.move.to, this.receipt.limited);
      let goalAxes: Axes;
      if (arm.turn && isSemanticTurn(arm.turn)) {
        goalAxes = resolveSemanticAxes(hand, start.axes, target, arm.turn);
      } else {
        if (arm.turn && !('delta' in arm.turn) && !('rateDegS' in arm.turn)) {
          if (arm.turn.approach !== undefined) hand.approach = arm.turn.approach;
          if (arm.turn.yawDeg !== undefined) hand.yawDeg = arm.turn.yawDeg;
          if (arm.turn.pitchDeg !== undefined) hand.pitchDeg = arm.turn.pitchDeg;
          if (arm.turn.rollDeg !== undefined) hand.rollDeg = arm.turn.rollDeg;
        }
        goalAxes = hand.axesFor(hand.yawDeg, hand.pitchDeg, hand.rollDeg);
      }
      hand.goalCenter = target;
      hand.goalAxes = goalAxes;
      hand.refCenter = [...start.center];
      hand.refAxes = start.axes;
      hand.linVel = [0, 0, 0];
      hand.coordinated = false;
      hand.path = undefined;
      hand.resetMotionTrackers('reached', guardReach, guardCollision, guardStall, slipSides.has(side));
      hand.compliance = buildCompliance(start.axes);

      const useJointGlide = arm.move.path === 'joint';

      if (useJointGlide) {
        const to: Frame = { center: target, axes: hand.goalAxes };
        const solved = solveArmIK(hand, to, hand.q);
        const startQ = hand.q.slice(0, 7);
        const maxSwing = Math.max(...solved.q7.map((v, j) => Math.abs(v - startQ[j])));
        const dist = length(sub(to.center, start.center));
        const effSpeed = PROFILE_PARAMS[hand.profile].arcSpeed * hand.speed;
        const seconds = clamp(Math.max(0.55 + 1.3 * dist, 0.5 + 1.45 * maxSwing) / effSpeed, 0.45, 4.2);
        hand.jointGlide = {
          startQ,
          goalQ: solved.q7,
          ticks: Limb.ticks(seconds, host.hz, host.period),
          elapsed: 0,
        };
      } else if (arm.move.path !== 'direct') {
        const to: Frame = { center: target, axes: hand.goalAxes };
        const dist = length(sub(to.center, start.center));
        const horiz = Math.hypot(to.center[0] - start.center[0], to.center[1] - start.center[1]);
        const clearance = horiz > 0.04 ? Math.min(0.06, 0.02 + horiz * 0.12) : 0;
        const lowCut = host.tableTopM + 0.18;
        const aboveFrom = start.center[2] < lowCut ? clearance : 0;
        const overTo = to.center[2] < lowCut ? clearance : 0;
        const rawArc = arc(start.center[2], to.center[2], aboveFrom > 0 ? 0.15 : 0, aboveFrom, overTo > 0 ? 0.2 : 0, overTo);
        rawArc.apex = Math.min(rawArc.apex, Math.max(Math.min(start.center[2], to.center[2]), host.shoulderZ - 0.08));
        const effSpeed = PROFILE_PARAMS[hand.profile].arcSpeed * hand.speed;
        // Kinematics-aware joint-velocity lookahead: stretch duration on large wrist turns so joints never saturate.
        const solved = solveArmIK(hand, to, hand.q, 18);
        const maxSwing = Math.max(...solved.q7.map((v, j) => Math.abs(v - hand.q[j])));
        const seconds = clamp(Math.max(0.35 + 1.45 * dist, 0.4 + 1.25 * maxSwing) / effSpeed, 0.25, 4.5);
        const startFingers = hand.q.slice(7);
        const goalFingers = hand.fingerPosture(hand.digitClosure, hand.touched);
        hand.move = {
          start: this.modeStartTick,
          ticks: Limb.ticks(seconds, host.hz, host.period),
          from: start,
          to,
          ...rawArc,
          turnBy: 0.85,
          fingers: (s) => mix(startFingers, goalFingers, ease(Math.min(1, s / 0.5))),
          posture: hand.elbow,
          pull: 0.015,
        };
      }
      const existing = activeHands.get(side);
      activeHands.set(side, {
        hand,
        start,
        goal: { center: arm.move.to, axes: hand.goalAxes },
        offset: [0, 0, 0],
        lastQ: q,
        lastTarget: hand.q.slice(),
        stable: 0,
        quietSettled: 0,
        fingers: existing?.fingers,
      });
      return;
    }

    // World-axis SE(3) orbit around an arbitrary pivot (hinged lids, doors, cup lip pouring, levers).
    if (arm.move && 'orbit' in arm.move) {
      const { pivot, axis, angleDeg } = arm.move.orbit;
      const angleRad = angleDeg * DEG;
      const sampleRaw = (u: number): Frame => orbitFrame(start, pivot, axis, angleRad * u);
      const endRaw = sampleRaw(1);
      const radius = length(sub(start.center, pivot));
      const arcDist = radius * Math.abs(angleRad);
      const p = PROFILE_PARAMS[hand.profile];
      const solved = solveArmIK(hand, endRaw, hand.q, 20);
      const maxSwing = Math.max(...solved.q7.map((v, j) => Math.abs(v - hand.q[j])));
      const dur = clamp(
        Math.max(
          0.4,
          (1.875 * arcDist) / (p.vMax * hand.speed),
          (1.875 * Math.abs(angleRad)) / (p.wMax * DEG * hand.speed),
          (1.875 * maxSwing) / (1.4 * hand.speed),
        ),
        0.35,
        5.5,
      );
      const constrain = (c: Vec3) => host.clampTarget(c, this.receipt.limited);
      hand.coordinated = true;
      hand.goalCenter = constrain(endRaw.center);
      hand.goalAxes = endRaw.axes;
      hand.refCenter = [...start.center];
      hand.refAxes = start.axes;
      hand.linVel = [0, 0, 0];
      hand.resetMotionTrackers('reached', guardReach, guardCollision, guardStall, slipSides.has(side));
      hand.compliance = buildCompliance(start.axes);
      hand.path = {
        digitsOnly: false,
        requestedCenter: endRaw.center,
        periods: Math.max(1, Math.ceil(dur / dt)),
        progress: 0,
        offset: [0, 0, 0],
        sample: (u) => {
          const f = sampleRaw(u);
          return { center: constrain(f.center), axes: f.axes };
        },
      };
      const existing = activeHands.get(side);
      activeHands.set(side, {
        hand,
        start,
        goal: endRaw,
        offset: [0, 0, 0],
        lastQ: q,
        lastTarget: hand.q.slice(),
        stable: 0,
        quietSettled: 0,
        fingers: existing?.fingers,
      });
      return;
    }

    // Relative pivot-based coordinated quintic path (unifies delta translation + wrist/anchor turn).
    const r = pose.rotation;
    const wristAxes = [0, 1, 2].map((i) => [r[i], r[i + 3], r[i + 6]]) as Axes;
    const offset = resolveAnchorOffset(hand, pose, arm.anchor);
    const basis = basisFor(arm.frame, start.axes, host.cameraBasis);
    const travel: Vec3 =
      arm.move && 'delta' in arm.move
        ? world(basis, arm.move.delta)
        : arm.move && 'velocity' in arm.move
          ? scale(world(basis, arm.move.velocity), 0.3)
          : [0, 0, 0];

    let angle = 0;
    let rotation = (_u: number) => start.axes;
    if (arm.turn && 'delta' in arm.turn) {
      const d = arm.turn.delta;
      const x = -hand.sign * (d.bendDeg ?? 0) * DEG;
      const y = (d.swayDeg ?? 0) * DEG;
      const z = hand.sign * (d.twistDeg ?? 0) * DEG;
      const toolInWrist = start.axes.map((a) => local(wristAxes, a)) as Axes;
      angle = Math.abs(x) + Math.abs(y) + Math.abs(z);
      rotation = (u) => turned(turned(wristAxes, turned(rotZ(z * u), turned(rotX(x * u), rotY(y * u)))), toolInWrist);
    } else if (arm.turn && isSemanticTurn(arm.turn)) {
      const goalAxes = resolveSemanticAxes(hand, start.axes, add(start.center, travel), arm.turn);
      angle = axesAngleRad(start.axes, goalAxes);
      rotation = (u) => stepAxes(start.axes, goalAxes, angle * u);
    } else if (arm.turn && !('rateDegS' in arm.turn)) {
      if (arm.turn.approach !== undefined) hand.approach = arm.turn.approach;
      if (arm.turn.yawDeg !== undefined) hand.yawDeg = arm.turn.yawDeg;
      if (arm.turn.pitchDeg !== undefined) hand.pitchDeg = arm.turn.pitchDeg;
      if (arm.turn.rollDeg !== undefined) hand.rollDeg = arm.turn.rollDeg;
      const goalAxes = hand.axesFor(hand.yawDeg, hand.pitchDeg, hand.rollDeg);
      angle = axesAngleRad(start.axes, goalAxes);
      rotation = (u) => stepAxes(start.axes, goalAxes, angle * u);
    }

    const pivotStart = at(start, offset);
    const spiral = arm.move && 'delta' in arm.move ? arm.move.spiralSearch : undefined;
    const spiralRadius = spiral?.radiusM ?? 0.006;
    const spiralFreq = spiral?.freqHz ?? 1.2;
    const p = PROFILE_PARAMS[hand.profile];
    const dist = length(travel) + length(offset) * angle;
    const dur = Math.max(
      spiral ? 1.4 : 0.35,
      (1.875 * dist) / (p.vMax * hand.speed),
      (1.875 * angle) / (p.wMax * DEG * hand.speed),
      Math.sqrt((5.78 * dist + 1.875 ** 2 * angle ** 2 * length(offset)) / (p.aMax * hand.speed)),
      Math.sqrt((5.78 * angle + 1.875 ** 2 * angle ** 2) / (p.alphaMax * DEG * hand.speed)),
    );
    const sampleRaw = (u: number): Frame => {
      const axes = rotation(u);
      const center = sub(add(pivotStart, scale(travel, u)), world(axes, offset));
      if (spiral && u > 0.02 && u < 0.98) {
        const envelope = Math.sin(Math.PI * u);
        const theta = (2 * Math.PI * spiralFreq * dur * u) % (2 * Math.PI);
        const [c, s] = cosSin(theta);
        center[0] += spiralRadius * envelope * c;
        center[1] += spiralRadius * envelope * s;
      }
      return { center, axes };
    };
    const endRaw = sampleRaw(1);
    const constrain = (c: Vec3) => host.clampTarget(c, this.receipt.limited);
    hand.coordinated = true;
    hand.goalCenter = constrain(endRaw.center);
    hand.goalAxes = endRaw.axes;
    hand.refCenter = [...start.center];
    hand.refAxes = start.axes;
    hand.linVel = [0, 0, 0];
    hand.resetMotionTrackers('reached', guardReach, guardCollision, guardStall, slipSides.has(side));
    hand.compliance = buildCompliance(start.axes);

    const path: Path = {
      digitsOnly: false,
      requestedCenter: endRaw.center,
      periods: Math.max(1, Math.ceil(dur / dt)),
      progress: 0,
      offset,
      sample: (u) => {
        const f = sampleRaw(u);
        return { center: constrain(f.center), axes: f.axes };
      },
    };
    hand.path = path;

    const existing = activeHands.get(side);
    activeHands.set(side, {
      hand,
      start,
      goal: endRaw,
      offset,
      lastQ: q,
      lastTarget: hand.q.slice(),
      stable: 0,
      quietSettled: 0,
      fingers: existing?.fingers,
    });
  }

  private planCoopArm(
    arm: ArmObjective,
    joints: number[],
    host: KernelHost,
    dt: number,
    guardReach: boolean,
    guardCollision: boolean,
    guardStall: boolean,
    slipSides: Set<TeleopSide>,
    activeHands: Map<TeleopSide, ModeTrack>,
  ) {
    const left = host.hands.left;
    const right = host.hands.right;
    const qL = left.jointSlots.map((i) => joints[i]);
    const qR = right.jointSlots.map((i) => joints[i]);
    const startL = left.frame(left.fk(qL));
    const startR = right.frame(right.fk(qR));
    const mid = scale(add(startL.center, startR.center), 0.5);

    const basis = basisFor(arm.frame, IDENTITY_AXES, host.cameraBasis);
    const travel: Vec3 =
      arm.move && 'to' in arm.move
        ? sub(arm.move.to, mid)
        : arm.move && 'delta' in arm.move
          ? world(basis, arm.move.delta)
          : [0, 0, 0];

    const d = arm.turn && 'delta' in arm.turn ? arm.turn.delta : {};
    const rx = (d.bendDeg ?? 0) * DEG;
    const ry = (d.swayDeg ?? 0) * DEG;
    const rz = (d.twistDeg ?? 0) * DEG;
    const angle = Math.abs(rx) + Math.abs(ry) + Math.abs(rz);
    const rotMat = (u: number): Axes => turned(rotZ(rz * u), turned(rotY(ry * u), rotX(rx * u)));
    const turnVec = (u: number, v: Vec3): Vec3 => world(rotMat(u), v);
    const turnAxes = (u: number, ax: Axes): Axes => turned(rotMat(u), ax);

    const profile = arm.profile ?? 'slow';
    const speed = arm.speed ?? 1;
    const p = PROFILE_PARAMS[profile];
    const lever = length(sub(startL.center, mid));
    const dist = length(travel) + lever * angle;
    const dur = Math.max(0.4, (1.875 * dist) / (p.vMax * speed), (1.875 * angle) / (p.wMax * DEG * speed));
    const periods = Math.max(1, Math.ceil(dur / dt));
    const constrain = (c: Vec3) => host.clampTarget(c, this.receipt.limited);

    for (const side of ['left', 'right'] as const) {
      const hand = host.hands[side];
      const start = side === 'left' ? startL : startR;
      const q = side === 'left' ? qL : qR;
      hand.active = true;
      hand.coordinated = true;
      hand.homing = false;
      hand.move = undefined;
      hand.profile = profile;
      hand.speed = speed;
      const endPair = computeCoopFramePair(startL, startR, travel, turnVec, turnAxes, 1);
      const endFrame = side === 'left' ? endPair.left : endPair.right;
      hand.goalCenter = constrain(endFrame.center);
      hand.goalAxes = endFrame.axes;
      hand.refCenter = [...start.center];
      hand.refAxes = start.axes;
      hand.resetMotionTrackers('reached', guardReach, guardCollision, guardStall, slipSides.has(side));
      hand.path = {
        digitsOnly: false,
        requestedCenter: endFrame.center,
        periods,
        progress: 0,
        offset: [0, 0, 0],
        sample: (u) => {
          const pair = computeCoopFramePair(startL, startR, travel, turnVec, turnAxes, u);
          const f = side === 'left' ? pair.left : pair.right;
          return { center: constrain(f.center), axes: f.axes };
        },
      };
      const existing = activeHands.get(side);
      activeHands.set(side, {
        hand,
        start,
        goal: endFrame,
        offset: [0, 0, 0],
        lastQ: q,
        lastTarget: hand.q.slice(),
        stable: 0,
        quietSettled: 0,
        fingers: existing?.fingers,
      });
    }
  }

  // Called on EVERY physics tick (600 Hz) to catch instant contacts, support loss, and timeouts.
  samplePhysics(tick: number, host: KernelHost) {
    if (isExecutionTerminal(this.receipt) || this.pendingTransition) return;

    // 1. Check support invariants at physics rate.
    for (const sg of this.supportGuards) {
      const lost = sg.guard.sample(host.period);
      this.receipt.supportSatisfied = sg.guard.supported;
      if (lost === 'support_lost') {
        this.trap('SUPPORT_LOST', 'support_lost', tick, `${sg.side} lost required support contact`);
        return;
      }
    }

    // 2. Check contact transitions at physics rate.
    for (const w of this.contactWatchers) {
      const hand = host.hands[w.side];
      const watchList = w.digits ?? [...digits];
      for (const d of watchList) {
        const idx = digits.indexOf(d);
        if (!w.previous[idx] && hand.fresh[idx]) {
          this.receipt.contactDigit = d;
          this.pendingTransition = { target: w.target, outcome: 'contact', contactDigit: d };
          return;
        }
        w.previous[idx] = hand.fresh[idx];
      }
    }

    // 3. Check explicit timeout transitions or mode deadline.
    const elapsedS = (tick - this.modeStartTick) / host.hz;
    for (const tr of this.activeMode.on ?? []) {
      if (tr.when.kind === 'timeout' && elapsedS >= tr.when.seconds) {
        this.pendingTransition = { target: tr.to, outcome: 'timeout' };
        return;
      }
    }
    if (tick >= this.modeDeadline) {
      this.trap('TIMEOUT', 'timeout', tick, `Mode "${this.activeModeName}" exceeded ${this.activeMode.timeoutS ?? 8}s`);
    }
  }

  // Called on control ticks (60 Hz) after driveHand updates joints.
  observeControl(tick: number, joints: number[], dt: number, host: KernelHost, targets?: Record<string, number>) {
    if (isExecutionTerminal(this.receipt)) return;

    if (this.intrinsic && targets) {
      const out = this.intrinsic.step(tick, joints, dt);
      if (out) Object.assign(targets, out);
    }

    if (this.jointPlan) {
      this.jointPlan.progress = Math.min(this.jointPlan.periods, this.jointPlan.progress + 1);
      const w = ease(this.jointPlan.progress / this.jointPlan.periods);
      for (const e of this.jointPlan.entries) {
        const val = e.start + w * e.delta;
        e.hand.q[e.localIdx] = val;
        if (e.localIdx >= 7) e.hand.trims.set(e.localIdx, val);
        if (targets) targets[e.hand.names[e.localIdx]] = val;
      }
    }

    // Apply any transition latched on physics ticks cleanly at this control boundary.
    if (this.pendingTransition) {
      const pt = this.pendingTransition;
      this.pendingTransition = undefined;
      this.applyTransition(pt.target, pt.outcome, tick, joints, host);
      return;
    }

    const mode = this.activeMode;
    let ready = true;
    let stable = true;
    let failure: string | undefined;
    let blockedDetail: string | undefined;

    for (const track of this.tracks) {
      const { hand, start, offset } = track;
      const q = hand.jointSlots.map((i) => joints[i]);
      const measured = hand.frame(hand.fk(q));
      const p = at(measured, offset);
      const effectiveGoalCenter = hand.compliance ? add(track.goal.center, hand.compliance.yielded) : track.goal.center;
      const remainingM = length(sub(at({ center: effectiveGoalCenter, axes: track.goal.axes }, offset), p));
      const targetErrorM =
        this.receipt.limited.includes('workspace') || hand.compliance
          ? length(sub(at({ center: hand.goalCenter, axes: track.goal.axes }, offset), p))
          : remainingM;
      const remainingDeg = axesAngleRad(measured.axes, track.goal.axes) / DEG;
      const fingerErrorDeg = track.fingers?.errorDeg(q);
      this.receipt.progress[hand.side] = {
        deltaM: sub(p, at(start, offset)),
        remainingM,
        remainingDeg,
        ...(fingerErrorDeg !== undefined && { fingerErrorDeg }),
      };

      const quiet = q.every((v, i) => Math.abs(v - track.lastQ[i]) <= dt * 1.5 * DEG);
      const targetStill = hand.q.every((v, i) => Math.abs(v - track.lastTarget[i]) < 1e-5);
      track.lastTarget = hand.q.slice();
      track.lastQ = q;

      const isStop = mode.law?.kind === 'stop';
      const why = hand.stopReason;
      if (!isStop && why !== 'moving' && why !== 'reached' && why !== 'idle') failure = why;

      const hasArm = (mode.arms ?? []).some((a) => a.side === hand.side || a.side === 'coop');
      const plannerDone = !hand.path && !hand.move && !hand.homing && !hand.jointGlide;
      const jointDone = !this.jointPlan || this.jointPlan.progress >= this.jointPlan.periods;
      const armTight = !hasArm || (why !== 'moving' && targetErrorM <= 0.005 && remainingDeg <= 1.8);
      const fingerOk = (fingerErrorDeg ?? 0) <= 2.2;

      // Track static equilibrium after the planner has finished commanding motion.
      if (!isStop && hasArm && plannerDone && jointDone && fingerOk && quiet && targetStill) {
        track.quietSettled++;
      } else {
        track.quietSettled = 0;
      }

      // Allow larger elastic impedance sag when holding/carrying heavy objects or pushing with flat blade/cup/hook.
      const loadBearing = hand.held || hand.mode === 'cup' || hand.mode === 'hook' || hand.mode === 'blade';
      const eqPosM = loadBearing ? 0.026 : 0.014;
      const eqDeg = loadBearing ? 6.0 : 4.5;

      // 1) Gravity sag / contact compliance / wrist-limit equilibrium residual (0.30s still after planner done).
      const armLoadedEquilibrium =
        hasArm && track.quietSettled >= 18 && targetErrorM <= eqPosM && remainingDeg <= eqDeg;
      // 2) Sustained rigid blockage after planner ends (>= 0.60s completely still beyond equilibrium band):
      //    with compliance enabled, settle cleanly; otherwise surface STALL instead of idling 8s to TIMEOUT.
      const armBlocked = hasArm && track.quietSettled >= 36 && (targetErrorM > eqPosM || remainingDeg > eqDeg);
      if (armBlocked && !hand.compliance) {
        failure = 'stall';
        blockedDetail = `blocked at ${(targetErrorM * 1000).toFixed(1)}mm / ${remainingDeg.toFixed(1)}deg`;
      }

      const achieved = isStop || (jointDone && (armTight || armLoadedEquilibrium || (armBlocked && !!hand.compliance)) && fingerOk);
      track.stable = achieved && quiet && targetStill ? track.stable + 1 : 0;
      if (armLoadedEquilibrium || (armBlocked && hand.compliance)) {
        track.stable = Math.max(track.stable, 3);
        if (loadBearing) {
          // Keep commanded arm posture holding the load so gravity doesn't drop it when marking reached.
          hand.path = undefined;
          hand.move = undefined;
          hand.jointGlide = undefined;
          hand.stopReason = 'reached';
          hand.stopDetail = undefined;
        } else {
          hand.haltAt(measured.center, 'reached');
        }
      }
      ready &&= achieved;
      stable &&= track.stable >= 3;
    }

    if (failure) {
      const detail = blockedDetail ?? host.hands[this.tracks[0].hand.side].stopDetail;
      if (blockedDetail) {
        for (const tr of this.tracks) tr.hand.haltAt(tr.hand.frame(tr.hand.fk(tr.hand.jointSlots.map((i) => joints[i]))).center, 'stall', blockedDetail);
      }
      this.trap(stopReasonToTrap(failure), failure, tick, detail);
      return;
    }

    // Check held / released transitions on control ticks.
    for (const tr of mode.on ?? []) {
      if (tr.when.kind === 'held' && host.hands[tr.when.side].held) {
        this.applyTransition(tr.to, 'held', tick, joints, host);
        return;
      }
      if (tr.when.kind === 'released') {
        const h = host.hands[tr.when.side];
        const targetSyn = h.isSynergyMode() ? h.targetClosure * MAX_SYNERGY : h.targetClosure;
        const openEnough = !h.contact && h.activeDigits().every((d) => Math.abs(h.digitClosure[d] - targetSyn) < 0.22);
        if (openEnough) {
          this.applyTransition(tr.to, 'released', tick, joints, host);
          return;
        }
      }
    }

    if (stable || this.intrinsic?.done?.()) {
      if (mode.law?.kind === 'stop') {
        this.finish('stopped', tick);
        return;
      }
      const reachedTr = (mode.on ?? []).find((t) => t.when.kind === 'reached');
      if (reachedTr) {
        this.applyTransition(reachedTr.to, 'reached', tick, joints, host);
        return;
      }
      const clipped = this.receipt.limited.some((name) => name !== 'jointRate');
      this.finish(clipped ? 'limited' : 'reached', tick);
      return;
    }

    if (mode.law?.kind !== 'stop') {
      this.receipt.status = ready ? 'settling' : 'running';
    }
  }

  private applyTransition(target: TransitionTarget, outcome: string, tick: number, joints: number[], host: KernelHost) {
    const cur = this.receipt.modeHistory[this.receipt.modeHistory.length - 1];
    if (cur) {
      cur.endTick = tick;
      cur.outcome = outcome;
    }
    // Release active paths cleanly before entering the next mode or finishing.
    for (const hand of this.hands) {
      hand.coordinated = false;
      hand.path = undefined;
      hand.move = undefined;
    }
    if ('done' in target) {
      const clipped = outcome === 'reached' && this.receipt.limited.some((n) => n !== 'jointRate');
      this.finish(clipped ? 'limited' : outcome, tick);
    } else if ('trap' in target) {
      this.trap(target.trap, target.trap.toLowerCase(), tick, target.message);
    } else {
      if (cur) cur.nextMode = target.mode;
      this.enterMode(target.mode, tick, joints, host);
    }
  }

  finish(reason: string, tick: number) {
    const cur = this.receipt.modeHistory[this.receipt.modeHistory.length - 1];
    if (cur && cur.endTick === undefined) {
      cur.endTick = tick;
      cur.outcome = reason;
    }
    for (const hand of this.hands) {
      hand.coordinated = false;
      hand.path = undefined;
      if (reason === 'contact') hand.haltAt(hand.frame().center, 'contact', this.receipt.contactDigit);
      else if (reason === 'reached' || reason === 'held' || reason === 'released') {
        if (hand.stopReason === 'moving') hand.haltAt(hand.frame().center, 'reached');
      }
    }
    this.receipt.status = 'done';
    this.receipt.reason = reason;
    this.receipt.endTick = tick;
  }

  trap(code: TrapCode, reason: string, tick: number, detail?: string) {
    const cur = this.receipt.modeHistory[this.receipt.modeHistory.length - 1];
    if (cur && cur.endTick === undefined) {
      cur.endTick = tick;
      cur.outcome = `trap:${code}`;
    }
    for (const hand of this.hands) {
      hand.coordinated = false;
      hand.path = undefined;
      hand.freezeFingers = true;
      if (hand.stopReason === 'moving' || hand.homing) {
        hand.haltAt(hand.frame().center, code === 'USER_STOP' ? 'stopped' : 'stopped', detail);
      }
    }
    this.receipt.status = 'trapped';
    this.receipt.reason = reason;
    this.receipt.endTick = tick;
    this.receipt.trap = {
      code,
      mode: this.activeModeName,
      tick,
      ...(detail !== undefined && { detail }),
      ...(this.receipt.contactDigit !== undefined && { contactDigit: this.receipt.contactDigit }),
      ...(this.receipt.supportSatisfied !== undefined && { supportSatisfied: this.receipt.supportSatisfied }),
    };
  }
}
