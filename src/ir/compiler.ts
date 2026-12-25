import type { Vec3 } from '../sim/contract';
import { InputError } from '../sim/contract';
import { digits, type Digit, type TeleopSide } from '../task/manipulation/action';
import type { TeleopLimb } from '../task/manipulation/hand';
import type { Kinematics } from '../task/manipulation/kinematics';
import { DEG, PROFILE_PARAMS, axesAngleRad, local, rotX, rotY, rotZ, world } from '../task/manipulation/motion';
import {
  apertureToClosure,
  isSemanticTurn,
  refractDigits,
  resolveAnchorOffset,
  resolveSemanticAxes,
  solveArmIK,
} from '../task/manipulation/posture';
import { add, clamp, length, scale, sub, turned, type Axes, type Frame } from '../task/teachers/limb';
import {
  readManipulationIR,
  type ArmObjective,
  type ControlMode,
  type Diagnostic,
  type DigitRole,
  type HandObjective,
  type Invariant,
  type ManipulationIR,
} from './schema';

export interface CompileContext {
  hands: Record<TeleopSide, TeleopLimb>;
  ik: Kinematics;
  joints: number[];
  cameraBasis: Axes;
  clampTarget: (center: Vec3, limited?: string[]) => Vec3;
  dt: number;
  project?: (u: number, v: number, heightAboveTableM: number) => Vec3 | undefined;
}

export interface CompiledModePreview {
  side: TeleopSide;
  start: Frame;
  end: Frame;
  limited: string[];
  slots: number[];
}

export interface CompiledProgram {
  ir: ManipulationIR;
  resolvedModes: Record<string, ControlMode>;
  sides: TeleopSide[];
  estimatedDurationS: number;
  diagnostics: Diagnostic[];
  ok: boolean;
  // Final simulated joint array for Ghost visualization (isolated FK, never touches physics).
  previewJoints: number[];
  previewHands: Partial<Record<TeleopSide, CompiledModePreview>>;
  resolvedCenters: Record<string, Vec3>;
}

const IDENTITY_AXES: Axes = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1],
];

function basisForFrame(
  frame: ArmObjective['frame'],
  handAxes: Axes,
  cameraBasis: Axes,
): Axes {
  if (frame === 'camera') return cameraBasis;
  if (frame === 'hand' || frame === 'anchor') return handAxes;
  return IDENTITY_AXES;
}

function rotateLocal(wristAxes: Axes, handSign: number, delta: { bendDeg?: number; swayDeg?: number; twistDeg?: number }, u: number): Axes {
  const x = -handSign * (delta.bendDeg ?? 0) * DEG * u;
  const y = (delta.swayDeg ?? 0) * DEG * u;
  const z = handSign * (delta.twistDeg ?? 0) * DEG * u;
  return turned(wristAxes, turned(rotZ(z), turned(rotX(x), rotY(y))));
}

function modeSides(mode: ControlMode): TeleopSide[] {
  const set = new Set<TeleopSide>();
  if (mode.law && (mode.law.kind === 'home' || mode.law.kind === 'stop')) {
    if (mode.law.side === 'both') {
      set.add('left');
      set.add('right');
    } else {
      set.add(mode.law.side);
    }
  }
  for (const arm of mode.arms ?? []) {
    if (arm.side === 'coop') {
      set.add('left');
      set.add('right');
    } else {
      set.add(arm.side);
    }
  }
  for (const hand of mode.hands ?? []) set.add(hand.side);
  for (const jName of Object.keys(mode.joints ?? {})) {
    if (jName.startsWith('left') || jName.startsWith('l_')) set.add('left');
    if (jName.startsWith('right') || jName.startsWith('r_')) set.add('right');
  }
  return [...set];
}

// Robotic LLVM 4-pass compiler:
//   Pass 1: CFG & semantic verification (modes, transitions, roles, bounds)
//   Pass 2: Isolated kinematic dry-run & CBF clearance pre-check
//   Pass 3: Mandatory kernel safety invariant injection
//   Pass 4: Target lowering (rokae-wuji-v2) -> CompiledProgram
export function compileIR(input: unknown, ctx: CompileContext): CompiledProgram {
  const diagnostics: Diagnostic[] = [];
  let ir: ManipulationIR;
  try {
    ir = readManipulationIR(input);
  } catch (err) {
    const msg = err instanceof InputError || err instanceof Error ? err.message : String(err);
    return {
      ir: { format: 'ymir-ir@1', entry: 'invalid', modes: {} },
      resolvedModes: {},
      sides: [],
      estimatedDurationS: 0,
      diagnostics: [{ severity: 'error', code: 'E_SCHEMA', message: msg }],
      ok: false,
      previewJoints: ctx.joints.slice(),
      previewHands: {},
      resolvedCenters: {},
    };
  }

  // Pass 1: Structural, CFG, and physical semantics verification.
  const allSides = new Set<TeleopSide>();
  for (const [modeName, mode] of Object.entries(ir.modes)) {
    const hasContent = Boolean(
      mode.arms?.length || mode.hands?.length || (mode.joints && Object.keys(mode.joints).length) || mode.law,
    );
    if (!hasContent) {
      diagnostics.push({
        severity: 'error',
        code: 'E_EMPTY_MODE',
        mode: modeName,
        message: `Mode "${modeName}" has no arm objectives, hand objectives, or control law`,
      });
    }

    const armSides = new Set<string>();
    for (const arm of mode.arms ?? []) {
      if (armSides.has(arm.side)) {
        diagnostics.push({
          severity: 'error',
          code: 'E_DUPLICATE_ARM',
          mode: modeName,
          message: `Arm "${arm.side}" is commanded more than once in mode "${modeName}"`,
        });
      }
      armSides.add(arm.side);
    }
    if (armSides.has('coop') && armSides.size > 1) {
      diagnostics.push({
        severity: 'error',
        code: 'E_COOP_CONFLICT',
        mode: modeName,
        message: `Cooperative bimanual arm ("coop") cannot be combined with individual arm objectives in "${modeName}"`,
      });
    }

    const handSides = new Set<TeleopSide>();
    for (const hand of mode.hands ?? []) {
      if (handSides.has(hand.side)) {
        diagnostics.push({
          severity: 'error',
          code: 'E_DUPLICATE_HAND',
          mode: modeName,
          message: `Hand "${hand.side}" is commanded more than once in mode "${modeName}"`,
        });
      }
      handSides.add(hand.side);

      const seenDigits = new Map<Digit, DigitRole | undefined>();
      for (const group of hand.digits ?? []) {
        for (const d of group.digits) {
          if (seenDigits.has(d)) {
            diagnostics.push({
              severity: 'error',
              code: 'E_DUPLICATE_DIGIT',
              mode: modeName,
              message: `Digit "${d}" on ${hand.side} hand is assigned more than once in mode "${modeName}"`,
            });
          }
          seenDigits.set(d, group.role);
        }
      }
    }

    // Check support invariants and conflict with probe contact transitions.
    const probeDigitsBySide: Record<TeleopSide, Set<Digit>> = { left: new Set(), right: new Set() };
    for (const tr of mode.on ?? []) {
      if ('mode' in tr.to && !Object.hasOwn(ir.modes, tr.to.mode)) {
        diagnostics.push({
          severity: 'error',
          code: 'E_DANGLING_MODE',
          mode: modeName,
          message: `Transition in "${modeName}" targets undefined mode "${tr.to.mode}"`,
        });
      }
      if (tr.when.kind === 'contact' && tr.when.digits) {
        for (const d of tr.when.digits) probeDigitsBySide[tr.when.side].add(d);
      }
    }
    for (const inv of mode.while ?? []) {
      if (inv.kind === 'support') {
        if (inv.min > inv.of.length) {
          diagnostics.push({
            severity: 'error',
            code: 'E_INVALID_SUPPORT',
            mode: modeName,
            message: `Support invariant min (${inv.min}) exceeds candidate count (${inv.of.length})`,
          });
        }
        if (inv.all?.some((d) => inv.of.includes(d))) {
          diagnostics.push({
            severity: 'error',
            code: 'E_OVERLAPPING_SUPPORT',
            mode: modeName,
            message: `Support invariant "all" and "of" digit groups must be disjoint`,
          });
        }
        const allSupport = [...(inv.all ?? []), ...inv.of];
        for (const d of allSupport) {
          if (probeDigitsBySide[inv.side].has(d)) {
            diagnostics.push({
              severity: 'error',
              code: 'E_ROLE_CONFLICT',
              mode: modeName,
              message: `Digit "${d}" on ${inv.side} hand cannot be both support invariant and contact probe trigger`,
            });
          }
        }
      }
    }

    for (const s of modeSides(mode)) allSides.add(s);
  }

  // Pass 2 & Pass 3 & Pass 4: Dry-run nominal chain, inject safety, lower targets.
  const resolvedModes: Record<string, ControlMode> = {};
  const resolvedCenters: Record<string, Vec3> = {};
  const simJoints = ctx.joints.slice();
  const previewHands: Partial<Record<TeleopSide, CompiledModePreview>> = {};
  let estimatedDurationS = 0;

  // Traverse modes in nominal execution order starting from entry (plus any unreachable modes for checking).
  const order: string[] = [];
  const visited = new Set<string>();
  let cursor: string | undefined = ir.entry;
  while (cursor && Object.hasOwn(ir.modes, cursor) && !visited.has(cursor)) {
    visited.add(cursor);
    order.push(cursor);
    const m: ControlMode = ir.modes[cursor];
    const next = m.on?.find((t) => 'mode' in t.to)?.to;
    cursor = next && 'mode' in next ? next.mode : undefined;
  }
  for (const name of Object.keys(ir.modes)) {
    if (!visited.has(name)) order.push(name);
  }

  for (const modeName of order) {
    const raw = structuredClone(ir.modes[modeName]);

    // Pass 3: Safety Injection — default kernel guards unless explicitly overridden.
    const invariants: Invariant[] = raw.while ? [...raw.while] : [];
    const hasKind = (k: Invariant['kind']) => invariants.some((i) => i.kind === k);
    if (!raw.law || raw.law.kind === 'posture_qp' || raw.law.kind === 'policy') {
      if (!hasKind('no_collision')) invariants.push({ kind: 'no_collision', enabled: true });
      if (!hasKind('within_reach')) invariants.push({ kind: 'within_reach', enabled: true });
      if (!hasKind('no_stall')) invariants.push({ kind: 'no_stall', enabled: true });
    }
    raw.while = invariants;
    raw.timeoutS ??= 8;

    // Pass 4 & Pass 2: Lower pixel raycasts + apertureM + dry-run workspace & collision checks.
    let modeDurationS = 0.35;
    for (const arm of raw.arms ?? []) {
      if (arm.move && 'orbit' in arm.move) {
        const ax = arm.move.orbit.axis;
        if (Math.hypot(ax[0], ax[1], ax[2]) < 1e-4) {
          diagnostics.push({
            severity: 'error',
            code: 'E_INVALID_ORBIT_AXIS',
            mode: modeName,
            message: `Orbit axis on ${arm.side} arm must be non-zero`,
          });
        }
      }
      if (arm.move && 'pixel' in arm.move) {
        if (!ctx.project) {
          diagnostics.push({
            severity: 'error',
            code: 'E_NO_CAMERA_PROJECTOR',
            mode: modeName,
            message: 'Pixel target requires calibrated camera projection in compile context',
          });
        } else {
          const hit = ctx.project(arm.move.pixel[0], arm.move.pixel[1], arm.move.heightAboveTableM);
          if (!hit) {
            diagnostics.push({
              severity: 'error',
              code: 'E_PIXEL_RAYCAST',
              mode: modeName,
              message: `Could not raycast pixel [${arm.move.pixel.join(', ')}] onto height ${arm.move.heightAboveTableM} m`,
            });
          } else {
            resolvedCenters[`${modeName}:${arm.side}`] = hit;
            arm.move = { to: hit, path: arm.move.path ?? 'arc' };
          }
        }
      }
      // Pass 4: Lower 2D pixel target inside `turn.tiltToward.target` into world 3D table coordinates.
      if (arm.turn && isSemanticTurn(arm.turn) && arm.turn.tiltToward && arm.turn.tiltToward.target.length === 2) {
        const px = arm.turn.tiltToward.target;
        if (!ctx.project) {
          diagnostics.push({
            severity: 'error',
            code: 'E_NO_CAMERA_PROJECTOR',
            mode: modeName,
            message: 'tiltToward pixel target requires calibrated camera projection in compile context',
          });
        } else {
          const hit = ctx.project(px[0], px[1], 0);
          if (!hit) {
            diagnostics.push({
              severity: 'error',
              code: 'E_PIXEL_RAYCAST',
              mode: modeName,
              message: `Could not raycast tiltToward pixel [${px.join(', ')}] onto table`,
            });
          } else {
            resolvedCenters[`${modeName}:${arm.side}:tiltToward`] = hit;
            arm.turn.tiltToward.target = hit;
          }
        }
      }

      const targetSides: TeleopSide[] = arm.side === 'coop' ? ['left', 'right'] : [arm.side];
      const profile = arm.profile ?? 'normal';
      const p = PROFILE_PARAMS[profile];
      const speed = arm.speed ?? 1;

      for (const side of targetSides) {
        const hand = ctx.hands[side];
        const qHand = hand.jointSlots.map((idx) => simJoints[idx]);
        const pose = hand.fk(qHand);
        const startFrame = hand.frame(pose);
        const r = pose.rotation;
        const wristAxes = [0, 1, 2].map((i) => [r[i], r[i + 3], r[i + 6]]) as Axes;
        const offset = resolveAnchorOffset(hand, pose, arm.anchor);
        const basis = basisForFrame(arm.frame, startFrame.axes, ctx.cameraBasis);
        const limited: string[] = [];

        let travel: Vec3 = [0, 0, 0];
        let angleRad = 0;
        let endAxes = startFrame.axes;
        let endCenter = startFrame.center;

        if (arm.move) {
          if ('to' in arm.move) {
            const clamped = ctx.clampTarget(arm.move.to, limited);
            if (limited.includes('workspace')) {
              const miss = length(sub(arm.move.to, clamped));
              diagnostics.push({
                severity: 'warning',
                code: 'W_WORKSPACE_CLIPPED',
                mode: modeName,
                marginM: Math.round(miss * 1000) / 1000,
                message: `Target on ${side} arm exceeds workspace by ${(miss * 1000).toFixed(1)} mm and will be clipped`,
              });
            }
            travel = sub(clamped, startFrame.center);
            endCenter = clamped;
            endAxes = hand.axesFor(hand.yawDeg, hand.pitchDeg, hand.rollDeg);
          } else if ('delta' in arm.move) {
            travel = world(basis, arm.move.delta);
          } else if ('velocity' in arm.move) {
            travel = scale(world(basis, arm.move.velocity), 0.25);
          }
        }

        if (arm.turn) {
          if ('delta' in arm.turn) {
            const d = arm.turn.delta;
            angleRad = (Math.abs(d.bendDeg ?? 0) + Math.abs(d.swayDeg ?? 0) + Math.abs(d.twistDeg ?? 0)) * DEG;
            const toolInWrist = startFrame.axes.map((a) => local(wristAxes, a)) as Axes;
            endAxes = turned(rotateLocal(wristAxes, hand.sign, d, 1), toolInWrist);
          } else if (isSemanticTurn(arm.turn)) {
            endAxes = resolveSemanticAxes(hand, startFrame.axes, endCenter, arm.turn);
            angleRad = axesAngleRad(startFrame.axes, endAxes);
          } else if ('approach' in arm.turn || 'yawDeg' in arm.turn || 'pitchDeg' in arm.turn || 'rollDeg' in arm.turn) {
            const t = arm.turn;
            endAxes = hand.axesFor(
              t.yawDeg ?? hand.yawDeg,
              t.pitchDeg ?? hand.pitchDeg,
              t.rollDeg ?? hand.rollDeg,
              hand.mode,
              t.approach ?? hand.approach,
            );
            angleRad = axesAngleRad(startFrame.axes, endAxes);
          }
        }

        if (!arm.move || !('to' in arm.move)) {
          const pivotStart = add(startFrame.center, world(startFrame.axes, offset));
          const requestedEnd = sub(add(pivotStart, travel), world(endAxes, offset));
          endCenter = ctx.clampTarget(requestedEnd, limited);
          if (limited.includes('workspace')) {
            const miss = length(sub(requestedEnd, endCenter));
            diagnostics.push({
              severity: 'warning',
              code: 'W_WORKSPACE_CLIPPED',
              mode: modeName,
              marginM: Math.round(miss * 1000) / 1000,
              message: `Mode "${modeName}" (${side}) clips workspace boundary by ${(miss * 1000).toFixed(1)} mm`,
            });
          }
        }

        const dist = length(travel) + length(offset) * angleRad;
        const dur = Math.max(
          0.35,
          (1.875 * dist) / (p.vMax * speed),
          (1.875 * angleRad) / (p.wMax * DEG * speed),
        );
        modeDurationS = Math.max(modeDurationS, dur);

        // For explicit `path: "joint"` or large wrist flips (>= 85 deg), preview target IK reachability.
        if (arm.move && 'to' in arm.move && (arm.move.path === 'joint' || angleRad >= 85 * DEG)) {
          const ik = solveArmIK(hand, { center: endCenter, axes: endAxes }, qHand);
          if (ik.posErrM > 0.035) {
            diagnostics.push({
              severity: 'warning',
              code: 'W_IK_PARTIAL',
              mode: modeName,
              marginM: Math.round(ik.posErrM * 1000) / 1000,
              message: `Joint-space IK on ${side} arm reaches within ${(ik.posErrM * 1000).toFixed(1)} mm / ${ik.angErrDeg.toFixed(1)} deg of target`,
            });
          }
        }

        // Check clearance at current pose (fast static barrier warning).
        const clearance = ctx.ik.clearanceOf(hand, qHand);
        if (clearance.minClear < 0.004) {
          diagnostics.push({
            severity: 'warning',
            code: 'W_SELF_COLLISION_RISK',
            mode: modeName,
            marginM: Math.round(clearance.minClear * 1000) / 1000,
            message: `Low clearance (${(clearance.minClear * 1000).toFixed(1)} mm) near ${clearance.detail ?? 'body'} on ${side}`,
          });
        }

        if (!previewHands[side]) {
          previewHands[side] = {
            side,
            start: startFrame,
            end: { center: endCenter, axes: endAxes },
            limited: [...limited],
            slots: hand.jointSlots.slice(6),
          };
        } else {
          previewHands[side]!.end = { center: endCenter, axes: endAxes };
          for (const tag of limited) {
            if (!previewHands[side]!.limited.includes(tag)) previewHands[side]!.limited.push(tag);
          }
        }
      }
    }

    for (const handObj of raw.hands ?? []) {
      const hand = ctx.hands[handObj.side];
      const mode = handObj.synergy ?? hand.mode;
      if (handObj.apertureM !== undefined) {
        handObj.closure = apertureToClosure(hand, handObj.apertureM, mode);
        delete handObj.apertureM;
      }
      const qHand = hand.jointSlots.map((idx) => simJoints[idx]);
      const pose = hand.fk(qHand);
      const startFrame = hand.frame(pose);
      const limited: string[] = [];

      if (handObj.closure !== undefined) {
        const c = hand.isSynergyMode(mode) ? handObj.closure * 2.15 : handObj.closure;
        const targetFingers = hand.fingerPosture([c, c, c, c, c], [undefined, undefined, undefined, undefined, undefined], mode);
        for (let i = 0; i < 20; i++) {
          qHand[7 + i] = targetFingers[i];
          simJoints[hand.jointSlots[7 + i]] = targetFingers[i];
        }
      }

      if (handObj.digits?.length) {
        const plan = refractDigits(hand, qHand, handObj.digits, startFrame.axes, limited, false);
        for (const [idx, ch] of plan.changes) {
          const val = ch.start + ch.delta;
          qHand[idx] = val;
          simJoints[hand.jointSlots[idx]] = val;
        }
        const { velocityRadS, accelerationRadS2 } = hand.handLimits;
        const fDur = Math.max(
          (1.875 * plan.distance) / velocityRadS,
          Math.sqrt((5.78 * plan.distance) / accelerationRadS2),
        );
        modeDurationS = Math.max(modeDurationS, fDur);
      }

      if (limited.length) {
        diagnostics.push({
          severity: 'warning',
          code: 'W_JOINT_LIMIT',
          mode: modeName,
          message: `Finger target clipped at joint limit(s): ${limited.join(', ')}`,
        });
      }

      if (!previewHands[handObj.side]) {
        previewHands[handObj.side] = {
          side: handObj.side,
          start: startFrame,
          end: startFrame,
          limited: [...limited],
          slots: hand.jointSlots.slice(6),
        };
      } else {
        for (const tag of limited) {
          if (!previewHands[handObj.side]!.limited.includes(tag)) previewHands[handObj.side]!.limited.push(tag);
        }
      }
    }

    // Direct 54-DOF joint-space escape hatch validation & dry-run preview.
    if (raw.joints && Object.keys(raw.joints).length) {
      const jointIndex = new Map<string, { hand: TeleopLimb; localIdx: number; slot: number }>();
      for (const side of ['left', 'right'] as const) {
        const h = ctx.hands[side];
        h.names.forEach((name, localIdx) => {
          jointIndex.set(name, { hand: h, localIdx, slot: h.jointSlots[localIdx] });
        });
      }
      let maxDeltaRad = 0;
      const clampedNames: string[] = [];
      for (const [name, targetRad] of Object.entries(raw.joints)) {
        const info = jointIndex.get(name);
        if (!info) {
          diagnostics.push({
            severity: 'error',
            code: 'E_UNKNOWN_JOINT',
            mode: modeName,
            message: `Unknown joint "${name}" in mode "${modeName}"`,
          });
          continue;
        }
        const joint = info.hand.joints[info.localIdx];
        const goal = clamp(targetRad, joint.lower, joint.upper);
        if (Math.abs(goal - targetRad) > 1e-6) clampedNames.push(name);
        raw.joints[name] = goal;
        maxDeltaRad = Math.max(maxDeltaRad, Math.abs(goal - simJoints[info.slot]));
        simJoints[info.slot] = goal;
      }
      if (clampedNames.length) {
        diagnostics.push({
          severity: 'warning',
          code: 'W_JOINT_LIMIT',
          mode: modeName,
          message: `Direct joint target clipped at limit(s): ${clampedNames.join(', ')}`,
        });
      }
      modeDurationS = Math.max(modeDurationS, clamp(0.35 + maxDeltaRad * 0.65, 0.35, 3.5));
    }

    resolvedModes[modeName] = raw;
    if (visited.has(modeName)) estimatedDurationS += modeDurationS;
  }

  const ok = !diagnostics.some((d) => d.severity === 'error');
  return {
    ir,
    resolvedModes,
    sides: [...allSides],
    estimatedDurationS: Math.round(estimatedDurationS * 100) / 100,
    diagnostics,
    ok,
    previewJoints: simJoints,
    previewHands,
    resolvedCenters,
  };
}
