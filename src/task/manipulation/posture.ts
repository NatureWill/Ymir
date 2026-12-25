import type { Vec3 } from '../../sim/contract';
import type { ArmTurn, DigitObjective, DigitRole, DirRef } from '../../ir/schema';
import { digits, type Digit, type GripMode } from './action';
import { MAX_SYNERGY, type TeleopLimb } from './hand';
import { DEG, axesAngleRad, local, world } from './motion';
import { add, clamp, cross, dot, length, scale, sub, unit, type Axes, type Frame } from '../teachers/limb';

export interface DigitChannel {
  role: DigitRole;
  // Explicit joint overrides owned by this digit (in radians), layered cleanly over base synergy.
  overrides: Map<number, number>;
}

const GAP_STEPS = 44; // 0..2.15 in steps of 0.05
const gapCache = new WeakMap<TeleopLimb, Partial<Record<GripMode, number[]>>>();

function measureGap(hand: TeleopLimb, mode: GripMode, closureScalar: number): number {
  const c = [closureScalar, closureScalar, closureScalar, closureScalar, closureScalar];
  const fingers = hand.fingerPosture(c, [undefined, undefined, undefined, undefined, undefined], mode);
  const pose = hand.fk([...hand.home.slice(0, 7), ...fingers]);
  const [, thumb, index, middle] = pose.positions;
  if (mode === 'tip') {
    return Math.max(0, length(sub(index, thumb)) - hand.hand.padM);
  }
  const midFinger = scale(add(index, middle), 0.5);
  return Math.max(0, length(sub(midFinger, thumb)) - hand.hand.padM);
}

export function apertureTable(hand: TeleopLimb, mode: GripMode): number[] {
  let byMode = gapCache.get(hand);
  if (!byMode) {
    byMode = {};
    gapCache.set(hand, byMode);
  }
  if (!byMode[mode]) {
    const maxC = hand.isSynergyMode(mode) ? MAX_SYNERGY : 1;
    byMode[mode] = Array.from({ length: GAP_STEPS }, (_, i) =>
      measureGap(hand, mode, (i / (GAP_STEPS - 1)) * maxC),
    );
  }
  return byMode[mode]!;
}

// Refract physical pad aperture (meters) into normalized 0..1 closure for the given grip synergy.
export function apertureToClosure(hand: TeleopLimb, apertureM: number, mode = hand.mode): number {
  const table = apertureTable(hand, mode);
  const openGap = table[0];
  const closedGap = table[table.length - 1];
  if (apertureM >= openGap) return 0;
  if (apertureM <= closedGap) return 1;
  for (let i = 0; i < table.length - 1; i++) {
    const hi = table[i];
    const lo = table[i + 1];
    if (apertureM <= hi && apertureM >= lo) {
      const span = hi - lo;
      const frac = span > 1e-6 ? (hi - apertureM) / span : 0;
      return clamp((i + frac) / (table.length - 1), 0, 1);
    }
  }
  return clamp(1 - apertureM / Math.max(openGap, 1e-4), 0, 1);
}

// Inverse query: report current physical pad opening (meters) for UI & telemetry.
export function closureToApertureM(hand: TeleopLimb, closure01: number, mode = hand.mode): number {
  const table = apertureTable(hand, mode);
  const pos = clamp(closure01, 0, 1) * (table.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(table.length - 1, lo + 1);
  const t = pos - lo;
  return table[lo] * (1 - t) + table[hi] * t;
}

// 4-DOF damped least-squares fingertip IK over a single digit's 4 joints.
// Refracts a Cartesian fingertip displacement in world frame into bounded anatomical joint targets.
export function solveDigitTipDelta(
  hand: TeleopLimb,
  qBase: number[],
  digit: Digit,
  tipDeltaWorld: Vec3,
  limited?: string[],
): number[] {
  const d = digits.indexOf(digit);
  const start = 7 + 4 * d;
  const q = qBase.slice();
  const basePose = hand.fk(q);
  const targetTip = add(basePose.positions[1 + d], tipDeltaWorld);
  const eps = 0.005;
  const lambda2 = 0.0004; // damping squared (~2 cm characteristic lever)

  for (let iter = 0; iter < 10; iter++) {
    const curTip = hand.fk(q).positions[1 + d];
    const err = sub(targetTip, curTip);
    if (length(err) < 0.0004) break;

    // 3x4 Jacobian J for this digit's 4 joints.
    const J: Vec3[] = [];
    for (let j = 0; j < 4; j++) {
      const qp = q.slice();
      qp[start + j] += eps;
      const tipP = hand.fk(qp).positions[1 + d];
      J.push(scale(sub(tipP, curTip), 1 / eps));
    }

    // Solve (J J^T + lambda^2 I) y = err (3x3 SPD system via Cramer/Gaussian elimination).
    const a: number[][] = [
      [lambda2, 0, 0],
      [0, lambda2, 0],
      [0, 0, lambda2],
    ];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let j = 0; j < 4; j++) sum += J[j][r] * J[j][c];
        a[r][c] += sum;
      }
    }
    const b = [err[0], err[1], err[2]];
    for (let col = 0; col < 3; col++) {
      let pivot = col;
      for (let row = col + 1; row < 3; row++) {
        if (Math.abs(a[row][col]) > Math.abs(a[pivot][col])) pivot = row;
      }
      [a[col], a[pivot]] = [a[pivot], a[col]];
      [b[col], b[pivot]] = [b[pivot], b[col]];
      for (let row = col + 1; row < 3; row++) {
        const f = a[row][col] / a[col][col];
        for (let k = col; k < 3; k++) a[row][k] -= f * a[col][k];
        b[row] -= f * b[col];
      }
    }
    const y = [0, 0, 0];
    for (let row = 2; row >= 0; row--) {
      let s = b[row];
      for (let k = row + 1; k < 3; k++) s -= a[row][k] * y[k];
      y[row] = s / a[row][row];
    }

    for (let j = 0; j < 4; j++) {
      const idx = start + j;
      const dq = clamp(dot(J[j], y as Vec3), -0.25, 0.25);
      const joint = hand.joints[idx];
      const next = q[idx] + dq;
      const clamped = clamp(next, joint.lower, joint.upper);
      if (clamped !== next && limited && !limited.includes(joint.name)) limited.push(joint.name);
      q[idx] = clamped;
    }
  }
  return q.slice(start, start + 4);
}

// Compute wrist-local anchor offset in the hand's working frame for any AnchorRef.
export function resolveAnchorOffset(
  hand: TeleopLimb,
  pose: ReturnType<TeleopLimb['fk']>,
  anchor: 'wrist' | 'grasp' | { tip: Digit } | { offset: Vec3 } | undefined,
): Vec3 {
  if (!anchor || anchor === 'grasp') return [0, 0, 0];
  const start = hand.frame(pose);
  const r = pose.rotation;
  const wristAxes = [0, 1, 2].map((i) => [r[i], r[i + 3], r[i + 6]]) as Axes;
  if (anchor === 'wrist') {
    return local(start.axes, sub(pose.positions[0], start.center));
  }
  if ('tip' in anchor) {
    const d = digits.indexOf(anchor.tip);
    return local(start.axes, sub(pose.positions[1 + d], start.center));
  }
  const point = add(pose.positions[0], world(wristAxes, anchor.offset));
  return local(start.axes, sub(point, start.center));
}

export interface RefractedDigitPlan {
  distance: number;
  changes: Map<number, { start: number; delta: number }>;
  roles: Map<Digit, DigitRole>;
  sample: (u: number) => void;
  errorDeg: (q: number[]) => number;
}

// Refract high-level DigitObjective[] (roles, tipDeltaM, apertureDeltaM, trim) into smooth joint trajectories.
export function refractDigits(
  hand: TeleopLimb,
  qBase: number[],
  objectives: DigitObjective[] | undefined,
  frameBasis: Axes,
  limited: string[],
  mutateHand = true,
): RefractedDigitPlan {
  const changes = new Map<number, { start: number; delta: number }>();
  const roles = new Map<Digit, DigitRole>();
  let distance = 0;

  for (const obj of objectives ?? []) {
    for (const digit of obj.digits) {
      const d = digits.indexOf(digit);
      const start = 7 + 4 * d;
      if (obj.role) roles.set(digit, obj.role);

      // Start from current joint angles of this digit.
      let target4 = qBase.slice(start, start + 4);

      if (obj.role === 'tuck') {
        // Tuck non-thumb fingers cleanly out of the workspace using calibrated point posture.
        target4 = d === 0 ? hand.hand.rest.slice(0, 4) : hand.hand.point.slice(4 * d, 4 * d + 4);
      }

      if (obj.tipDeltaM && obj.tipDeltaM.some(Boolean)) {
        const deltaWorld = world(frameBasis, obj.tipDeltaM);
        const seedQ = qBase.slice();
        seedQ.splice(start, 4, ...target4);
        target4 = solveDigitTipDelta(hand, seedQ, digit, deltaWorld, limited);
      }

      if (obj.apertureDeltaM) {
        // Positive apertureDeltaM opens the digit along the synergy; negative closes it.
        const openGap = Math.max(0.05, apertureTable(hand, hand.mode)[0]);
        const curlFrac = clamp(-obj.apertureDeltaM / openGap, -1, 1);
        const shape = d === 0 ? [55, 34, 0, 0] : [65, 0, 82, 65];
        for (let j = 0; j < 4; j++) target4[j] += curlFrac * shape[j] * DEG;
      }

      if (obj.trim) {
        if (obj.trim.curl) {
          const shape = d === 0 ? [55, 34, 0, 0] : [65, 0, 82, 65];
          for (let j = 0; j < 4; j++) target4[j] += obj.trim.curl * shape[j] * DEG;
        }
        if (obj.trim.spreadDeg) target4[1] += obj.trim.spreadDeg * DEG;
        if (obj.trim.tipDeg) target4[3] += obj.trim.tipDeg * DEG;
      }

      for (let j = 0; j < 4; j++) {
        const idx = start + j;
        const from = qBase[idx];
        const joint = hand.joints[idx];
        const goal = clamp(target4[j], joint.lower, joint.upper);
        if (Math.abs(target4[j] - goal) > 1e-6 && !limited.includes(joint.name)) limited.push(joint.name);
        if (Math.abs(goal - from) > 1e-6) {
          changes.set(idx, { start: from, delta: goal - from });
          distance = Math.max(distance, Math.abs(goal - from));
        }
      }
    }
  }

  return {
    distance,
    changes,
    roles,
    sample(u: number) {
      if (!mutateHand) return;
      for (const [digit, role] of roles) {
        hand.digitRoles[digits.indexOf(digit)] = role;
      }
      for (const [idx, ch] of changes) {
        const q = ch.start + u * ch.delta;
        hand.trims.set(idx, q);
        hand.q[idx] = q;
      }
    },
    errorDeg(q: number[]) {
      let worst = 0;
      for (const [idx, ch] of changes) {
        worst = Math.max(worst, Math.abs(ch.start + ch.delta - q[idx]) / DEG);
      }
      return worst;
    },
  };
}

// Bimanual cooperative frame: rigidly transforms both hands around their shared midpoint.
export function computeCoopFramePair(
  leftStart: Frame,
  rightStart: Frame,
  midpointDeltaWorld: Vec3,
  turnRotation: (u: number, v: Vec3) => Vec3,
  turnAxes: (u: number, axes: Axes) => Axes,
  u: number,
): { left: Frame; right: Frame } {
  const mid = scale(add(leftStart.center, rightStart.center), 0.5);
  const relL = sub(leftStart.center, mid);
  const relR = sub(rightStart.center, mid);
  const newMid = add(mid, scale(midpointDeltaWorld, u));
  return {
    left: {
      center: add(newMid, turnRotation(u, relL)),
      axes: turnAxes(u, leftStart.axes),
    },
    right: {
      center: add(newMid, turnRotation(u, relR)),
      axes: turnAxes(u, rightStart.axes),
    },
  };
}

// Physical world-frame orientation vectors of a hand working frame `[across, lateral, toward]`:
// - `palmDir` = `-toward` (direction palm/fingers reach out from the wrist toward the object)
// - `jawDir`  = `across`  (direction from thumb pad toward index/middle finger pads)
export function handSemanticDirs(axes: Axes): { palmDir: Vec3; jawDir: Vec3 } {
  const r2 = (n: number) => Math.round(n * 1000) / 1000;
  return {
    palmDir: [-r2(axes[2][0]), -r2(axes[2][1]), -r2(axes[2][2])],
    jawDir: [r2(axes[0][0]), r2(axes[0][1]), r2(axes[0][2])],
  };
}

export function isSemanticTurn(turn: ArmTurn): turn is { palm?: DirRef; fingers?: DirRef; tiltToward?: { target: Vec3 | [number, number]; angleDeg: number } } {
  return 'palm' in turn || 'fingers' in turn || 'tiltToward' in turn;
}

function resolveDirRef(ref: DirRef, sign: number): Vec3 {
  if (Array.isArray(ref)) {
    const len = length(ref);
    return len > 1e-6 ? scale(ref, 1 / len) : [0, 0, -1];
  }
  switch (ref) {
    case 'down': return [0, 0, -1];
    case 'up': return [0, 0, 1];
    case 'forward': return [1, 0, 0];
    case 'back': return [-1, 0, 0];
    case 'inward': return [0, -sign, 0];
    case 'outward': return [0, sign, 0];
  }
}

export function rotateVecAroundAxis(v: Vec3, axis: Vec3, rad: number): Vec3 {
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  const kv = dot(axis, v);
  const kxv = cross(axis, v);
  return add(add(scale(v, c), scale(kxv, s)), scale(axis, kv * (1 - c)));
}

export function rotateAxesAroundAxis(axes: Axes, axis: Vec3, rad: number): Axes {
  return [
    rotateVecAroundAxis(axes[0], axis, rad),
    rotateVecAroundAxis(axes[1], axis, rad),
    rotateVecAroundAxis(axes[2], axis, rad),
  ];
}

// Refract semantic wrist orientation (`palm`, `fingers`, `tiltToward`) into an exact right-handed working frame.
export function resolveSemanticAxes(
  hand: TeleopLimb,
  startAxes: Axes,
  startCenter: Vec3,
  turn: { palm?: DirRef; fingers?: DirRef; tiltToward?: { target: Vec3 | [number, number]; angleDeg: number } },
): Axes {
  let axes: Axes = startAxes;

  if (turn.palm !== undefined || turn.fingers !== undefined) {
    let desiredToward: Vec3;
    if (turn.palm !== undefined) {
      if (turn.palm === 'up' && turn.fingers === undefined) {
        // Natural outboard lean for palm-up underhand posture (matches `cup` wrist clearance).
        desiredToward = unit([0, hand.sign * 0.55, -0.835]);
      } else {
        desiredToward = scale(resolveDirRef(turn.palm, hand.sign), -1);
      }
    } else {
      desiredToward = unit(axes[2]);
    }

    const rawAcross = turn.fingers !== undefined ? resolveDirRef(turn.fingers, hand.sign) : axes[0];
    let proj = sub(rawAcross, scale(desiredToward, dot(rawAcross, desiredToward)));
    if (length(proj) < 1e-3) {
      const fb: Vec3 = Math.abs(desiredToward[0]) < 0.85 ? [1, 0, 0] : [0, -hand.sign, 0];
      proj = sub(fb, scale(desiredToward, dot(fb, desiredToward)));
    }
    const across = unit(proj);
    const lateral = unit(cross(desiredToward, across));
    axes = [across, lateral, desiredToward];
  }

  if (turn.tiltToward !== undefined) {
    const tgt = turn.tiltToward.target;
    if (tgt.length === 3) {
      const horiz: Vec3 = [tgt[0] - startCenter[0], tgt[1] - startCenter[1], 0];
      if (length(horiz) > 1e-4) {
        const dir = unit(horiz);
        // Right-hand rule: rotating +Z around (Z x dir) by +angleDeg tips the top straight toward `dir`.
        const axis = unit(cross([0, 0, 1], dir));
        axes = rotateAxesAroundAxis(axes, axis, turn.tiltToward.angleDeg * DEG);
      }
    }
  }

  return axes;
}

// Side-effect-free 7-DOF arm IK solver for joint-space minimum-jerk glides (`path: "joint"` or large wrist flips).
export function solveArmIK(
  hand: TeleopLimb,
  target: Frame,
  seedQ?: number[],
  iters = 45,
): { q7: number[]; posErrM: number; angErrDeg: number } {
  const saved = hand.q.slice();
  const base = seedQ ? seedQ.slice() : hand.q.slice();
  hand.q = base;
  for (let i = 0; i < iters; i++) {
    hand.follow(target, hand.elbow, 0.02, false);
  }
  const q7 = hand.admitArm(hand.q.slice(0, 7));
  const solvedFrame = hand.frame(hand.fk([...q7, ...base.slice(7)]));
  const posErrM = length(sub(target.center, solvedFrame.center));
  const angErrDeg = axesAngleRad(target.axes, solvedFrame.axes) / DEG;
  hand.q = saved;
  return { q7, posErrM, angErrDeg };
}

export interface WristCameraRig {
  eye: Vec3;
  lookAt: Vec3;
  up: Vec3;
  fovDeg: number;
  // Right-handed camera basis in world coordinates: [+X right, +Y up, -Z look].
  axes: Axes;
}

// Calibrated eye-in-hand wrist camera mounted on a palmar wrist-cuff bracket clear of the forearm,
// looking past the fingertips at the grasp center and target area with world-aligned horizon/table orientation.
export function computeWristCamera(hand: {
  side: 'left' | 'right';
  measured: Vec3;
  measuredAxes: Axes;
}): WristCameraRig {
  const [across, lateral, toward] = hand.measuredAxes;
  const sideSign = hand.side === 'left' ? 1 : -1;
  // Mount slightly ahead of the bulky wrist flange (+toward * 0.105) and well clear to the open thumb-palm
  // side (-across * 0.115, +lateral * sideSign * 0.055) so neither forearm nor fingers clip the lens.
  const eye = add(
    add(add(hand.measured, scale(toward, 0.105)), scale(across, -0.115)),
    scale(lateral, sideSign * 0.055),
  );
  const lookAt = add(hand.measured, scale(toward, -0.055));
  const forward = unit(sub(lookAt, eye));
  // Keep wrist images intuitively aligned with the world frame for visual servoing:
  // - side views keep world +Z straight up (level horizon)
  // - top-down views align image-UP with +X (away from robot) and image-LEFT with +Y (matching the head view!)
  const absFz = Math.abs(forward[2]);
  const topBlend = clamp((absFz - 0.65) / 0.25, 0, 1);
  const xSign = forward[2] <= 0 ? 1 : -1;
  const rawUp = unit([xSign * topBlend, 0, 1 - topBlend]);
  const right = unit(cross(forward, rawUp));
  const up = unit(cross(right, forward));
  const negZ = scale(forward, -1);
  return {
    eye,
    lookAt,
    up,
    fovDeg: 70,
    axes: [right, up, negZ],
  };
}
