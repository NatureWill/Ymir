import { type Vec3, type Workcell } from '../../sim/contract';
import { type LimbPose } from '../../sim/measurement';
import { clamp, length, sub, type Frame } from '../teachers/limb';
import { type TeleopSide } from './action';
import { TeleopLimb } from './hand';

// Signed distance from point p to an axis-aligned box [min, max] (negative inside), optionally rounded in XY.
function signedBoxDistance(p: Vec3, min: Vec3, max: Vec3, cornerR = 0) {
  const cx = (min[0] + max[0]) * 0.5,
    cy = (min[1] + max[1]) * 0.5,
    cz = (min[2] + max[2]) * 0.5;
  const hx = Math.max(0, (max[0] - min[0]) * 0.5 - cornerR),
    hy = Math.max(0, (max[1] - min[1]) * 0.5 - cornerR),
    hz = (max[2] - min[2]) * 0.5;
  const qx = Math.abs(p[0] - cx) - hx,
    qy = Math.abs(p[1] - cy) - hy,
    qz = Math.abs(p[2] - cz) - hz;
  const outXY = Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) - cornerR;
  const inXY = Math.min(Math.max(qx, qy), 0) - cornerR;
  const dXY = qx > 0 || qy > 0 ? outXY : inXY;
  if (dXY > 0 || qz > 0) return Math.hypot(Math.max(dXY, 0), Math.max(qz, 0));
  return Math.max(dXY, qz);
}
const lerpVec3 = (a: Vec3, b: Vec3, t: number): Vec3 => [
  a[0] + (b[0] - a[0]) * t,
  a[1] + (b[1] - a[1]) * t,
  a[2] + (b[2] - a[2]) * t,
];
interface CollisionSphere {
  name: string;
  group: 'hand' | 'elbow' | 'forearm';
  pos: Vec3;
  r: number;
  armCore: boolean;
}
interface CollisionConstraint {
  kind: 'body' | 'arm';
  sphereIdx: number;
  targetIdx: number;
  clearance: number;
  detail: string;
}

export class Kinematics {
  // Analytical torso/head/pedestal keepout boxes around the robot's physical mast and a housing on it.
  private readonly bodyBoxes: { name: string; min: Vec3; max: Vec3; cornerR: number }[];
  readonly shoulderZ: number;
  constructor(private readonly hands: Record<TeleopSide, TeleopLimb>, spec: Workcell) {
    // Calibrate tapered torso/head/pedestal keepout bounds from the robot's shoulder and camera heights,
    // sized to a lofted chest (narrower waist around elbow height, broader upper chest).
    const homePose = this.hands.left.fk(this.hands.left.home);
    const shoulderZ = homePose.positions[6]?.[2] ?? spec.camera.positionM[2] - 0.21;
    this.shoulderZ = shoulderZ;
    const cameraZ = spec.camera.positionM[2];
    const waistZ = shoulderZ - 0.39;
    const midTorsoZ = shoulderZ - 0.18;
    const collarZ = shoulderZ + 0.1;
    this.bodyBoxes = [
      // Upper chest (shoulder height, 0.21 m deep x 0.316 m wide).
      { name: 'torso', min: [-0.106, -0.158, midTorsoZ], max: [0.106, 0.158, collarZ], cornerR: 0.045 },
      // Tapered lower torso / waist (elbow height, 0.18 m deep x 0.25 m wide).
      { name: 'torso', min: [-0.09, -0.125, waistZ], max: [0.09, 0.125, midTorsoZ], cornerR: 0.035 },
      // Lower mast / pedestal column.
      { name: 'pedestal', min: [-0.075, -0.08, 0], max: [0.075, 0.08, waistZ], cornerR: 0.015 },
      // Neck & head camera enclosure.
      { name: 'head', min: [-0.092, -0.108, collarZ], max: [0.108, 0.108, cameraZ + 0.15], cornerR: 0.03 },
    ];
  }
  private armSpheres(pose: LimbPose): CollisionSphere[] {
    const [wrist, thumb, index, middle, ring, pinky, shoulder, elbow, wristBase] = pose.positions;
    const out: CollisionSphere[] = [
      { name: 'wrist', group: 'forearm', pos: wrist, r: 0.042, armCore: true },
      { name: 'palm', group: 'hand', pos: lerpVec3(wrist, middle, 0.45), r: 0.038, armCore: false },
      { name: 'hand', group: 'hand', pos: thumb, r: 0.02, armCore: false },
      { name: 'hand', group: 'hand', pos: index, r: 0.02, armCore: false },
      { name: 'hand', group: 'hand', pos: middle, r: 0.02, armCore: false },
      { name: 'ring', group: 'hand', pos: ring, r: 0.02, armCore: false },
      { name: 'pinky', group: 'hand', pos: pinky, r: 0.02, armCore: false },
    ];
    if (shoulder && elbow && wristBase) {
      out.push(
        { name: 'upper arm', group: 'elbow', pos: lerpVec3(shoulder, elbow, 0.65), r: 0.044, armCore: false },
        { name: 'elbow', group: 'elbow', pos: elbow, r: 0.048, armCore: true },
        { name: 'forearm', group: 'forearm', pos: lerpVec3(elbow, wristBase, 0.33), r: 0.045, armCore: true },
        { name: 'forearm', group: 'forearm', pos: lerpVec3(elbow, wristBase, 0.67), r: 0.043, armCore: true },
        { name: 'forearm', group: 'forearm', pos: wristBase, r: 0.042, armCore: true },
      );
    }
    return out;
  }
  otherCoreSpheres(hand: TeleopLimb): CollisionSphere[] {
    const other = this.hands[hand.side === 'left' ? 'right' : 'left'];
    return this.armSpheres(other.fk(other.q)).filter((s) => s.armCore);
  }
  // Read-only clearance query for compiler Pass 2 dry-run without mutating controller state.
  clearanceOf(hand: TeleopLimb, q: number[], otherQ?: number[]): { minClear: number; detail?: string } {
    const other = this.hands[hand.side === 'left' ? 'right' : 'left'];
    const otherCore = this.armSpheres(other.fk(otherQ ?? other.q)).filter((s) => s.armCore);
    const info = this.inspectClearance(hand.fk(q), otherCore);
    return { minClear: info.minClear, detail: info.detail };
  }
  private evalConstraint(c: CollisionConstraint, spheres: CollisionSphere[], otherCore: CollisionSphere[]) {
    const a = spheres[c.sphereIdx];
    if (c.kind === 'body') {
      const box = this.bodyBoxes[c.targetIdx];
      return signedBoxDistance(a.pos, box.min, box.max, box.cornerR) - a.r;
    }
    const b = otherCore[c.targetIdx];
    return length(sub(a.pos, b.pos)) - (a.r + b.r - 0.01);
  }
  private inspectClearance(
    pose: LimbPose,
    otherCore: CollisionSphere[],
    activeMargin = 0.035,
  ): { minClear: number; detail?: string; active: CollisionConstraint[] } {
    const spheres = this.armSpheres(pose);
    let minClear = Infinity;
    let detail: string | undefined;
    // Keep the most critical constraint per (kind, targetIdx, sphereGroup) so simultaneous body + other-arm
    // contacts are represented cleanly without duplicate spheres crowding the active set.
    const grouped = new Map<string, CollisionConstraint>();
    const record = (
      kind: 'body' | 'arm',
      sphereIdx: number,
      targetIdx: number,
      clearance: number,
      label: string,
    ) => {
      if (clearance < minClear) {
        minClear = clearance;
        detail = label;
      }
      if (clearance < activeMargin) {
        const key = `${kind}:${targetIdx}:${spheres[sphereIdx].group}`;
        const prev = grouped.get(key);
        if (!prev || clearance < prev.clearance) {
          grouped.set(key, { kind, sphereIdx, targetIdx, clearance, detail: label });
        }
      }
    };
    for (let i = 0; i < spheres.length; i++) {
      const s = spheres[i];
      for (let b = 0; b < this.bodyBoxes.length; b++) {
        const box = this.bodyBoxes[b];
        const c = signedBoxDistance(s.pos, box.min, box.max, box.cornerR) - s.r;
        record('body', i, b, c, `${s.name} vs ${box.name}`);
      }
      if (s.armCore) {
        for (let o = 0; o < otherCore.length; o++) {
          const ob = otherCore[o];
          const c = length(sub(s.pos, ob.pos)) - (s.r + ob.r - 0.01);
          record('arm', i, o, c, `${s.name} vs other ${ob.name}`);
        }
      }
    }
    const active = [...grouped.values()].sort((a, b) => a.clearance - b.clearance).slice(0, 4);
    return { minClear, detail, active };
  }
  // 4-tier task-priority differential IK with Control Barrier Function (CBF) half-space projection:
  //   Tier 1 (Hard Safety): joint admission limits + self-collision CBF (tangential sliding & outward escape)
  //   Tier 2 (Primary):     end-effector position
  //   Tier 3 (Secondary):   end-effector orientation (relaxed for one tick if wrist limits block position)
  //   Tier 4 (Redundancy):  elbow posture pull (disabled near barriers or saturation)
  constrainedStep(
    hand: TeleopLimb,
    candidateRef: Frame,
    q0: number[],
    prevPose: LimbPose,
    prevFrame: Frame,
    otherCore: CollisionSphere[],
  ): { barrierHit: boolean; barrierDetail?: string; minClear: number; clearDetail?: string } {
    const fingers = hand.q.slice(7);
    const guard = hand.guardCollision && !hand.homing;
    const pre = guard ? this.inspectClearance(prevPose, otherCore) : { minClear: Infinity, active: [] };
    const prevPosErr = length(sub(candidateRef.center, prevFrame.center));
    const pull = pre.minClear < 0.04 || prevPosErr > 0.014 ? 0 : (hand.move?.pull ?? 0.015);
    const posture = hand.move?.posture ?? hand.elbow;

    // 1. Nominal 6D differential IK step.
    hand.q = [...q0, ...fingers];
    hand.follow(candidateRef, posture, pull, hand.coordinated);
    let qCand = hand.q.slice(0, 7);

    // 2. Position-priority fallback: if orientation limits prevented position progress, relax orientation for this tick.
    if (prevPosErr > 0.004) {
      const candPos = hand.frame(hand.fk(hand.q)).center;
      const candPosErr = length(sub(candidateRef.center, candPos));
      if (candPosErr > prevPosErr - 0.0004) {
        hand.q = [...q0, ...fingers];
        hand.follow({ center: candidateRef.center, axes: prevFrame.axes }, q0, 0);
        const posOnlyErr = length(sub(candidateRef.center, hand.frame(hand.fk(hand.q)).center));
        if (posOnlyErr < candPosErr - 0.0005) {
          qCand = hand.q.slice(0, 7);
        }
      }
    }

    if (!guard) {
      hand.q = [...qCand, ...fingers];
      return { barrierHit: false, minClear: Infinity };
    }

    const candPose = hand.fk([...qCand, ...fingers]);
    const candInfo = this.inspectClearance(candPose, otherCore);
    const D_SAFE = 0.002;
    if (pre.minClear >= 0.04 && candInfo.minClear >= D_SAFE * 2) {
      hand.q = [...qCand, ...fingers];
      return { barrierHit: false, minClear: candInfo.minClear, clearDetail: candInfo.detail };
    }

    // 3. Collect active constraints at q0 (and include worst candidate constraint if a new pair entered margin).
    const active = [...pre.active];
    if (candInfo.active.length > 0 && active.length < 4) {
      const top = candInfo.active[0];
      const exists = active.some((c) => c.kind === top.kind && c.targetIdx === top.targetIdx && c.sphereIdx === top.sphereIdx);
      if (!exists) {
        const preSpheres = this.armSpheres(prevPose);
        active.push({
          ...top,
          clearance: this.evalConstraint(top, preSpheres, otherCore),
        });
      }
    }

    if (active.length === 0) {
      hand.q = [...qCand, ...fingers];
      return { barrierHit: false, minClear: candInfo.minClear, clearDetail: candInfo.detail };
    }

    // 4. Exact 7-DOF clearance gradients via one finite-difference sweep of fk(q0 + eps * e_j).
    const EPS = 0.002;
    const perturbedSpheres: CollisionSphere[][] = [];
    for (let j = 0; j < 7; j++) {
      const qp = [...q0, ...fingers];
      qp[j] += EPS;
      perturbedSpheres.push(this.armSpheres(hand.fk(qp)));
    }
    const barriers = active.map((c) => {
      const grad: number[] = [];
      let norm2 = 0;
      for (let j = 0; j < 7; j++) {
        const g = (this.evalConstraint(c, perturbedSpheres[j], otherCore) - c.clearance) / EPS;
        grad.push(g);
        norm2 += g * g;
      }
      return { ...c, grad, norm2 };
    });

    // 5. Alternating half-space + joint-admission projection (solves velocity-level CBF QP).
    let dq = qCand.map((v, j) => v - q0[j]);
    let barrierHit = false;
    let barrierDetail: string | undefined;
    for (let iter = 0; iter < 8; iter++) {
      let changed = false;
      for (const b of barriers) {
        const h = b.clearance - D_SAFE;
        // Positive h: smooth braking (tangential and outward motion pass through 100%).
        // Negative h: active outward recovery velocity (prevents mutual two-arm lockup).
        const rhs = h >= 0 ? -0.45 * h : Math.min(0.012, -0.65 * h);
        let gDot = 0;
        for (let j = 0; j < 7; j++) gDot += b.grad[j] * dq[j];
        if (gDot < rhs && b.norm2 > 1e-8) {
          const lam = (rhs - gDot) / b.norm2;
          for (let j = 0; j < 7; j++) dq[j] += lam * b.grad[j];
          barrierHit = true;
          barrierDetail ??= b.detail;
          changed = true;
        }
      }
      const maxAbs = Math.max(0.15, ...dq.map(Math.abs));
      if (maxAbs > 0.15) {
        const s = 0.15 / maxAbs;
        for (let j = 0; j < 7; j++) dq[j] *= s;
      }
      const admitted = hand.admitArm(q0.map((v, j) => v + dq[j]));
      admitted[3] = Math.max(admitted[3], Math.min(0, q0[3]));
      for (let j = 0; j < 7; j++) dq[j] = admitted[j] - q0[j];
      if (!changed) break;
    }

    // 6. Nonlinear curvature safeguard: guarantee forward invariance when d0 >= 0 and strict improvement when d0 < 0.
    let qNext = q0.map((v, j) => v + dq[j]);
    let nextInfo = this.inspectClearance(hand.fk([...qNext, ...fingers]), otherCore);
    const floor = pre.minClear >= D_SAFE ? 0.0005 : pre.minClear >= 0 ? pre.minClear - 0.0002 : pre.minClear + 0.0001;
    if (nextInfo.minClear < floor) {
      barrierHit = true;
      barrierDetail ??= nextInfo.detail ?? pre.detail;
      // Try half-step first (4x smaller curvature error).
      const qHalf = hand.admitArm(q0.map((v, j) => v + 0.5 * dq[j]));
      qHalf[3] = Math.max(qHalf[3], Math.min(0, q0[3]));
      const halfInfo = this.inspectClearance(hand.fk([...qHalf, ...fingers]), otherCore);
      let bestQ = q0;
      let bestInfo = pre;
      if (halfInfo.minClear >= floor && halfInfo.minClear > bestInfo.minClear) {
        bestQ = qHalf;
        bestInfo = halfInfo;
      }
      // If starting inside D_SAFE (or half-step still dipped), try pure outward gradient ascent along worst barrier.
      const worst = barriers[0];
      if (bestInfo.minClear < floor && worst && worst.norm2 > 1e-8) {
        const stepGain = Math.min(0.06, Math.max(0.004, (D_SAFE - worst.clearance + 0.002) / worst.norm2));
        const rawEsc = q0.map((v, j) => v + clamp(worst.grad[j] * stepGain, -0.08, 0.08));
        const qEsc = hand.admitArm(rawEsc);
        qEsc[3] = Math.max(qEsc[3], Math.min(0, q0[3]));
        const escInfo = this.inspectClearance(hand.fk([...qEsc, ...fingers]), otherCore);
        if (escInfo.minClear > bestInfo.minClear) {
          bestQ = qEsc;
          bestInfo = escInfo;
        }
      }
      qNext = bestQ;
      nextInfo = bestInfo;
    }

    hand.q = [...qNext, ...fingers];
    return {
      barrierHit,
      barrierDetail: barrierDetail ?? (nextInfo.minClear < 0.008 ? nextInfo.detail : undefined),
      minClear: nextInfo.minClear,
      clearDetail: nextInfo.detail,
    };
  }
}
