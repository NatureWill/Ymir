import { type Vec3, type Command } from '../../sim/contract';
import { type Measurement } from '../../sim/measurement';
import { type Physics } from '../../physics/mujoco';
import { compileIR, type CompiledProgram } from '../../ir/compiler';
import type { ExecutionReceipt, ManipulationIR } from '../../ir/schema';
import { DIGITS } from '../../robot/grip';
import { Limb, add, arc, clamp, dot, ease, length, mix, scale, sub, type Axes, type Frame } from '../../robot/limb';
import { digits, readIntent, stopReasons, type ManipulationIntent, type MotionFrame, type TeleopSide, type TeleopTargetSide, type TeleopAction, type TeleopHandState, type TeleopState } from './action';
import { Operation, terminal, type OperationStatus } from './operations';
import { advancePath, DEG, PROFILE_PARAMS, wrapYaw, axesAngleRad, stepAxes } from './motion';
import { TeleopLimb, MAX_SYNERGY, updateFingers } from '../../ir/hand';
import { Kinematics } from '../../ir/kinematics';
import { describeAxisDelta, sampleContacts, updateContacts } from './feedback';
import { isExecutionTerminal, ProgramExecution, type KernelHost, type PolicyIntrinsicFactory } from './kernel';
import { apertureToClosure, closureToApertureM } from '../../ir/posture';

const REACH_TOLERANCE_M = 0.018;

export class ManipulationController {
  private readonly ik: Kinematics;
  private readonly world: Physics;
  protected readonly hands: Record<TeleopSide, TeleopLimb>;
  protected readonly cameraBasis: Axes;
  private readonly tableTopM: number;
  private readonly period: number;
  private readonly hz: number;
  private readonly floorZ: number;
  private tick = 0;
  private serial = 0;
  private latest?: Operation;
  private readonly active = new Set<Operation>();
  private readonly pending: Operation[] = [];
  private readonly history = new Map<number, Operation>();
  private readonly recent = new Map<TeleopLimb, Operation>();
  private latestExec?: ProgramExecution;
  private readonly activeExecs = new Set<ProgramExecution>();
  private readonly pendingExecs: ProgramExecution[] = [];
  private readonly execHistory = new Map<number, ProgramExecution>();
  private readonly recentExec = new Map<TeleopLimb, ProgramExecution>();
  private readonly policyBackends = new Map<string, PolicyIntrinsicFactory>();

  registerPolicyIntrinsic(id: string, factory: PolicyIntrinsicFactory) {
    this.policyBackends.set(id, factory);
  }

  private kernelHost(): KernelHost {
    return {
      hands: this.hands,
      cameraBasis: this.cameraBasis,
      tableTopM: this.tableTopM,
      shoulderZ: this.ik.shoulderZ,
      hz: this.hz,
      period: this.period,
      clampTarget: (center, limited) => this.clampTarget(center, limited),
      policyFactory: (id, prompt, hands) => {
        const factory = this.policyBackends.get(id);
        if (!factory) throw new Error(`Unknown policy intrinsic "${id}"`);
        return factory(id, prompt, hands);
      },
    };
  }

  // Run Robotic LLVM 4-pass compile + dry-run without mutating physics or active execution.
  compileIR(
    input: unknown,
    opts?: { joints?: number[]; project?: (u: number, v: number, height: number) => Vec3 | undefined },
  ): CompiledProgram {
    return compileIR(input, {
      hands: this.hands,
      ik: this.ik,
      joints: opts?.joints ?? this.world.joints(),
      cameraBasis: this.cameraBasis,
      clampTarget: (center, limited) => this.clampTarget(center, limited),
      dt: this.period / this.hz,
      project: opts?.project,
    });
  }

  // Compile and schedule a ymir-ir@1 program on the 600Hz RT mode kernel.
  submitIR(
    input: ManipulationIR | CompiledProgram,
    opts?: { project?: (u: number, v: number, height: number) => Vec3 | undefined },
  ): { id: number; compiled: CompiledProgram } {
    const compiled = 'resolvedModes' in input ? input : this.compileIR(input, { project: opts?.project });
    const exec = new ProgramExecution(compiled, ++this.serial, this.hands);
    this.execHistory.set(exec.id, exec);
    this.latestExec = exec;
    if (!compiled.ok) {
      const firstErr = compiled.diagnostics.find((d) => d.severity === 'error');
      exec.reject('CUSTOM', firstErr?.message ?? 'Compilation failed', this.tick);
      return { id: exec.id, compiled };
    }
    const entryLaw = compiled.resolvedModes[compiled.ir.entry]?.law;
    if (entryLaw?.kind === 'stop') {
      for (const other of this.pendingExecs) {
        if (exec.hands.some((h) => other.hands.includes(h))) other.reject('USER_STOP', 'cancelled', this.tick);
      }
      for (const other of this.pending) {
        if (exec.hands.some((h) => other.hands.includes(h))) other.reject('cancelled', this.tick);
      }
    }
    this.pendingExecs.push(exec);
    if (this.execHistory.size > 128) {
      for (const [id, old] of this.execHistory) {
        if (isExecutionTerminal(old.receipt)) {
          this.execHistory.delete(id);
          break;
        }
      }
    }
    return { id: exec.id, compiled };
  }

  execution(id: number): ExecutionReceipt | undefined {
    return this.execHistory.get(id)?.receipt;
  }

  // Real-time rate / aperture streaming for WebUI Live mode (cannot bypass active guarded programs).
  streamLive(cmd: {
    side: 'left' | 'right' | 'coop';
    frame?: MotionFrame;
    velocityMps?: Vec3;
    turnRateDegS?: { bend?: number; sway?: number; twist?: number };
    apertureM?: number;
    synergy?: TeleopHandState['mode'];
    force?: TeleopHandState['force'];
    digitRole?: { digit: (typeof digits)[number]; role: TeleopHandState['digitRoles'][number] };
  }) {
    const sides: TeleopSide[] = cmd.side === 'coop' ? ['left', 'right'] : [cmd.side];
    const limbs = sides.map((s) => this.hands[s]);
    const busy =
      [...this.pending, ...this.active].some((op) => !terminal(op.status) && op.hands.some((h) => limbs.includes(h))) ||
      [...this.pendingExecs, ...this.activeExecs].some(
        (ex) => !isExecutionTerminal(ex.receipt) && ex.hands.some((h) => limbs.includes(h)),
      );
    if (busy) return false;
    const dt = this.period / this.hz;
    for (const hand of limbs) {
      if (cmd.digitRole) {
        hand.digitRoles[digits.indexOf(cmd.digitRole.digit)] = cmd.digitRole.role;
      }
      if (cmd.synergy !== undefined || cmd.force !== undefined || cmd.apertureM !== undefined) {
        const closure =
          cmd.apertureM !== undefined ? apertureToClosure(hand, cmd.apertureM, cmd.synergy ?? hand.mode) : undefined;
        this.dispatch({
          type: 'grip',
          side: hand.side,
          ...(cmd.synergy !== undefined && { mode: cmd.synergy }),
          ...(cmd.force !== undefined && { force: cmd.force }),
          ...(closure !== undefined && { closure }),
        });
      }
      if (cmd.velocityMps?.some(Boolean)) {
        const step = scale(cmd.velocityMps, dt * 3.5);
        this.dispatch({
          type: 'nudge',
          side: hand.side,
          deltaM: step,
          frame: cmd.frame ?? 'table',
          profile: hand.profile,
        });
      }
      if (cmd.turnRateDegS && (cmd.turnRateDegS.bend || cmd.turnRateDegS.sway || cmd.turnRateDegS.twist)) {
        const k = dt * 3.5;
        this.dispatch({
          type: 'nudge',
          side: hand.side,
          deltaPitchDeg: (cmd.turnRateDegS.bend ?? 0) * k,
          deltaRollDeg: (cmd.turnRateDegS.sway ?? 0) * k,
          deltaYawDeg: (cmd.turnRateDegS.twist ?? 0) * k,
          profile: hand.profile,
        });
      }
    }
    return true;
  }

  submit(input: ManipulationIntent) {
    const intent = readIntent(input);
    const op = new Operation(intent, this.limbsOf(intent.side), ++this.serial);
    this.history.set(this.serial, op);
    this.latest = op;
    if (intent.type === 'stop') {
      for (const other of this.pending) {
        if (op.hands.some(h => other.hands.includes(h))) other.reject('cancelled', this.tick);
      }
    }
    this.pending.push(op);
    // Bound live session history without evicting long-running operations.
    if (this.history.size > 128) {
      for (const [id, old] of this.history) {
        if (terminal(old.status)) { this.history.delete(id); break }
      }
    }
    return op.status.id;
  }

  status(id: number) {
    return this.history.get(id)?.status;
  }

  stop(side: TeleopTargetSide) {
    return this.submit({ type: 'stop', side });
  }

  private admit(tick: number, joints: number[]) {
    for (const op of this.pending) {
      if (terminal(op.status)) continue;
      const { action, hands } = op;
      const conflicts = [...this.active].filter(other => other.hands.some(h => hands.includes(h)));
      if (conflicts.length && !action.replace && action.type !== 'stop') {
        op.reject('busy', tick);
        continue;
      }
      if (!op.checkSupport()) {
        op.reject('support_missing', tick);
        continue;
      }
      for (const old of conflicts) {
        old.end('replaced', tick);
        this.active.delete(old);
        for (const h of old.hands) {
          h.haltAt(h.frame().center, 'stopped');
          h.freezeFingers = true;
        }
      }
      this.dispatch(action);
      // A digit-specific probe never falls back to generic resistance or another finger.
      if (action.contactDigits) hands[0].until = 'reached';
      op.begin(tick, joints, this.cameraBasis, this.hz, this.period, center => this.clampTarget(center, op.status.limited));
      this.active.add(op);
      for (const h of hands) this.recent.set(h, op);
    }
    this.pending.length = 0;

    // Admit compiled ymir-ir@1 programs on the same control boundary.
    const host = this.kernelHost();
    for (const exec of this.pendingExecs) {
      if (isExecutionTerminal(exec.receipt)) continue;
      const isStop = exec.activeMode.law?.kind === 'stop';
      const conflicts = [
        ...[...this.active].filter((other) => other.hands.some((h) => exec.hands.includes(h))),
      ];
      const execConflicts = [...this.activeExecs].filter((other) => other.hands.some((h) => exec.hands.includes(h)));
      if ((conflicts.length || execConflicts.length) && !exec.compiled.ir.replace && !isStop) {
        exec.reject('BUSY', 'busy', tick);
        continue;
      }
      if (!exec.checkEntrySupport(this.hands)) {
        exec.reject('SUPPORT_MISSING', 'support_missing', tick);
        continue;
      }
      for (const old of conflicts) {
        old.end('replaced', tick);
        this.active.delete(old);
        for (const h of old.hands) {
          h.haltAt(h.frame().center, 'stopped');
          h.freezeFingers = true;
        }
      }
      for (const old of execConflicts) {
        old.trap('USER_STOP', 'replaced', tick, 'Replaced by new program');
        this.activeExecs.delete(old);
      }
      exec.begin(tick, joints, host);
      if (!isExecutionTerminal(exec.receipt)) this.activeExecs.add(exec);
      for (const h of exec.hands) this.recentExec.set(h, exec);
    }
    this.pendingExecs.length = 0;
  }

  constructor(
    world: Physics,
    tableTopM: number,
  ) {
    this.world = world;
    const spec = world.spec;
    this.hz = spec.physicsHz;
    this.period = Math.round(spec.handTracker.segmentS * spec.physicsHz);
    this.tableTopM = tableTopM;
    this.floorZ = tableTopM - 0.02;
    // Camera-frame intuitive right-handed basis: [Fwd along look ray (-z_c), Left (-x_c), Up (+y_c)].
    const m = spec.camera.cameraAxesWorld;
    this.cameraBasis = [
      [-m[0][2], -m[1][2], -m[2][2]],
      [-m[0][0], -m[1][0], -m[2][0]],
      [m[0][1], m[1][1], m[2][1]],
    ];
    const bodyOfJoint = (jointName: string) => {
      const jid = world.mj.mj_name2id(world.model, world.mj.mjtObj.mjOBJ_JOINT.value, jointName);
      if (jid < 0) return undefined;
      return world.mj.mj_id2name(world.model, world.mj.mjtObj.mjOBJ_BODY.value, world.model.jnt_bodyid[jid]);
    };
    const makeLimb = (side: TeleopSide) => {
      const prefix = side === 'left' ? 'l_' : 'r_';
      const armJoints = spec.joints.filter((j) => j.kind === 'arm' && j.name.startsWith(side));
      const shoulderBody = armJoints[1] ? bodyOfJoint(armJoints[1].name) : undefined;
      const elbowBody = armJoints[3] ? bodyOfJoint(armJoints[3].name) : undefined;
      const forearmBody = armJoints[4] ? bodyOfJoint(armJoints[4].name) : undefined;
      const extraBodies =
        shoulderBody && elbowBody && forearmBody ? [shoulderBody, elbowBody, forearmBody] : [];
      const fk = world.limb(
        [...['wrist', 'thumb_tip', 'index_finger_tip', 'middle_finger_tip', 'ring_finger_tip', 'pinky_tip'].map((b) => prefix + b), ...extraBodies],
        spec.joints.filter((j) => j.name.startsWith(j.kind === 'arm' ? side : prefix)).map((j) => j.name),
        7
      );
      return new TeleopLimb(side, spec, fk);
    };
    this.hands = { left: makeLimb('left'), right: makeLimb('right') };
    this.ik = new Kinematics(this.hands, spec);
  }
  private limbsOf(side: TeleopTargetSide): TeleopLimb[] {
    return side === 'both' ? [this.hands.left, this.hands.right] : [this.hands[side]];
  }
  protected clampTarget(center: Vec3, limited?: string[]): Vec3 {
    const target: Vec3 = [
      clamp(center[0], 0.12, 1.05),
      clamp(center[1], -0.78, 0.78),
      clamp(center[2], this.floorZ, 1.35),
    ];
    if (limited && target.some((v, i) => v !== center[i]) && !limited.includes('workspace')) limited.push('workspace');
    return target;
  }
  private worldDelta(hand: TeleopLimb, delta: Vec3, frame: MotionFrame): Vec3 {
    if (frame === 'table') return delta;
    const basis = frame === 'camera' ? this.cameraBasis : hand.frame().axes;
    return add(add(scale(basis[0], delta[0]), scale(basis[1], delta[1])), scale(basis[2], delta[2]));
  }
  private activateFromCurrent(hand: TeleopLimb) {
    if (hand.active && !hand.homing) return;
    const nowFrame = hand.frame();
    const now = nowFrame.center;
    hand.active = true;
    hand.homing = false;
    hand.homePlan = undefined;
    hand.move = undefined;
    hand.moveS = 0;
    hand.goalCenter = [...now];
    hand.goalAxes = nowFrame.axes;
    hand.refCenter = [...now];
    hand.refAxes = nowFrame.axes;
    hand.linVel = [0, 0, 0];
  }
  private syncCouple(limbs: TeleopLimb[]) {
    if (limbs.length < 2) return;
    const etaOf = (h: TeleopLimb) => {
      const p = PROFILE_PARAMS[h.profile];
      const dist = length(sub(h.goalCenter, h.refCenter));
      const ang = axesAngleRad(h.refAxes, h.goalAxes) / DEG;
      return Math.max(dist / (p.vMax * h.speed), ang / (p.wMax * h.speed));
    };
    const etas = limbs.map(etaOf);
    const slowest = Math.max(...etas);
    if (slowest <= 1e-4) return;
    limbs.forEach((h, i) => {
      h.syncScale = etas[i] > 1e-4 ? clamp(etas[i] / slowest, 0.15, 1) : 1;
    });
  }
  // Keep continuous pointer updates out of the scheduled queue. A jog cannot bypass a running guard.
  protected jog(action: TeleopAction) {
    const hands = this.limbsOf(action.side);
    if (
      [...this.pending, ...this.active].some((op) => !terminal(op.status) && op.hands.some((h) => hands.includes(h))) ||
      [...this.pendingExecs, ...this.activeExecs].some(
        (ex) => !isExecutionTerminal(ex.receipt) && ex.hands.some((h) => hands.includes(h)),
      )
    )
      return;
    if (this.latest?.hands.some((h) => hands.includes(h))) this.latest = undefined;
    for (const h of hands) this.recent.delete(h);
    this.dispatch(action);
  }

  private dispatch(action: TeleopAction) {
    for (const hand of this.limbsOf(action.side)) {
      if (action.type === 'grip' || action.type === 'home') {
        hand.freezeFingers = false;
        if (action.type === 'home' || action.mode !== undefined || action.closure !== undefined) hand.trims.clear();
      }
      if (action.type === 'stop') hand.freezeFingers = true;
    }
    switch (action.type) {
      case 'move': {
        const hand = this.hands[action.side];
        const target = this.clampTarget(action.center);
        const yaw = action.yawDeg !== undefined ? wrapYaw(action.yawDeg) : hand.yawDeg;
        const pitch = action.pitchDeg !== undefined ? clamp(action.pitchDeg, -90, 90) : hand.pitchDeg;
        const roll = action.rollDeg !== undefined ? clamp(action.rollDeg, -135, 135) : hand.rollDeg;
        if (action.approach !== undefined) hand.approach = action.approach;
        if (action.profile !== undefined) hand.profile = action.profile;
        const speed = action.speed ?? hand.speed;
        hand.speed = speed;
        hand.homing = false;
        hand.homePlan = undefined;
        hand.pendingRetractM = 0;
        hand.yawDeg = yaw;
        hand.pitchDeg = pitch;
        hand.rollDeg = roll;
        hand.goalCenter = target;
        hand.goalAxes = hand.axesFor(yaw, pitch, roll);
        const from = hand.frame();
        if (!hand.active) {
          hand.active = true;
          hand.refCenter = [...from.center];
          hand.refAxes = from.axes;
          hand.linVel = [0, 0, 0];
        }
        hand.resetMotionTrackers(
          action.until ?? 'reached',
          action.guardReach ?? true,
          action.guardCollision ?? true,
          action.guardStall ?? true,
          action.stopOnSlip ?? false,
        );
        const motion = action.motion ?? 'arc';
        if (motion === 'direct') {
          hand.move = undefined;
          hand.moveS = 0;
          hand.refCenter = [...from.center];
          hand.refAxes = from.axes;
        } else {
          const to: Frame = { center: target, axes: hand.goalAxes };
          const dist = length(sub(to.center, from.center));
          const horiz = Math.hypot(to.center[0] - from.center[0], to.center[1] - from.center[1]);
          const clearance = horiz > 0.04 ? Math.min(0.06, 0.02 + horiz * 0.12) : 0;
          // Only add vertical hop when near the tabletop; never lift an already-high folded hand into the shoulder/head.
          const lowCut = this.tableTopM + 0.18;
          const aboveFrom = from.center[2] < lowCut ? clearance : 0;
          const overTo = to.center[2] < lowCut ? clearance : 0;
          const rawArc = arc(
            from.center[2],
            to.center[2],
            aboveFrom > 0 ? 0.15 : 0,
            aboveFrom,
            overTo > 0 ? 0.2 : 0,
            overTo,
          );
          const apexCap = Math.max(Math.min(from.center[2], to.center[2]), this.ik.shoulderZ - 0.08);
          rawArc.apex = Math.min(rawArc.apex, apexCap);
          const effSpeed = PROFILE_PARAMS[hand.profile].arcSpeed * speed;
          const seconds = clamp((0.35 + 1.45 * dist) / effSpeed, 0.25, 4.5);
          const startFingers = hand.q.slice(7);
          const goalFingers = hand.fingerPosture(hand.digitClosure, hand.touched);
          hand.move = {
            start: this.tick,
            ticks: Limb.ticks(seconds, this.hz, this.period),
            from,
            to,
            ...rawArc,
            turnBy: 0.85,
            fingers: (s) => mix(startFingers, goalFingers, ease(Math.min(1, s / 0.5))),
            posture: hand.elbow,
            pull: 0.015,
          };
          hand.moveS = 0;
          hand.refCenter = [...from.center];
          hand.refAxes = from.axes;
          hand.linVel = [0, 0, 0];
        }
        return;
      }
      case 'nudge': {
        const limbs = this.limbsOf(action.side);
        const frame = action.frame ?? 'table';
        const pivot = action.pivotOffsetM ?? 0;
        for (const hand of limbs) {
          this.activateFromCurrent(hand);
          const nowFrame = hand.frame();
          // If interrupting an arc, pinned on a barrier, or far from the previous goal, re-anchor the nudge
          // to the hand's actual pose so an escape nudge never accumulates onto an unreachable/colliding ghost target.
          if (
            hand.move !== undefined ||
            hand.barrierRecent > 0 ||
            hand.errorM > REACH_TOLERANCE_M ||
            length(sub(hand.goalCenter, nowFrame.center)) > 0.08
          ) {
            hand.goalCenter = [...nowFrame.center];
            hand.goalAxes = nowFrame.axes;
            hand.refCenter = [...nowFrame.center];
            hand.refAxes = nowFrame.axes;
            hand.linVel = [0, 0, 0];
          }
          hand.move = undefined;
          hand.moveS = 0;
          hand.pendingRetractM = 0;
          if (action.profile !== undefined) hand.profile = action.profile;
          if (action.speed !== undefined) hand.speed = action.speed;
          const oldAxes = pivot > 0 ? hand.goalAxes : undefined;
          if (action.deltaM) {
            const worldStep = this.worldDelta(hand, action.deltaM, frame);
            hand.goalCenter = this.clampTarget(add(hand.goalCenter, worldStep));
          }
          const rotated =
            action.deltaYawDeg !== undefined ||
            action.deltaPitchDeg !== undefined ||
            action.deltaRollDeg !== undefined;
          if (action.deltaYawDeg !== undefined) hand.yawDeg = wrapYaw(hand.yawDeg + action.deltaYawDeg);
          if (action.deltaPitchDeg !== undefined)
            hand.pitchDeg = clamp(hand.pitchDeg + action.deltaPitchDeg, -90, 90);
          if (action.deltaRollDeg !== undefined) hand.rollDeg = clamp(hand.rollDeg + action.deltaRollDeg, -135, 135);
          if (rotated) {
            hand.goalAxes = hand.axesFor(hand.yawDeg, hand.pitchDeg, hand.rollDeg);
            if (pivot > 0 && oldAxes) {
              // Pivot around a point `pivot` meters out along the tool axis (-axes[2]), keeping the cup rim / tool tip steady.
              const pivotWorld = add(hand.goalCenter, scale(oldAxes[2], -pivot));
              hand.goalCenter = this.clampTarget(sub(pivotWorld, scale(hand.goalAxes[2], -pivot)));
            }
          }
          hand.resetMotionTrackers(
            action.until ?? 'reached',
            action.guardReach ?? true,
            action.guardCollision ?? true,
            action.guardStall ?? true,
            action.stopOnSlip ?? false,
          );
        }
        if (action.coupled !== false && limbs.length > 1) this.syncCouple(limbs);
        return;
      }
      case 'orient': {
        const limbs = this.limbsOf(action.side);
        const pivot = action.pivotOffsetM ?? 0;
        for (const hand of limbs) {
          this.activateFromCurrent(hand);
          hand.move = undefined;
          hand.moveS = 0;
          hand.pendingRetractM = 0;
          if (action.profile !== undefined) hand.profile = action.profile;
          if (action.speed !== undefined) hand.speed = action.speed;
          const oldAxes = pivot > 0 ? hand.goalAxes : undefined;
          if (action.approach !== undefined) hand.approach = action.approach;
          if (action.yawDeg !== undefined) hand.yawDeg = wrapYaw(action.yawDeg);
          if (action.pitchDeg !== undefined) hand.pitchDeg = clamp(action.pitchDeg, -90, 90);
          if (action.rollDeg !== undefined) hand.rollDeg = clamp(action.rollDeg, -135, 135);
          hand.goalAxes = hand.axesFor(hand.yawDeg, hand.pitchDeg, hand.rollDeg);
          if (pivot > 0 && oldAxes) {
            const pivotWorld = add(hand.goalCenter, scale(oldAxes[2], -pivot));
            hand.goalCenter = this.clampTarget(sub(pivotWorld, scale(hand.goalAxes[2], -pivot)));
          }
          hand.resetMotionTrackers(
            'reached',
            action.guardReach ?? true,
            action.guardCollision ?? true,
            action.guardStall ?? true,
            action.stopOnSlip ?? false,
          );
        }
        if (action.coupled !== false && limbs.length > 1) this.syncCouple(limbs);
        return;
      }
      case 'grip': {
        for (const hand of this.limbsOf(action.side)) {
          if (hand.stopReason !== 'moving') {
            hand.stopReason = 'idle';
            hand.goalCenter = hand.frame().center;
            hand.goalAxes = hand.frame().axes;
          }
          if (action.mode !== undefined && action.mode !== hand.mode) {
            const wasSynergy = hand.isSynergyMode(hand.mode);
            const nowSynergy = hand.isSynergyMode(action.mode);
            hand.mode = action.mode;
            hand.useTool(hand.toolFor(action.mode));
            hand.touched = DIGITS.map(() => undefined);
            hand.streak = DIGITS.map(() => false);
            if (wasSynergy !== nowSynergy) {
              hand.digitClosure = DIGITS.map(() => (nowSynergy ? hand.targetClosure * MAX_SYNERGY : hand.targetClosure));
            }
            const currentFrame = hand.frame();
            const current = currentFrame.center;
            hand.refCenter = [...current];
            hand.refAxes = currentFrame.axes;
            hand.goalCenter = [...current];
            hand.goalAxes = currentFrame.axes;
            hand.move = undefined;
            hand.moveS = 0;
            hand.linVel = [0, 0, 0];
          }
          if (action.force !== undefined) {
            hand.force = action.force;
          }
          if (action.closure !== undefined) {
            hand.targetClosure = clamp(action.closure, 0, 1);
            hand.pendingRetractM = action.closure < 0.25 && action.retractM ? action.retractM : 0;
            // Note: we do NOT snap-clear `touched` here so two-phase gentle release can ease squeeze off first.
          }
        }
        return;
      }
      case 'home': {
        for (const hand of this.limbsOf(action.side)) {
          const from = hand.frame();
          const to = hand.frame(hand.fk(hand.home));
          if (action.profile !== undefined) hand.profile = action.profile;
          const speed = action.speed ?? hand.speed;
          const effSpeed = PROFILE_PARAMS[hand.profile].arcSpeed * speed;
          const dist = length(sub(to.center, from.center));
          const qDist = Math.max(...hand.home.slice(0, 7).map((v, j) => Math.abs(v - hand.q[j])));
          const seconds = clamp(Math.max(0.45 + 1.25 * dist, 0.35 + 0.55 * qDist) / effSpeed, 0.35, 3.6);
          hand.active = true;
          hand.homing = true;
          hand.move = undefined;
          hand.moveS = 0;
          hand.pendingRetractM = 0;
          hand.approach = 'top';
          hand.targetClosure = 0;
          hand.digitClosure = DIGITS.map(() => 0);
          hand.touched = DIGITS.map(() => undefined);
          hand.streak = DIGITS.map(() => false);
          hand.yawDeg = hand.pitchDeg = hand.rollDeg = 0;
          hand.goalCenter = [...to.center];
          hand.goalAxes = to.axes;
          hand.refCenter = [...from.center];
          hand.refAxes = from.axes;
          hand.linVel = [0, 0, 0];
          hand.resetMotionTrackers('reached', false, false, false, false);
          // Joint-space Home: guaranteed to unwind smoothly from any folded, twisted, or near-singular pose.
          hand.homePlan = {
            startQ: hand.q.slice(0, 7),
            startFingers: hand.q.slice(7),
            ticks: Limb.ticks(seconds, this.hz, this.period),
            elapsed: 0,
          };
        }
        return;
      }
      case 'stop': {
        for (const hand of this.limbsOf(action.side)) {
          hand.haltAt(hand.frame().center, 'stopped');
        }
        return;
      }
    }
  }
  next(tick: number, measured: Measurement): Command['targets'] | undefined {
    this.tick = tick;
    for (const hand of [this.hands.left, this.hands.right]) sampleContacts(hand, measured);
    for (const op of this.active) {
      const reason = op.sample(this.period) ?? (op.expired(tick) ? 'timeout' : undefined);
      if (reason) {
        op.observe(tick, this.world.joints(), this.period / this.hz);
        op.end(reason, tick);
        this.active.delete(op);
      }
    }
    const host = this.kernelHost();
    for (const exec of this.activeExecs) {
      exec.samplePhysics(tick, host);
      if (isExecutionTerminal(exec.receipt)) this.activeExecs.delete(exec);
    }
    if (tick % this.period !== 0) return;
    const dt = this.period / this.hz;
    const allJoints = this.world.joints();
    if (this.pending.length || this.pendingExecs.length) this.admit(tick, allJoints);
    const targets: Command['targets'] = {};
    for (const hand of [this.hands.left, this.hands.right]) {
      this.driveHand(hand, tick, dt, allJoints, targets);
    }
    for (const op of this.active) {
      op.observe(tick, allJoints, dt);
      if (terminal(op.status)) this.active.delete(op);
    }
    for (const exec of this.activeExecs) {
      exec.observeControl(tick, allJoints, dt, host, targets);
      if (isExecutionTerminal(exec.receipt)) this.activeExecs.delete(exec);
    }
    return Object.keys(targets).length ? targets : undefined;
  }
  private driveHand(
    hand: TeleopLimb,
    tick: number,
    dt: number,
    allJoints: number[],
    targets: Record<string, number>,
  ) {
    const latched = updateContacts(hand);
    // Measure actual fingertip frame from proprioceptive robot joints (zero privileged info).
    const measuredQ = hand.jointSlots.map((slot, i) => (slot >= 0 ? allJoints[slot] : hand.q[i]));
    hand.prevMeasuredCenter = [...hand.measuredCenter];
    hand.measuredCenter = [...hand.frame(hand.fk(measuredQ)).center];

    // Gentle post-release lift once fingers have opened clear of the object.
    if (hand.pendingRetractM > 0 && !hand.contact) {
      const targetSynergy = hand.isSynergyMode() ? hand.targetClosure * MAX_SYNERGY : hand.targetClosure;
      const openEnough = hand.activeDigits().every((d) => Math.abs(hand.digitClosure[d] - targetSynergy) < 0.22);
      if (openEnough) {
        const lift = hand.pendingRetractM;
        hand.pendingRetractM = 0;
        this.activateFromCurrent(hand);
        hand.move = undefined;
        hand.moveS = 0;
        hand.goalCenter = this.clampTarget(add(hand.frame().center, [0, 0, lift]));
        hand.profile = 'slow';
        hand.resetMotionTrackers('reached', true, true, true, false);
      }
    }

    // Joint-space Home trajectory: smooth minimum-jerk unwind directly in joint space.
    if (hand.homing && hand.homePlan) {
      hand.homePlan.elapsed += this.period;
      const s = clamp(hand.homePlan.elapsed / hand.homePlan.ticks, 0, 1);
      const w = ease(s);
      const qArm = mix(hand.homePlan.startQ, hand.home.slice(0, 7), w);
      const qFingers = mix(hand.homePlan.startFingers, hand.hand.rest, w);
      hand.q = [...qArm, ...qFingers];
      const nowFrame = hand.frame();
      hand.refCenter = [...nowFrame.center];
      hand.refAxes = nowFrame.axes;
      hand.errorM = 0;
      hand.lagM = length(sub(nowFrame.center, hand.measuredCenter));
      if (s >= 1) {
        hand.homing = false;
        hand.homePlan = undefined;
        hand.active = false;
        hand.goalCenter = [...nowFrame.center];
        hand.goalAxes = nowFrame.axes;
        hand.linVel = [0, 0, 0];
        hand.stopReason = 'reached';
        hand.stopDetail = undefined;
      }
      hand.issue(targets);
      return;
    }

    // Joint-space minimum-jerk glide (`path: "joint"` or large wrist turnover): bypasses Cartesian wrist singularities.
    if (hand.jointGlide) {
      hand.jointGlide.elapsed += this.period;
      const s = clamp(hand.jointGlide.elapsed / hand.jointGlide.ticks, 0, 1);
      const w = ease(s);
      const qArm = hand.admitArm(mix(hand.jointGlide.startQ, hand.jointGlide.goalQ, w));
      hand.q.splice(0, 7, ...qArm);
      updateFingers(hand, latched, dt);
      const nowFrame = hand.frame();
      hand.refCenter = [...nowFrame.center];
      hand.refAxes = nowFrame.axes;
      hand.errorM = length(sub(hand.goalCenter, nowFrame.center));
      hand.lagM = length(sub(nowFrame.center, hand.measuredCenter));
      if (s >= 1) {
        hand.jointGlide = undefined;
        hand.linVel = [0, 0, 0];
        hand.stopReason = 'reached';
        hand.stopDetail = undefined;
      }
      hand.issue(targets);
      return;
    }

    if (!hand.active || (!hand.move && hand.stopReason !== 'moving')) {
      updateFingers(hand, latched, dt);
      hand.issue(targets);
      if (!hand.active) hand.errorM = 0;
      hand.lagM = length(sub(hand.frame().center, hand.measuredCenter));
      return;
    }

    // A digit-only edit must leave the already loaded arm command intact.
    if (hand.path?.digitsOnly) {
      const path = hand.path;
      path.progress++;
      updateFingers(hand, latched, dt);
      path.fingers!(ease(path.progress / path.periods));
      if (path.progress >= path.periods) hand.haltAt(hand.frame().center, 'reached');
      hand.issue(targets);
      return;
    }

    const q0 = hand.q.slice(0, 7);
    const prevPose = hand.fk(hand.q);
    const prevFrame = hand.frame(prevPose);
    const prevCenter = prevFrame.center;
    const prevAxes = prevFrame.axes;
    const intendedGoal: Vec3 = [...hand.goalCenter];
    const wasMoving = hand.stopReason === 'moving';
    const otherCore = hand.guardCollision ? this.ik.otherCoreSpheres(hand) : [];

    // Tether virtual reference near actual pose so the spring never winds up while sliding along a limit or barrier.
    if (!hand.move && !hand.path) {
      const lead = sub(hand.refCenter, prevCenter);
      const leadLen = length(lead);
      if (leadLen > 0.018) hand.refCenter = add(prevCenter, scale(lead, 0.018 / leadLen));
      if (axesAngleRad(prevAxes, hand.refAxes) > 12 * DEG) {
        hand.refAxes = stepAxes(prevAxes, hand.refAxes, 12 * DEG);
      }
    }

    const path = hand.path;
    const previousProgress = path?.progress ?? 0;
    let candidateRef: Frame;
    if (hand.path) {
      candidateRef = advancePath(hand.path);
      hand.refCenter = candidateRef.center;
      hand.refAxes = candidateRef.axes;
      updateFingers(hand, latched, dt);
      hand.path.fingers?.(ease(hand.path.progress / hand.path.periods));
    } else if (hand.move) {
      const prevErr = length(sub(hand.refCenter, prevCenter));
      // Keep arc moving briskly even when CBF deflects around a surface so tangential sliding never crawls.
      const pace = prevErr > 0.035 ? clamp(1 - (prevErr - 0.035) / 0.07, 0.65, 1) : 1;
      hand.moveS = Math.min(1, hand.moveS + (this.period / hand.move.ticks) * pace);
      const virtualTick = hand.move.start + hand.moveS * hand.move.ticks - this.period;
      const ref = hand.along(virtualTick, this.period);
      updateFingers(hand, latched, dt);
      if (hand.moveS >= 1) {
        hand.move = undefined;
        hand.moveS = 0;
        hand.refCenter = [...hand.goalCenter];
        hand.refAxes = hand.goalAxes;
        candidateRef = { center: hand.refCenter, axes: hand.refAxes };
      } else if (ref) {
        hand.refCenter = [...ref.center];
        hand.refAxes = ref.axes;
        candidateRef = ref;
      } else {
        candidateRef = { center: hand.refCenter, axes: hand.refAxes };
      }
    } else {
      const params = PROFILE_PARAMS[hand.profile];
      const scaleRate = hand.speed * hand.syncScale;
      const vMax = params.vMax * scaleRate;
      const aMax = params.aMax * Math.max(0.4, scaleRate);
      const wMax = params.wMax * scaleRate;

      // Smooth trapezoidal + soft-landing linear velocity control.
      const diff = sub(hand.goalCenter, hand.refCenter);
      const dist = length(diff);
      if (dist > 1e-6) {
        const vBrake = Math.sqrt(2 * aMax * dist);
        const vTaper = Math.max(0.014, dist * 9);
        const vTarget = Math.min(vMax, vBrake, vTaper);
        const desiredVel = scale(diff, vTarget / dist);
        const dv = sub(desiredVel, hand.linVel);
        const dvMag = length(dv);
        const maxDv = aMax * dt;
        hand.linVel = dvMag > maxDv ? add(hand.linVel, scale(dv, maxDv / dvMag)) : desiredVel;
        const step = scale(hand.linVel, dt);
        if (length(step) >= dist) {
          hand.refCenter = [...hand.goalCenter];
          hand.linVel = [0, 0, 0];
        } else {
          hand.refCenter = add(hand.refCenter, step);
        }
      } else {
        hand.linVel = [0, 0, 0];
      }

      updateFingers(hand, latched, dt);
      hand.refAxes = stepAxes(hand.refAxes, hand.goalAxes, wMax * DEG * dt);
      candidateRef = { center: hand.refCenter, axes: hand.refAxes };
    }

    // Directional compliance / admittance: absorb external contact deflection along designated free axes
    // so constrained articulated motions (doors, drawers, lids, pegs) follow their manifold without binding.
    if (hand.compliance) {
      const comp = hand.compliance;
      const deflection = sub(hand.measuredCenter, prevCenter);
      let deltaYield: Vec3 = [0, 0, 0];
      const stepFactor = clamp(comp.gain * 0.28, 0.03, 0.35);
      for (let i = 0; i < 3; i++) {
        if (!comp.axes[i]) continue;
        const proj = dot(deflection, comp.basis[i]);
        if (Math.abs(proj) > 0.0015) {
          deltaYield = add(deltaYield, scale(comp.basis[i], proj * stepFactor));
        }
      }
      if (length(deltaYield) > 1e-6) {
        let nextYield = add(comp.yielded, deltaYield);
        const yLen = length(nextYield);
        if (yLen > comp.maxYieldM) nextYield = scale(nextYield, comp.maxYieldM / yLen);
        const applied = sub(nextYield, comp.yielded);
        comp.yielded = nextYield;
        hand.goalCenter = this.clampTarget(add(hand.goalCenter, applied));
      }
      if (length(comp.yielded) > 1e-6) {
        const shifted = this.clampTarget(add(candidateRef.center, comp.yielded));
        candidateRef = { center: shifted, axes: candidateRef.axes };
        hand.refCenter = shifted;
      }
    }

    // Advance arm via CBF-constrained task-priority differential IK (no post-hoc rollback!).
    const stepInfo = this.ik.constrainedStep(hand, candidateRef, q0, prevPose, prevFrame, otherCore);
    if (path) {
      const rates = this.world.spec.armTracker.velocityRadS;
      const ratio = Math.max(1, ...q0.map((v, i) => Math.abs(hand.q[i] - v) / (rates[i] * dt)));
      if (ratio > 1) {
        // Interpolate between admitted arm configurations. Slow every channel by the same fraction.
        hand.q.splice(0, 7, ...q0.map((v, i) => v + (hand.q[i] - v) / ratio));
        path.progress = previousProgress + (path.progress - previousProgress) / ratio;
        candidateRef = path.sample(ease(path.progress / path.periods));
        path.fingers?.(ease(path.progress / path.periods));
        hand.refCenter = candidateRef.center;
        hand.refAxes = candidateRef.axes;
        const limited = this.recent.get(hand)?.status.limited ?? this.latestExec?.receipt.limited;
        if (limited && !limited.includes('jointRate')) limited.push('jointRate');
      }
      if (path.progress >= path.periods) hand.path = undefined;
    }
    if (stepInfo.barrierHit) {
      hand.barrierRecent = 8;
      hand.barrierDetail = stepInfo.barrierDetail ?? stepInfo.clearDetail ?? hand.barrierDetail;
    } else if (hand.barrierRecent > 0) {
      hand.barrierRecent--;
    }

    const solvedFrame = hand.frame();
    const solvedCenter = solvedFrame.center;
    const solvedAxes = solvedFrame.axes;
    const posErr = length(sub(solvedCenter, candidateRef.center));
    const axesErrDeg = axesAngleRad(solvedAxes, candidateRef.axes) / DEG;
    const lagVec = sub(solvedCenter, hand.measuredCenter);
    hand.lagM = length(lagVec);
    hand.errorM = posErr;

    const remDist = length(sub(hand.goalCenter, solvedCenter));
    const angDist = axesAngleRad(solvedAxes, hand.goalAxes) / DEG;
    const targetDist = length(sub(hand.goalCenter, hand.refCenter));
    const inFlight = hand.path !== undefined || hand.move !== undefined || remDist > 0.004 || angDist > 1.2;

    // 1. Progress & Boundary Convergence Check (replaces brittle rollback gates).
    // 1a. Workspace reach saturation: if unobstructed IK sustains tracking error above REACH_TOLERANCE_M,
    // stop right at the kinematic boundary instead of creeping sideways along the reach sphere.
    if (wasMoving && hand.guardReach && inFlight && hand.barrierRecent === 0 && !stepInfo.barrierHit && posErr > REACH_TOLERANCE_M) {
      hand.reachSatCount++;
      if (hand.reachSatCount >= 8 && remDist > 0.008) {
        hand.haltAt(solvedCenter, 'unreachable', describeAxisDelta(sub(intendedGoal, solvedCenter)));
        hand.errorM = Math.max(posErr, remDist);
        hand.issue(targets);
        return;
      }
    } else {
      hand.reachSatCount = 0;
    }

    // 1b. Zero-progress convergence check for CBF barriers (after tangential sliding) and orientation limits.
    // While >1.2 cm from the position goal, require genuine position progress (2 mm) so wrist re-orientation
    // while pushed against a barrier never masks a stalled translation; once positioned, track angular progress.
    const madeProgress =
      remDist > 0.012
        ? remDist < hand.bestRemDist - 0.002
        : angDist < hand.bestAngDist - 1.2;
    if (madeProgress) {
      hand.bestRemDist = Math.min(hand.bestRemDist, remDist);
      hand.bestAngDist = Math.min(hand.bestAngDist, angDist);
      hand.blockedCount = 0;
    } else if (
      wasMoving &&
      inFlight &&
      (stepInfo.barrierHit || posErr > 0.006 || axesErrDeg > 3.0 || (!hand.move && !hand.path && targetDist < 0.002))
    ) {
      hand.blockedCount++;
      if (hand.blockedCount >= 10) {
        // Position arrived within 1 cm and only a minor wrist-limit orientation trim remains: treat as reached.
        if (!hand.coordinated && remDist <= 0.01 && angDist <= 15 && hand.barrierRecent === 0 && !stepInfo.barrierHit) {
          hand.haltAt(solvedCenter, 'reached');
          hand.errorM = posErr;
          hand.issue(targets);
          return;
        }
        const boundaryStuck = remDist > 0.008 || angDist > 3.5;
        if (boundaryStuck) {
          const isCollision = hand.guardCollision && (hand.barrierRecent > 0 || stepInfo.minClear < 0.008);
          if (isCollision) {
            hand.haltAt(solvedCenter, 'collision', hand.barrierDetail ?? stepInfo.clearDetail ?? 'body');
            hand.errorM = Math.max(posErr, remDist);
            hand.issue(targets);
            return;
          }
          if (hand.guardReach) {
            hand.haltAt(solvedCenter, 'unreachable', describeAxisDelta(sub(intendedGoal, solvedCenter)));
            hand.errorM = Math.max(posErr, remDist);
            hand.issue(targets);
            return;
          }
        }
      }
    }

    // 2. Contact Guard (`until: 'contact'`): halt cleanly on first new digit contact or proprioceptive contact resistance.
    if (wasMoving && hand.until === 'contact') {
      let hitDigit = -1;
      for (let d = 0; d < 5; d++) {
        if (!hand.contactBaseline[d] && latched[d]) {
          hand.contactProbeStreak[d]++;
          if (hand.contactProbeStreak[d] >= 2) {
            hitDigit = d;
            break;
          }
        } else {
          hand.contactProbeStreak[d] = 0;
        }
      }
      const travelVec = sub(intendedGoal, hand.moveStartCenter);
      const travelLen = length(travelVec);
      const traveled = length(sub(hand.measuredCenter, hand.moveStartCenter));
      let hitResist = false;
      if (travelLen > 0.004 && traveled > 0.0015) {
        const motionDir = scale(travelVec, 1 / travelLen);
        if (dot(lagVec, motionDir) > 0.014) {
          hand.contactResistanceCount++;
          if (hand.contactResistanceCount >= 3) hitResist = true;
        } else {
          hand.contactResistanceCount = 0;
        }
      }
      if (hitDigit >= 0 || hitResist) {
        if (hitResist) hand.q.splice(0, 7, ...measuredQ.slice(0, 7));
        const stopPos = hitResist ? hand.frame().center : solvedCenter;
        hand.haltAt(stopPos, 'contact', hitDigit >= 0 ? DIGITS[hitDigit] : describeAxisDelta(lagVec));
        hand.errorM = 0;
        hand.issue(targets);
        return;
      }
    }

    // 3. Slip Guard (`stopOnSlip`): halt if a held object slips out of grasp during motion.
    if (wasMoving && hand.stopOnSlip && hand.hadHeld && hand.targetClosure >= 0.72) {
      if (!hand.held) {
        hand.slipCount++;
        if (hand.slipCount >= 6) {
          hand.haltAt(solvedCenter, 'slipped', 'lost grasp');
          hand.issue(targets);
          return;
        }
      } else {
        hand.slipCount = 0;
      }
    }

    // 4. Stall / Obstruction Guard (`guardStall`): detect sustained physical blockage and shed spring windup.
    if (wasMoving && hand.guardStall && inFlight) {
      const baseStall = PROFILE_PARAMS[hand.profile].stallM;
      // Allow elastic impedance deflection under heavy loads (e.g. lifting a pot) or flat-palm pushing without shedding force.
      const loadBearing = hand.held || hand.mode === 'cup' || hand.mode === 'hook' || hand.mode === 'blade';
      const stallThreshold = loadBearing ? Math.max(baseStall, 0.034) : baseStall;
      const movedM = length(sub(hand.measuredCenter, hand.prevMeasuredCenter));
      // When directional compliance is active, ignore deflection along free/compliant axes when checking stall.
      let effectiveLagM = hand.lagM;
      if (hand.compliance) {
        let stiffLag: Vec3 = [...lagVec];
        for (let i = 0; i < 3; i++) {
          if (hand.compliance.axes[i]) {
            const p = dot(stiffLag, hand.compliance.basis[i]);
            stiffLag = sub(stiffLag, scale(hand.compliance.basis[i], p));
          }
        }
        effectiveLagM = length(stiffLag);
      }
      if (effectiveLagM > stallThreshold && movedM < 0.0012) {
        hand.stallCount++;
        if (hand.stallCount >= 10) {
          // Pull arm joints back to measured pose to immediately release stored actuator force.
          hand.q.splice(0, 7, ...measuredQ.slice(0, 7));
          const safeMeasured = hand.frame().center;
          hand.haltAt(safeMeasured, 'stall', describeAxisDelta(lagVec));
          hand.errorM = 0;
          hand.issue(targets);
          return;
        }
      } else {
        hand.stallCount = 0;
      }
    } else {
      hand.stallCount = 0;
    }

    // 5. Normal arrival transition.
    const arrived =
      !hand.path && !hand.move &&
      ((remDist <= 0.005 && angDist <= 1.5) || (!hand.guardReach && targetDist <= 0.0025 && axesErrDeg <= 2));
    if (wasMoving && arrived) {
      hand.stopReason = 'reached';
      hand.stopDetail = undefined;
      hand.until = 'reached';
      hand.syncScale = 1;
      hand.linVel = [0, 0, 0];
      hand.refCenter = [...solvedCenter];
      hand.refAxes = solvedAxes;
    }

    hand.issue(targets);
  }
  protected captureState(): TeleopState {
    const joints = this.world.joints();
    const read = (hand: TeleopLimb): TeleopHandState => {
      const measured = hand.jointSlots.map(i => joints[i]);
      const pose = hand.frame(hand.fk(measured));
      const opFromExec = (ex?: ProgramExecution): OperationStatus | undefined => {
        if (!ex) return undefined;
        const r = ex.receipt;
        return {
          id: r.id,
          side: ex.hands.length > 1 ? 'both' : hand.side,
          phase: r.status === 'done' || r.status === 'trapped' ? 'finished' : r.status,
          ...(r.reason !== undefined && { reason: r.reason }),
          ...(r.startTick !== undefined && { startTick: r.startTick }),
          ...(r.endTick !== undefined && { endTick: r.endTick }),
          limited: r.limited,
          ...(r.supportSatisfied !== undefined && { supportSatisfied: r.supportSatisfied }),
          ...(r.contactDigit !== undefined && { contactDigit: r.contactDigit }),
          progress: r.progress,
        };
      };
      const operation = this.recent.get(hand)?.status ?? opFromExec(this.recentExec.get(hand));
      // The IK result is provisional until the observed joints settle.
      const reason = operation && !terminal(operation)
        ? operation.phase === 'stopping' ? 'stopping' : 'moving'
        : stopReasons.find(name => name === operation?.reason) ?? hand.stopReason;
      const f = hand.frame();
      return {
        side: hand.side,
        active: hand.active,
        mode: hand.mode,
        force: hand.force,
        approach: hand.approach,
        profile: hand.profile,
        closure: hand.targetClosure,
        apertureM: Math.round(closureToApertureM(hand, hand.targetClosure, hand.mode) * 10000) / 10000,
        digitRoles: [...hand.digitRoles] as TeleopHandState['digitRoles'],
        actual: [...f.center] as Vec3,
        reference: [...hand.refCenter] as Vec3,
        measured: pose.center,
        measuredAxes: pose.axes,
        measuredFingersDeg: measured.slice(7).map(v => Math.round(v / DEG * 10) / 10),
        freshContacts: digits.filter((_, i) => hand.fresh[i]),
        ...(operation && { operation: structuredClone(operation) }),
        target: [...hand.goalCenter] as Vec3,
        axes: f.axes.map(v => [...v] as Vec3) as Axes,
        yawDeg: Math.round(hand.yawDeg * 10) / 10,
        pitchDeg: Math.round(hand.pitchDeg * 10) / 10,
        rollDeg: Math.round(hand.rollDeg * 10) / 10,
        reachable: hand.stopReason !== 'unreachable' && hand.stopReason !== 'collision' && hand.errorM <= REACH_TOLERANCE_M,
        errorM: hand.errorM,
        lagM: hand.lagM,
        contact: hand.contact,
        digitsContact: [...hand.digitsContact] as [boolean, boolean, boolean, boolean, boolean],
        held: hand.held,
        moving: reason === 'moving' || reason === 'stopping',
        stopReason: reason,
        ...(hand.stopDetail !== undefined && { stopDetail: hand.stopDetail }),
      };
    };
    const latest = this.latest?.status;
    const execution = this.latestExec?.receipt;
    return {
      left: read(this.hands.left),
      right: read(this.hands.right),
      ...(latest && { latest: structuredClone(latest) }),
      ...(execution && { execution: structuredClone(execution) }),
    };
  }
}
