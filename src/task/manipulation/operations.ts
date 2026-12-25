import type { Vec3 } from '../../sim/contract';
import { length, sub, type Frame, type Axes } from '../teachers/limb';
import type { ManipulationIntent, TeleopSide, TeleopTargetSide } from './action';
import { planFingers, type TeleopLimb } from './hand';
import { ContactGuard } from './feedback';
import { at, axesAngleRad, DEG, planMotion } from './motion';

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

interface Track {
  hand: TeleopLimb;
  start: Frame;
  goal: Frame;
  offset: Vec3;
  lastQ: number[];
  lastTarget: number[];
  stable: number;
  fingers?: ReturnType<typeof planFingers>;
}

export const terminal = (s: OperationStatus) => s.phase === 'finished' || s.phase === 'rejected';

// Owns an operation across all participating limbs. One receipt survives interruption or replacement.
export class Operation {
  readonly status: OperationStatus;
  private tracks: Track[] = [];
  private deadline = Infinity;
  private guard?: ContactGuard;
  checkSupport() {
    if (this.action.support || this.action.contactDigits) this.guard = new ContactGuard(this.hands[0], this.action);
    if (this.action.support) this.status.supportSatisfied = this.guard?.supported;
    return this.status.supportSatisfied !== false;
  }
  sample(period: number) {
    if (!this.guard) return;
    const reason = this.guard.sample(period);
    if (this.action.support) this.status.supportSatisfied = this.guard.supported;
    if (this.guard.touched) this.status.contactDigit = this.guard.touched;
    return reason;
  }
  constructor(readonly action: ManipulationIntent, readonly hands: TeleopLimb[], id: number) {
    this.status = { id, side: action.side, phase: 'pending', limited: [], progress: {} };
  }

  reject(reason: string, tick: number) {
    Object.assign(this.status, { phase: 'rejected', reason, endTick: tick });
  }

  begin(tick: number, joints: number[], camera: Axes, hz: number, period: number, constrain: (center: Vec3) => Vec3) {
    const { action, status } = this;
    status.startTick = tick;
    status.phase = action.type === 'stop' ? 'stopping' : 'running';
    this.deadline = tick + Math.ceil((action.timeoutS ?? 8) * hz);
    this.tracks = this.hands.map(hand => {
      const lastQ = hand.jointSlots.map(i => joints[i]);
      const pose = hand.fk(lastQ);
      const start = hand.frame(pose);
      hand.measuredCenter = start.center;
      if (action.type === 'nudge' || action.type === 'orient') {
        hand.coordinated = true;
        hand.path = planMotion(hand, action, pose, camera, period / hz, constrain);
      }
      const fingers = action.fingers && planFingers(hand, action.fingers, status.limited);
      if (fingers && hand.path) {
        const { velocityRadS, accelerationRadS2 } = hand.handLimits;
        const seconds = Math.max(1.875 * fingers.distance / velocityRadS, Math.sqrt(5.78 * fingers.distance / accelerationRadS2));
        hand.path.periods = Math.max(hand.path.periods, Math.ceil(seconds * hz / period));
        hand.path.fingers = fingers.sample;
      }
      const goal = { center: hand.path?.requestedCenter ?? hand.goalCenter, axes: hand.goalAxes };
      if (action.type === 'move' && length(sub(goal.center, action.center)) > 1e-8) {
        status.limited.push('workspace');
        goal.center = action.center;
      }
      const offset: Vec3 = hand.path?.offset ?? [0, 0, 0];
      return { hand, start, goal, offset, fingers, lastQ, lastTarget: hand.q.slice(), stable: 0 };
    });
    if (action.type === 'nudge' || action.type === 'orient') {
      const periods = Math.max(...this.hands.map(h => h.path!.periods));
      if (action.coupled !== false) for (const h of this.hands) h.path!.periods = periods;
    }
  }

  end(reason: string, tick: number) {
    for (const hand of this.hands) {
      hand.coordinated = false;
      hand.path = undefined;
      if (reason !== 'reached' && reason !== 'replaced') {
        hand.freezeFingers = true;
        if (hand.stopReason === 'moving' || hand.homing || hand.pendingRetractM)
          hand.haltAt(hand.frame().center, reason === 'contact' ? 'contact' : 'stopped', this.guard?.touched);
      }
    }
    Object.assign(this.status, { phase: 'finished', reason, endTick: tick });
  }

  expired(tick: number) {
    return tick >= this.deadline;
  }

  observe(tick: number, joints: number[], dt: number) {
    const { action, status } = this;
    let ready = true, stable = true;
    let failure: string | undefined;
    for (const track of this.tracks) {
      const { hand, start, offset } = track;
      const q = hand.jointSlots.map(i => joints[i]);
      const measured = hand.frame(hand.fk(q));
      if (action.type === 'grip') track.goal = { center: hand.goalCenter, axes: hand.goalAxes };
      const p = at(measured, offset);
      const remainingM = length(sub(at(track.goal, offset), p));
      // Report the residual to the original request but settle against the bounded command.
      const targetErrorM = status.limited.includes('workspace')
        ? length(sub(at({ center: hand.goalCenter, axes: track.goal.axes }, offset), p)) : remainingM;
      const remainingDeg = axesAngleRad(measured.axes, track.goal.axes) / DEG;
      const fingerErrorDeg = track.fingers?.errorDeg(q);
      status.progress[hand.side] = { deltaM: sub(p, at(start, offset)), remainingM, remainingDeg, fingerErrorDeg };
      const quiet = q.every((v, i) => Math.abs(v - track.lastQ[i]) <= dt * 1.5 * DEG);
      const targetStill = hand.q.every((v, i) => Math.abs(v - track.lastTarget[i]) < 1e-5);
      track.lastTarget = hand.q.slice();
      track.lastQ = q;
      const stopped = action.type === 'stop';
      const why = hand.stopReason;
      if (!stopped && why !== 'moving' && why !== 'reached' && why !== 'idle') failure = why;
      const tolerance = action.type === 'nudge' && !action.wrist && action.deltaM && length(action.deltaM) <= 0.005
        ? 0.0005 : 0.005;
      const achieved = stopped || (status.supportSatisfied !== false && why !== 'moving' && !hand.pendingRetractM &&
        targetErrorM <= tolerance && remainingDeg <= 1.5 && (fingerErrorDeg ?? 0) <= 2);
      track.stable = achieved && quiet && targetStill ? track.stable + 1 : 0;
      ready &&= achieved;
      stable &&= track.stable >= 3;
    }
    if (failure) this.end(failure, tick);
    else if (stable) {
      const clipped = status.limited.some(name => name !== 'jointRate');
      const reason = action.type === 'stop' ? 'stopped' : action.contactDigits ? 'no_contact' : clipped ? 'limited' : 'reached';
      this.end(reason, tick);
    }
    else if (action.type !== 'stop') status.phase = ready ? 'settling' : 'running';
  }
}
