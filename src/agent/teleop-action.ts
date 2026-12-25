import { Value } from '@sinclair/typebox/value';
import { teleopTools } from './teleop-tools';
import { InputError, type Vec3 } from '../sim/contract';
import type { OperationStatus } from '../task/manipulation/operations';
import { readIntent, speedProfiles, type TeleopHandState } from '../task/teleop';

const round3 = (n: number) => Math.round(n * 1000) / 1000;

export function compactHand(h: TeleopHandState, tableTopM: number) {
  return {
    actual: [round3(h.actual[0]), round3(h.actual[1]), round3(h.actual[2])] as Vec3,
    measured: h.measured.map(round3),
    palmDir: [round3(-h.measuredAxes[2][0]), round3(-h.measuredAxes[2][1]), round3(-h.measuredAxes[2][2])] as Vec3,
    jawDir: [round3(h.measuredAxes[0][0]), round3(h.measuredAxes[0][1]), round3(h.measuredAxes[0][2])] as Vec3,
    measuredAxes: h.measuredAxes.map(v => v.map(round3)),
    fingersDeg: h.measuredFingersDeg,
    freshContacts: h.freshContacts,
    digitRoles: h.digitRoles,
    apertureM: h.apertureM,
    operation: h.operation,
    heightAboveTableM: round3(h.measured[2] - tableTopM),
    target: [round3(h.target[0]), round3(h.target[1]), round3(h.target[2])] as Vec3,
    mode: h.mode,
    approach: h.approach,
    closure: round3(h.closure),
    reachable: h.reachable,
    contact: h.contact,
    digitsContact: h.digitsContact,
    held: h.held,
    moving: h.moving,
    stopReason: h.stopReason,
    ...(h.stopDetail !== undefined && { stopDetail: h.stopDetail }),
  };
}

export function validateObservation(req: unknown) {
  if (!Value.Check(teleopTools[0].parameters, req)) throw new InputError('/observe', 'Invalid observation parameters');
}

// Hosts supply camera calibration. The remaining action semantics are shared.
export function agentAction(
  tool: string,
  request: Record<string, unknown>,
  project: (u: number, v: number, height: number) => Vec3 | undefined,
) {
  if ('type' in request || 'tool' in request) throw new InputError('/tool', 'Unexpected nested command');
  const { wait, frames, grid, crop, maxWaitS, driftPolicy, side = 'left', ...args } = request;
  validateObservation({ frames, grid, crop });
  if (driftPolicy !== undefined && driftPolicy !== 'abort' && driftPolicy !== 'continue')
    throw new InputError('/driftPolicy', 'Expected abort or continue');
  if (wait !== undefined && wait !== 'done' && (typeof wait !== 'number' || !Number.isFinite(wait) || wait < 0 || wait > 8))
    throw new InputError('/wait', 'Expected done or 0 to 8 simulation seconds');
  if (maxWaitS !== undefined && (typeof maxWaitS !== 'number' || !Number.isFinite(maxWaitS) || maxWaitS <= 0 || maxWaitS > 30))
    throw new InputError('/maxWaitS', 'Expected up to 30 simulation seconds');
  if (tool === 'move') {
    const { pixel, heightAboveTableM = 0.08, center, ...motion } = args;
    if ((pixel === undefined) === (center === undefined))
      throw new InputError('/move', 'Provide either pixel or center');
    if (center !== undefined && args.heightAboveTableM !== undefined)
      throw new InputError('/move', 'Height only applies to a pixel target');
    let target = center;
    if (pixel !== undefined) {
      if (!Array.isArray(pixel) || pixel.length !== 2 || !pixel.every(n => Number.isFinite(n) && n >= 0 && n <= 1000) ||
          typeof heightAboveTableM !== 'number' || !Number.isFinite(heightAboveTableM))
        throw new InputError('/pixel', 'Invalid pixel or height');
      target = project(pixel[0], pixel[1], heightAboveTableM);
      if (!target) throw new InputError('/pixel', 'Could not raycast pixel onto target height plane');
    }
    const action = readIntent({ ...motion, type: 'move', side, center: target });
    return { action, resolvedCenter: (target as Vec3).map(round3) as Vec3 };
  }
  if (tool === 'stop_or_home') {
    const { action = 'stop', ...motion } = args;
    // The shared tool accepts a home speed profile. A stop always interrupts immediately.
    if (action === 'stop' && speedProfiles.some(profile => motion.profile === profile)) delete motion.profile;
    if (action !== 'stop' && action !== 'home') throw new InputError('/action', 'Expected stop or home');
    return { action: readIntent({ ...motion, type: action, side }) };
  }
  if (!['grasp', 'nudge', 'orient'].includes(tool)) throw new InputError('/tool', 'Unknown tool');
  return { action: readIntent({ ...args, type: tool === 'grasp' ? 'grip' : tool, side }) };
}

export async function waitForOperation(
  request: { wait?: unknown; maxWaitS?: unknown },
  read: () => OperationStatus | undefined,
  advance: (seconds: number, done?: () => boolean) => Promise<void>,
) {
  const max = Number(request.maxWaitS ?? 8.2);
  if (typeof request.wait === 'number') {
    if (request.wait > 0) await advance(Math.min(request.wait, max));
    return;
  }
  await advance(max, () => {
    const op = read();
    return !op || op.phase === 'finished' || op.phase === 'rejected';
  });
}

export const priority = {
  slipped: 6, support_lost: 6, collision: 5, stall: 5, unreachable: 4, timeout: 4,
  contact: 3, held: 3, goal_met: 2, reached: 1,
};
export type EventType = keyof typeof priority;
export const critical = new Set<EventType>(['slipped', 'support_lost', 'collision', 'stall', 'unreachable', 'timeout']);

export function handEvents(prev: TeleopHandState, cur: TeleopHandState, emit: (type: EventType, detail?: string) => void) {
  if (!prev.contact && cur.contact) emit('contact', cur.stopDetail);
  if (!prev.held && cur.held) emit('held');
  const reason = cur.stopReason;
  const changed = prev.stopReason !== reason;
  if ((changed && reason === 'slipped') || (prev.held && !cur.held && cur.closure >= 0.72))
    emit('slipped', cur.stopDetail ?? 'lost grasp');
  if (changed && (reason === 'support_lost' || reason === 'collision' || reason === 'unreachable' || reason === 'stall' || reason === 'timeout'))
    emit(reason, cur.stopDetail);
  if (changed && prev.moving && (reason === 'reached' || (reason === 'contact' && (prev.contact || !cur.contact))))
    emit(reason, cur.stopDetail);
}
