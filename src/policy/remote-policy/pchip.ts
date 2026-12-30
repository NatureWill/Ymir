import { InputError, isObject, type Workcell } from '../../sim/contract';
import type { RemotePolicyBlock, RemotePolicyEntry, RemotePolicyTrace } from '../../sim/recording';
import type { Actuator, Geometry, RemotePolicyController, ControllerProfile } from './controller';
import { brandLabel, tracePath } from './registry';
import {
  admit,
  admitted,
  EntrySettle,
  entryPeriods,
  entryRows,
  entryTimeoutTicks,
  publicationTicks,
  reconstruct,
  replyTicks,
  settleConfirmTicks,
} from './profile';

// Returns the tick block 0 starts: after the move and its settle wait, or the horizon if it cut them.
function entered(entry: RemotePolicyEntry, first: number[], horizon: number, spec: Workcell) {
  const target = admit(spec, first),
    periods = entry.durationTicks / publicationTicks,
    moving = entry.startTick + publicationTicks,
    settled = moving + publicationTicks * entry.submitted.length;
  // Offline readers lack the training FK, so the Arm terms of the duration rule are not rechecked.
  if (
    !Number.isSafeInteger(periods) ||
    publicationTicks * (1 + periods) + settleConfirmTicks >= entryTimeoutTicks ||
    periods < entryPeriods(undefined, entry.measured, target)
  )
    throw new InputError(tracePath('entry'), 'Entry duration violates the profile');
  const plan = entryRows(entry.measured, target, periods);
  if (
    !admitted(
      entry.submitted,
      entry.submitted.map((_, i) => plan[Math.min(i, periods)]),
      spec
    )
  )
    throw new InputError(tracePath('entry'), 'Entry targets differ from the profile');
  if (settled >= horizon) {
    if (entry.submitted.length !== Math.max(0, Math.ceil((horizon - moving) / publicationTicks)))
      throw new InputError(tracePath('entry'), 'Entry ends before the horizon without starting block 0');
    return horizon;
  }
  if (
    settled - moving - entry.durationTicks < settleConfirmTicks ||
    settled - entry.startTick >= entryTimeoutTicks
  )
    throw new InputError(tracePath('entry'), 'Entry settle wait violates the profile');
  return settled;
}

// Joint PCHIP holds the last target through each reply wait and moves to the first block through an entry.
class Pchip implements RemotePolicyController {
  readonly header = {};
  // The last dispatched row of the previous block.
  private previous?: number[];
  // The dispatched rows of the accepted reply, kept through the entry.
  private rows?: number[][];
  private plan?: number[][];
  private settle?: EntrySettle;
  constructor(
    private spec: Workcell,
    private geometry?: Geometry,
    private entry?: RemotePolicyEntry
  ) {}
  wait() {
    return replyTicks;
  }
  exposures(step: number, start: number) {
    return [120, 240, 360, 480].map((offset) => start + (step ? 2 * publicationTicks : 0) + offset);
  }
  private follow(action: number[][]) {
    const rows = reconstruct(action, this.previous);
    this.previous = rows.at(-1);
    return rows;
  }
  async coast(run: Actuator, until: number) {
    await run.submit([], until);
  }
  async apply(run: Actuator, trace: RemotePolicyTrace, action: number[][]) {
    const block = trace.blocks.at(-1)!;
    const rows = (this.rows ??= this.follow(action));
    if (!block.step && !(await this.enter(run, trace))) return;
    this.rows = undefined;
    block.startTick = run.tick;
    block.submitted = await run.submit(rows, run.tick + publicationTicks * rows.length);
    return rows;
  }
  // Plans the entry from the measured state to the projected first target, moves, then renews the endpoint
  // every Action period until feedback settles. Resolves true once block 0 may start.
  private async enter(run: Actuator, trace: RemotePolicyTrace) {
    const entry = trace.entry;
    if (!entry) {
      const target = admit(this.spec, this.rows![0]),
        periods = entryPeriods(this.geometry, run.measured, target);
      this.plan = entryRows(run.measured, target, periods);
      trace.entry = {
        startTick: run.tick,
        measured: [...run.measured],
        durationTicks: periods * publicationTicks,
        submitted: [],
      };
      // Planning runs off the Action clock; the first entry target leaves at the next 30 Hz tick.
      await run.submit([], run.tick + publicationTicks);
      return false;
    }
    const plan = this.plan!;
    if (!this.settle) {
      this.settle = new EntrySettle(run.tick + (plan.length - 1) * publicationTicks);
      entry.submitted.push(...(await run.submit(plan, run.tick + plan.length * publicationTicks)));
      return false;
    }
    if (run.tick - entry.startTick >= entryTimeoutTicks)
      throw new Error(`${brandLabel()} entry exceeded its 5 s planning, motion and feedback stability limit`);
    if (this.settle.offer(run.tick, run.measured)) return true;
    entry.submitted.push(...(await run.submit([plan.at(-1)!], run.tick + publicationTicks)));
    return false;
  }
  replay(_block: RemotePolicyBlock, action: number[][], tick: number, horizon: number) {
    const first = !this.previous,
      rows = this.follow(action);
    return { start: first ? entered(this.entry!, rows[0], horizon, this.spec) : tick, rows, offset: 0 };
  }
}
export const pchip: ControllerProfile = {
  start: (spec, geometry) => new Pchip(spec, geometry),
  read(trace, spec, horizon) {
    const entry = trace.entry;
    if (trace.profile !== undefined || trace.heldCommand !== undefined)
      throw new InputError(tracePath('profile'), 'Invalid Controller installation or initial HOLD');
    if (horizon <= replyTicks && !trace.blocks.length && entry === undefined) return new Pchip(spec);
    // Profile @1 traces have no entry and run blocks back to back; they are refused here.
    if (
      horizon <= replyTicks ||
      !isObject(entry) ||
      entry.startTick !== replyTicks ||
      !Array.isArray(entry.measured) ||
      entry.measured.length !== 54 ||
      !entry.measured.every(Number.isFinite) ||
      !Number.isSafeInteger(entry.durationTicks) ||
      !Array.isArray(entry.submitted)
    )
      throw new InputError(tracePath('entry'), 'Missing or invalid policy entry');
    if (!trace.blocks.length) {
      // No reply took effect. Only the published prefix of the entry is available to check.
      const moving = replyTicks + publicationTicks;
      const periods = entry.durationTicks / publicationTicks;
      const rows = entry.submitted;
      if (
        horizon > replyTicks + entryTimeoutTicks ||
        !Number.isSafeInteger(periods) ||
        periods < entryPeriods(undefined, entry.measured, entry.measured) ||
        publicationTicks + entry.durationTicks + settleConfirmTicks >= entryTimeoutTicks ||
        rows.length !== Math.max(0, Math.ceil((horizon - moving) / publicationTicks)) ||
        !admitted(rows, rows, spec) ||
        (rows.length && !admitted([rows[0]], [entry.measured], spec))
      )
        throw new InputError(tracePath('entry'), 'Invalid partial policy entry');
      if (rows.length > periods) entered(entry, rows[periods], horizon, spec);
    }
    return new Pchip(spec, undefined, entry);
  },
};
