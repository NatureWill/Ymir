import { InputError, policies, stationPolicy, type Workcell } from '../../sim/contract';
import type { Natura1Block, Natura1Trace } from '../../sim/recording';
import type { Actuator, Geometry, Natura1Controller, Natura1Profile } from './controller';
import { admit, blockState, historyAtStride, jointRows, pchipBlock, publicationTicks } from './profile';

// Zero-wait 24-row (0.8 s) C¹ PCHIP controller for T-Canvas 448×384 checkpoints on nominal-compatible
// stations: hits all 8 admitted knots action[0..7] at rows[2::3] with no entry move or inter-block wait.
class TCanvasPchip implements Natura1Controller {
  readonly header: Partial<Natura1Trace>;
  readonly historyStrideOffset = 2;
  private at: number[];
  private prev?: number[];
  constructor(
    private spec: Workcell,
    private geometry: Geometry | undefined,
    initialJoints: number[]
  ) {
    this.at = [...initialJoints];
    this.header = { heldCommand: [...initialJoints] };
  }
  wait() {
    return 0;
  }
  exposures(_step: number, start: number) {
    return [120, 240, 360, 480].map((offset) => start + offset);
  }
  bootstrap(_anchor: Natura1Trace['anchor'], measured: number[]) {
    if (!this.geometry) throw new Error('Missing Natura-1 training geometry');
    return blockState(this.geometry, measured);
  }
  history(submitted: number[][], dense: number[][]) {
    if (!this.geometry) throw new Error('Missing Natura-1 training geometry');
    return historyAtStride(this.geometry, submitted.length === 24 ? submitted : dense, this.historyStrideOffset);
  }
  async coast(run: Actuator, until: number) {
    await run.submit([], until);
  }
  private follow(action: number[][]) {
    const knots = jointRows(action).map((row) => admit(this.spec, row));
    const rows = pchipBlock(knots, this.at, this.prev).map((row) => admit(this.spec, row));
    this.prev = knots[knots.length - 2];
    this.at = knots[knots.length - 1];
    return rows;
  }
  async apply(run: Actuator, trace: Natura1Trace, action: number[][]) {
    const block = trace.blocks.at(-1)!;
    block.startTick = run.tick;
    const rows = this.follow(action);
    block.submitted = await run.submit(rows, run.tick + publicationTicks * rows.length, 0);
    return rows;
  }
  replay(_block: Natura1Block, action: number[][], tick: number) {
    return { start: tick, rows: this.follow(action), offset: 0 };
  }
}

export const tcanvasPchip: Natura1Profile = {
  start: (spec, geometry, initialJoints) => new TCanvasPchip(spec, geometry, initialJoints),
  read(trace, spec) {
    const held = trace.heldCommand;
    if (
      stationPolicy(spec) !== policies.natura1 ||
      trace.profile !== undefined ||
      trace.sensor !== 'tcanvas_rgb' ||
      trace.entry !== undefined ||
      !Array.isArray(held) ||
      held.length !== 54 ||
      !held.every(Number.isFinite)
    )
      throw new InputError('/natura-1/profile', 'Invalid T-Canvas controller installation or initial state');
    return new TCanvasPchip(spec, undefined, held);
  },
};
