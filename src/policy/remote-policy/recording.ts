import { bytes64, InputError, isObject, type Workcell } from '../../sim/contract';
import type { EpisodeSpec } from '../../sim/spec';
import { isPolicyRendererName, type RemotePolicyTrace } from '../../sim/recording';
import { publicationCount, traceController } from './controller';
import { admit, admitted, jointRows, pchipBlock, publicationTicks } from './profile';
import { brandLabel, isJointPchip, tracePath } from './registry';
import { checkJpeg, floatRows, requirePrompt, sessionId } from './wire';

function checkHistoryRows(historyBase64: string, rows: number[][], strideOffset: number) {
  const sent = floatRows(bytes64(historyBase64), 8, 81);
  for (const [i, row] of sent.entries()) {
    const q = rows[3 * i + strideOffset];
    const channels = [
      ...q.slice(0, 7),
      ...q.slice(27, 34),
      ...q.slice(7, 27),
      ...q.slice(34),
      0,
      0,
      0,
      1,
      0,
      0,
      0,
      1,
      0,
    ];
    if (channels.some((value, j) => row[18 + j] !== Math.fround(value)))
      throw new InputError(tracePath('historyAction'), 'History differs from the dispatched Joint targets');
  }
}

function readAsyncTrace(trace: RemotePolicyTrace, spec: Workcell, horizon: number): RemotePolicyTrace {
  const held = trace.heldCommand;
  if (
    !isJointPchip(spec.station.controller) ||
    trace.profile !== undefined ||
    trace.sensor !== 'tcanvas_rgb' ||
    trace.blockState !== true ||
    trace.entry !== undefined ||
    !Array.isArray(held) ||
    held.length !== 54 ||
    !held.every(Number.isFinite)
  )
    throw new InputError(tracePath('profile'), 'Invalid Dual-Phase Async T-Canvas trace');
  floatRows(bytes64(trace.initialState), 1, 81);
  const executed: number[][] = [];
  let pchipAt: number[] | undefined;
  let pchipPrev: number[] | undefined;
  let tick = 0;
  for (const [step, block] of trace.blocks.entries()) {
    if (!block || tick >= horizon)
      throw new InputError(tracePath('blocks'), 'Invalid action or exposure schedule');
    const action = floatRows(bytes64(block.action), 8, 81);
    const knots = jointRows(action).map((row) => admit(spec, row));
    const start = step === 0 ? 0 : 120 + 240 * step;
    const dense =
      step === 0
        ? pchipBlock(knots.slice(0, 7), held, undefined)
            .slice(0, 18)
            .map((row) => admit(spec, row))
        : pchipBlock(knots.slice(2, 7), pchipAt!, pchipPrev)
            .slice(0, 12)
            .map((row) => admit(spec, row));
    pchipPrev = knots[4];
    pchipAt = knots[5];
    const end = Math.min(start + publicationTicks * dense.length, horizon);
    const triggerTick = 240 * step;
    const expectedFrames =
      step === 0
        ? [0]
        : step === 1
          ? [240]
          : [triggerTick - 360, triggerTick - 240, triggerTick - 120, triggerTick];
    if (
      block.step !== step ||
      block.startTick !== start ||
      block.endTick !== end ||
      (block.requestMs !== undefined && (!Number.isFinite(block.requestMs) || block.requestMs < 0)) ||
      !Array.isArray(block.frames) ||
      block.frames.length !== expectedFrames.length
    )
      throw new InputError(tracePath('blocks'), 'Invalid action or exposure schedule');
    block.frames.forEach((frame, i) => {
      if (frame?.tick !== expectedFrames[i]) throw new InputError(tracePath('frames'), 'Mismatched exposure tick');
      checkJpeg(bytes64(frame.jpeg), 384);
    });
    const count = publicationCount(start, end);
    if (!admitted(block.submitted, dense.slice(0, count), spec))
      throw new InputError(tracePath('submitted'), 'Submitted target differs from the recorded action and profile');
    if (step === 0) {
      if (block.historyAction !== undefined || block.prefixAction !== undefined)
        throw new InputError(tracePath(), 'Unexpected bootstrap history');
    } else if (step === 1) {
      if (block.historyAction !== undefined)
        throw new InputError(tracePath(), 'Unexpected Phase B bootstrap history');
      if (typeof block.prefixAction !== 'string')
        throw new InputError(tracePath('prefixAction'), 'Missing async prefixAction');
      floatRows(bytes64(block.prefixAction), 2, 81);
    } else {
      const baseRow = (triggerTick - 480) / publicationTicks;
      const window24 = executed.slice(baseRow, baseRow + 24);
      if (window24.length !== 24 || typeof block.historyAction !== 'string')
        throw new InputError(tracePath('historyAction'), 'Missing or incomplete async history window');
      checkHistoryRows(block.historyAction, window24, 2);
      if (typeof block.prefixAction !== 'string')
        throw new InputError(tracePath('prefixAction'), 'Missing async prefixAction');
      floatRows(bytes64(block.prefixAction), 3, 81);
    }
    executed.push(...block.submitted);
    tick = end;
  }
  if (!trace.blocks.length || tick < horizon)
    throw new InputError(tracePath(), 'Incomplete recorded session');
  return trace;
}

export function readTrace(
  input: unknown,
  task: Pick<EpisodeSpec, 'prompt' | 'horizonTicks'>,
  spec: Workcell
): RemotePolicyTrace {
  if (
    !isObject(input) ||
    input.protocol !== 10 ||
    (input.sensor !== 'head_rgb' && input.sensor !== 'tcanvas_rgb') ||
    (input.blockState !== undefined && typeof input.blockState !== 'boolean') ||
    (input.sensor === 'head_rgb' && input.blockState === true) ||
    (input.mode !== undefined && input.mode !== 'sync' && input.mode !== 'async') ||
    (input.mode === 'async' && (input.sensor !== 'tcanvas_rgb' || input.blockState !== true)) ||
    !isPolicyRendererName(input.renderer) ||
    input.publicationTicks !== publicationTicks ||
    typeof input.geometrySha256 !== 'string' ||
    !/^[a-f0-9]{64}$/.test(input.geometrySha256) ||
    input.prompt !== requirePrompt(task.prompt) ||
    (input.anchor !== 'initial_state' && input.anchor !== 'initial_command') ||
    typeof input.model !== 'string' ||
    !/^[\w.-]+$/.test(input.model) ||
    typeof input.sessionId !== 'string' ||
    !/^(0|[1-9][0-9]{0,19})$/.test(input.sessionId) ||
    input.sessionEnded !== true ||
    !Array.isArray(input.blocks)
  )
    throw new InputError(tracePath(), `Invalid ${brandLabel()} session provenance`);
  sessionId(BigInt(input.sessionId));
  const trace = input as unknown as RemotePolicyTrace,
    horizon = task.horizonTicks;
  if (trace.mode === 'async') return readAsyncTrace(trace, spec, horizon);
  // The profile that recorded the trace checks its own fields and rebuilds each block's schedule and targets.
  const controller = traceController(trace, spec, horizon);
  floatRows(bytes64(trace.initialState), 1, 81);
  let tick = 0,
    exposures = [0],
    previous: number[][] | undefined;
  for (const [step, block] of trace.blocks.entries()) {
    if (!block || (step && tick + controller.wait(step) >= horizon))
      throw new InputError(tracePath('blocks'), 'Invalid action or exposure schedule');
    const action = floatRows(bytes64(block.action), 8, 81);
    const {
      start,
      rows: dense,
      offset,
    } = controller.replay(block, action, tick + controller.wait(step), horizon);
    const end = Math.min(start + publicationTicks * dense.length, horizon);
    if (
      block.step !== step ||
      block.startTick !== start ||
      block.endTick !== end ||
      (block.requestMs !== undefined && (!Number.isFinite(block.requestMs) || block.requestMs < 0)) ||
      !Array.isArray(block.frames) ||
      block.frames.length !== exposures.length
    )
      throw new InputError(tracePath('blocks'), 'Invalid action or exposure schedule');
    const expectedHeight = trace.sensor === 'tcanvas_rgb' ? 384 : 256;
    block.frames.forEach((frame, i) => {
      if (frame?.tick !== exposures[i]) throw new InputError(tracePath('frames'), 'Mismatched exposure tick');
      checkJpeg(bytes64(frame.jpeg), expectedHeight);
    });
    const count = publicationCount(start, end, offset);
    if (!admitted(block.submitted, dense.slice(0, count), spec))
      throw new InputError(
        tracePath('submitted'),
        'Submitted target differs from the recorded action and profile'
      );
    if (previous) {
      // History is the dispatched intent (or admitted knots for T-Canvas) of the previous block.
      const rows = previous.slice(-24);
      const strideOffset = controller.historyStrideOffset ?? 0;
      checkHistoryRows(block.historyAction!, rows, strideOffset);
      if (trace.blockState) {
        if (typeof block.prefixAction !== 'string')
          throw new InputError(tracePath('prefixAction'), 'Missing block_state prefixAction');
        floatRows(bytes64(block.prefixAction), 1, 81);
      } else if (block.prefixAction !== undefined)
        throw new InputError(tracePath('prefixAction'), 'Unexpected prefixAction');
    } else if (block.historyAction !== undefined || block.prefixAction !== undefined)
      throw new InputError(tracePath(), 'Unexpected bootstrap history');
    previous = dense;
    exposures = controller.exposures(step, start);
    tick = end;
  }
  // The run asks again whenever a reply could still take effect before the horizon.
  // Joint PCHIP also admits a run that ended within its validated bootstrap wait or entry.
  if (!trace.blocks.length && trace.sensor === 'head_rgb') return trace;
  if (!trace.blocks.length || (tick < horizon && tick + controller.wait(trace.blocks.length) < horizon))
    throw new InputError(tracePath(), 'Incomplete recorded session');
  return trace;
}
