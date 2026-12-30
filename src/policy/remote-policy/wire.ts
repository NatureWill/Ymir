import { decode, encode } from '@msgpack/msgpack';
import { InputError, isObject, readTaskPrompt } from '../../sim/contract';
import type { Anchor } from './profile';
import { brandLabel } from './registry';

export const maxWireBytes = 16 * 1024 * 1024;
export const pack = (value: unknown) => encode(value, { useBigInt64: true });
export function unpack(bytes: Uint8Array) {
  const value = decode(bytes, {
    useBigInt64: true,
    maxArrayLength: 2048,
    maxMapLength: 128,
    maxStrLength: 65536,
    maxBinLength: maxWireBytes,
  });
  if (!isObject(value)) throw new Error(`Expected a ${brandLabel()} MessagePack map`);
  return value;
}
export function floats(values: number[], shape: number[]) {
  const data = new Uint8Array(values.length * 4),
    view = new DataView(data.buffer);
  values.forEach((v, i) => view.setFloat32(i * 4, v, true));
  return { __ndarray__: true, dtype: '<f4', shape, data };
}
export function floatRows(data: Uint8Array, rows: number, cols: number) {
  if (data.length !== rows * cols * 4) throw new Error(`Incorrect ${brandLabel()} float32 byte count`);
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  return Array.from({ length: rows }, (_, r) =>
    Array.from({ length: cols }, (_, c) => {
      const value = view.getFloat32((r * cols + c) * 4, true);
      if (!Number.isFinite(value)) throw new Error(`Non-finite ${brandLabel()} float32`);
      return value;
    })
  );
}
export function actionBytes(action: unknown) {
  if (
    !isObject(action) ||
    action.__ndarray__ !== true ||
    action.dtype !== '<f4' ||
    JSON.stringify(action.shape) !== '[8,81]' ||
    !(action.data instanceof Uint8Array)
  )
    throw new Error(`Expected a ${brandLabel()} float32[8,81] action`);
  return action.data;
}
export function sessionId(id: unknown) {
  if (typeof id === 'number' && Number.isSafeInteger(id)) id = BigInt(id);
  if (typeof id !== 'bigint' || id < 0n || id > 0xffffffffffffffffn)
    throw new Error(`Invalid ${brandLabel()} uint64 session_id`);
  return id;
}
export interface ServiceMeta {
  anchor: Anchor;
  views: number;
  frameWidth: number;
  frameHeight: number;
  blockState: boolean;
}
export function serviceMetadata(meta: Record<string, unknown>): ServiceMeta {
  const capabilities = meta.capabilities === undefined ? [] : meta.capabilities;
  if (
    !Array.isArray(capabilities) ||
    capabilities.some((v) => typeof v !== 'string') ||
    capabilities.includes('open_loop_self_history_v1')
  )
    throw new Error(`Expected a closed-loop ${brandLabel()} service`);
  const stillViews = meta.still_views === undefined ? 0 : meta.still_views;
  const singleView256 =
    meta.views === 1 && stillViews === 0 && meta.frame_width === 448 && meta.frame_height === 256;
  const tcanvasSingleView384 =
    meta.views === 1 && stillViews === 0 && meta.frame_width === 448 && meta.frame_height === 384;
  const stateMode = meta.action_state_mode;
  const validStateMode =
    stateMode === undefined ||
    stateMode === 'no_state' ||
    stateMode === 'global_state' ||
    stateMode === 'block_state';
  const rawBlockState = meta.block_state;
  const validBlockState = rawBlockState === undefined || typeof rawBlockState === 'boolean';
  if (
    meta.type !== 'metadata' ||
    meta.protocol !== 10 ||
    (!singleView256 && !tcanvasSingleView384) ||
    !validStateMode ||
    !validBlockState ||
    meta.frame_encoding !== 'jpeg' ||
    meta.frames_per_chunk !== 4 ||
    JSON.stringify(meta.action_shape) !== '[8,81]' ||
    (meta.required_capabilities !== undefined && JSON.stringify(meta.required_capabilities) !== '[]') ||
    (meta.first_block_anchor !== 'initial_state' && meta.first_block_anchor !== 'initial_command')
  )
    throw new Error(
      `Incompatible ${brandLabel()} metadata for protocol 10 (expected 1-view 448×256 or T-Canvas 448×384)`
    );
  const modeBlockState =
    stateMode === undefined ? undefined : stateMode === 'block_state';
  if (
    typeof rawBlockState === 'boolean' &&
    modeBlockState !== undefined &&
    rawBlockState !== modeBlockState
  )
    throw new Error(`Conflicting block_state and action_state_mode in ${brandLabel()} metadata`);
  const blockState =
    typeof rawBlockState === 'boolean'
      ? rawBlockState
      : modeBlockState ?? tcanvasSingleView384;
  if (singleView256 && blockState)
    throw new Error(`Incompatible ${brandLabel()} metadata: block_state is only supported on T-Canvas 448×384`);
  return {
    anchor: meta.first_block_anchor,
    views: meta.views as number,
    frameWidth: meta.frame_width as number,
    frameHeight: meta.frame_height as number,
    blockState,
  };
}
export function metadata(meta: Record<string, unknown>): Anchor {
  const info = serviceMetadata(meta);
  if (info.frameHeight !== 256 || info.blockState)
    throw new Error(`Incompatible ${brandLabel()} metadata for single-view protocol 10`);
  return info.anchor;
}
export const mask = () => ({
  __ndarray__: true,
  dtype: '|b1',
  shape: [81],
  data: new Uint8Array(81).fill(1),
});
export function checkJpeg(bytes: Uint8Array, expectedHeight = 256, expectedWidth = 448) {
  if (
    bytes.length > maxWireBytes / 4 ||
    bytes[0] !== 255 ||
    bytes[1] !== 216 ||
    bytes.at(-2) !== 255 ||
    bytes.at(-1) !== 217
  )
    throw new Error('Invalid head_rgb JPEG');
  const data = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 2; i + 8 < bytes.length && bytes[i] === 255; ) {
    const marker = bytes[i + 1],
      size = data.getUint16(i + 2);
    if (size < 2 || i + 2 + size > bytes.length) break;
    if ([192, 193, 194].includes(marker)) {
      if (size >= 8 && data.getUint16(i + 5) === expectedHeight && data.getUint16(i + 7) === expectedWidth)
        return;
      break;
    }
    if (marker === 218) break;
    i += 2 + size;
  }
  throw new Error(`Expected a ${expectedWidth} × ${expectedHeight} head_rgb JPEG`);
}
export function modelRoute(raw: string) {
  const url = URL.canParse(raw) ? new URL(raw) : undefined;
  if (
    !url ||
    url.protocol !== 'wss:' ||
    url.username ||
    url.password ||
    url.search ||
    url.hash ||
    !/^\/models\/[\w.-]+\/policy$/.test(url.pathname) ||
    raw !== url.origin + url.pathname
  )
    throw new InputError('/model-url', 'Expected a complete wss://gateway/models/MODEL/policy URL');
  return { origin: url.origin, path: url.pathname, model: url.pathname.split('/')[2] };
}
export function requirePrompt(prompt: string | undefined): string {
  const text = readTaskPrompt(prompt);
  if (text === undefined) throw new InputError('/prompt', `${brandLabel()} requires a nonblank task prompt`);
  return text;
}
