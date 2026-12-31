import { sha256, type Workcell } from '../../sim/contract';
import type { RemotePolicyTrace } from '../../sim/recording';
import { brandLabel } from '../../sim/brand';

// The digest of the training geometry the joint PCHIP profiles were trained with, which a workcell profile that
// states none of its own uses.
export const geometryHash = 'b79a578beccccae0a23616c5a479b236d5856d700e904efc08f73900d4244d7e';
export const publicationTicks = 20;
// The synchronous 448 × 256 client holds its last target from a block's end until the next reply is
// admitted (129 ticks = 215 ms at 600 Hz). The bootstrap reply uses the same wait.
export const replyTicks = 129;
// Policy entry: one Action period of planning HOLD, then the move, then feedback stability, all within 5 s
// of admission. Confirmation requires a 200 ms window and three consecutive stable 30 Hz samples.
export const entryTimeoutTicks = 3000;
const settleWindowTicks = 120;
export const settleConfirmTicks = settleWindowTicks + 3 * publicationTicks;
const identityHead = [0, 0, 0, 1, 0, 0, 0, 1, 0];
type Side = 'left' | 'right';
type Matrix = number[][];
interface Geometry {
  world_from_base: Record<Side, Matrix>;
  chains: Record<Side, { origin: Matrix; axis: number[] | null }[]>;
  flange_from_wrist: Matrix;
  rgb_from_world: Matrix;
  orientation_correction: Record<Side, Matrix>;
  head_pose9: number[];
}
const digests = new WeakMap<object, string>();
// The training geometry of the prepared workcell, whose digest is the one its installation states.
export async function trainingGeometry(bytes: Uint8Array<ArrayBuffer>, expected = geometryHash): Promise<Geometry> {
  const digest = await sha256(bytes);
  if (digest !== expected) throw new Error(`Incorrect ${brandLabel()} FK geometry. Run bun run prepare:workcell`);
  const geometry: Geometry = JSON.parse(new TextDecoder().decode(bytes));
  digests.set(geometry, digest);
  return geometry;
}
// The digest of a training geometry, which a session trace records.
export function geometryDigest(geometry: object): string {
  return digests.get(geometry) ?? geometryHash;
}
function multiply(a: Matrix, b: Matrix): Matrix {
  return a.map((row) => b[0].map((_, j) => row.reduce((sum, v, i) => sum + v * b[i][j], 0)));
}
function rotation(axis: number[], angle: number) {
  const n = Math.hypot(...axis),
    [x, y, z] = axis.map((v) => v / n);
  const c = Math.cos(angle),
    s = Math.sin(angle),
    k = 1 - c;
  return [
    [c + x * x * k, x * y * k - z * s, x * z * k + y * s, 0],
    [y * x * k + z * s, c + y * y * k, y * z * k - x * s, 0],
    [z * x * k - y * s, z * y * k + x * s, c + z * z * k, 0],
    [0, 0, 0, 1],
  ];
}
function flange(g: Geometry, side: Side, angles: number[]) {
  let transform = g.world_from_base[side],
    i = 0;
  for (const joint of g.chains[side]) {
    transform = multiply(transform, joint.origin);
    if (joint.axis) transform = multiply(transform, rotation(joint.axis, angles[i++]));
  }
  return transform;
}
function wrist(g: Geometry, side: Side, angles: number[]) {
  const pose = multiply(g.rgb_from_world, multiply(flange(g, side, angles), g.flange_from_wrist));
  const basis = multiply(
    pose.slice(0, 3).map((row) => row.slice(0, 3)),
    g.orientation_correction[side]
  );
  return [
    ...pose.slice(0, 3).map((row) => row[3]),
    ...basis.map((row) => row[0]),
    ...basis.map((row) => row[1]),
  ];
}
function layout(g: Geometry, q: number[], head: number[]) {
  const left = q.slice(0, 7),
    right = q.slice(27, 34);
  return [
    ...wrist(g, 'left', left),
    ...wrist(g, 'right', right),
    ...left,
    ...right,
    ...q.slice(7, 27),
    ...q.slice(34),
    ...head,
  ].map(Math.fround);
}
export type Anchor = RemotePolicyTrace['anchor'];
export function bootstrap(g: Geometry, anchor: Anchor, measured: number[], held: number[], camera: number[]) {
  if (anchor === 'initial_command') return layout(g, held, g.head_pose9);
  // Three.js world-from-camera -> optical axes, with the fixed rig translation removed.
  return layout(g, measured, [0, 0, 0, camera[0], camera[1], camera[2], -camera[4], -camera[5], -camera[6]]);
}
// Live per-block measured Joint81 state for `block_state` checkpoints (training FK + fixed nominal head_pose9).
export function blockState(g: Geometry, measured: number[]) {
  return layout(g, measured, g.head_pose9);
}
// Encode one admitted 54-DoF joint knot into the 81-channel action layout (identity head SE(3))
// for async `prefix_action` conditioning.
export function actionRow(g: Geometry, row: number[]) {
  return layout(g, row.map(Math.fround), identityHead);
}
// The model sees the eight dispatched 30 Hz targets as command intent, before driver admission.
export function history(g: Geometry, dispatched: number[][]) {
  const window = dispatched.slice(-24);
  if (window.length !== 24) throw new Error('Incomplete executed Joint window');
  return window.filter((_, i) => i % 3 === 0).map((row) => layout(g, row.map(Math.fround), identityHead));
}
// Re-encode the 8 executed 10 Hz knots (`rows[2::3]` of a 24-row 30 Hz block) into nominal
// training-geometry coordinates + identity head SE(3) for zero-wait T-Canvas `block_state` rollouts.
export function historyAtStride(g: Geometry, rows: number[][], strideOffset = 2) {
  const window = rows.slice(-24);
  if (window.length !== 24) throw new Error('Incomplete executed Joint window');
  return Array.from({ length: 8 }, (_, i) =>
    layout(g, window[3 * i + strideOffset].map(Math.fround), identityHead)
  );
}
// Exact 8-knot C¹ monotone Hermite (PCHIP) 10 Hz -> 30 Hz upsampler: interpolates all 8 future knots
// (t = 0.1..0.8 s) from `anchor` with C¹ continuity via `prev`, preserving exact knot targets at rows[2::3].
export function pchipBlock(knots: number[][], anchor: number[], prev?: number[]): number[][] {
  let at = anchor.slice();
  let before = prev ? prev.slice() : at.slice();
  const out: number[][] = [];
  const slope = (a: number, b: number) => (a * b > 0 ? (2 * a * b) / (a + b) : 0);
  for (let k = 0; k < knots.length; k++) {
    const b = knots[k];
    const n = k + 1 < knots.length ? knots[k + 1] : b.map((v, j) => 2 * v - at[j]);
    const l = at.map((v, j) => slope(v - before[j], b[j] - v));
    const r = b.map((v, j) => slope(v - at[j], n[j] - v));
    for (const t of [1 / 3, 2 / 3]) {
      const u = 1 - t;
      const t2 = t * t;
      out.push(
        at.map((v, j) => v + (b[j] - v) * t2 * (3 - 2 * t) + l[j] * t * u * u - r[j] * t2 * u)
      );
    }
    out.push(b.slice());
    before = at;
    at = b;
  }
  return out;
}
const fingers = [
  'thumb_cmc_flex',
  'thumb_cmc_abd',
  'thumb_mcp',
  'thumb_ip',
  ...['index_finger', 'middle_finger', 'ring_finger', 'pinky'].flatMap((f) =>
    ['mcp_flex', 'mcp_abd', 'pip', 'dip'].map((j) => f + '_' + j)
  ),
];
const jointNames = ['left', 'right'].flatMap((side) => [
  ...Array.from({ length: 7 }, (_, i) => side + '_joint' + (i + 1)),
  ...fingers.map((name) => side[0] + '_' + name),
]);
export function checkProfile(spec: Workcell) {
  if (spec.physicsHz !== 600 || spec.joints.some((joint, i) => joint.name !== jointNames[i]))
    throw new Error(`${brandLabel()} requires the rokae-wuji canonical Joint order at 600 Hz`);
}
function endpoint(first: number, second: number) {
  const slope = (3 * first - second) / 2;
  if (Math.sign(slope) !== Math.sign(first)) return 0;
  if (Math.sign(first) !== Math.sign(second) && Math.abs(slope) > 3 * Math.abs(first)) return 3 * first;
  return slope;
}
function slopes(values: number[]) {
  const delta = values.slice(1).map((v, i) => v - values[i]);
  const last = delta.length - 1;
  return [
    endpoint(delta[0], delta[1]),
    ...delta.slice(1).map((b, i) => {
      const a = delta[i];
      return a * b > 0 ? (2 * a * b) / (a + b) : 0;
    }),
    endpoint(delta[last], delta[last - 1]),
  ];
}
// The 81-channel wire layout groups arms and hands; the actuator layout groups by side.
export function jointRows(action: number[][]) {
  return action.map((row) => [
    ...row.slice(18, 25),
    ...row.slice(32, 52),
    ...row.slice(25, 32),
    ...row.slice(52, 72),
  ]);
}
// Equally spaced 100 ms anchors. Preserve the exact model rows and hold the tail. The result is the
// dispatched command intent; `previous` is the last dispatched row of the preceding block.
export function reconstruct(action: number[][], previous: number[] | undefined) {
  const canonical = jointRows(action);
  const knots = previous ? [previous, ...canonical] : canonical;
  const derivatives = jointNames.map((_, j) => slopes(knots.map((row) => row[j])));
  return Array.from({ length: previous ? 26 : 24 }, (_, k) => {
    const index = k + (previous ? 1 : 0),
      i = Math.min(Math.floor(index / 3), knots.length - 1);
    const t = (index % 3) / 3;
    return jointNames.map((_, j) => {
      const a = knots[i][j];
      if (!t || i + 1 >= knots.length) return a;
      const b = knots[i + 1][j],
        m = derivatives[j],
        u = 1 - t;
      return (1 + 2 * t) * u * u * a + t * u * u * m[i] + t * t * (3 - 2 * t) * b - t * t * u * m[i + 1];
    });
  });
}
// Driver admission projects each finite target into the joint travel (default margin 0 rad).
export function admit(spec: Workcell, row: number[]) {
  return row.map((value, j) => Math.min(spec.joints[j].upper, Math.max(spec.joints[j].lower, value)));
}
// Each row is a finite admitted target equal to the profile's admission of `expected`.
export function admitted(rows: unknown, expected: number[][], spec: Workcell) {
  return (
    Array.isArray(rows) &&
    rows.length === expected.length &&
    rows.every(
      (row, i) =>
        Array.isArray(row) &&
        row.length === 54 &&
        admit(spec, expected[i]).every(
          (value, j) =>
            Number.isFinite(row[j]) &&
            row[j] >= spec.joints[j].lower &&
            row[j] <= spec.joints[j].upper &&
            Math.abs(row[j] - value) <= 1e-12
        )
    )
  );
}

// Policy entry reuses Home timing (capped at 5 s): one rest-to-rest quintic clock for both Arms and Hands.
const peakSlope = 1.875;
// Commanded values use only correctly rounded operations, so Bun and Chromium issue identical targets.
const progress = (p: number) => p * p * p * (10 + p * (-15 + 6 * p));
const sides = [
  ['left', 0, 7, 27],
  ['right', 27, 34, 54],
] as const;
function displacement(g: Geometry, side: Side, a: number[], b: number[]) {
  const p = flange(g, side, a),
    q = flange(g, side, b);
  let trace = 0,
    squared = 0;
  for (let i = 0; i < 3; i++) {
    const d = p[i][3] - q[i][3];
    squared += d * d;
    for (let j = 0; j < 3; j++) trace += p[j][i] * q[j][i];
  }
  return [Math.sqrt(squared), Math.acos(Math.min(1, Math.max(-1, (trace - 1) / 2)))];
}
// Action periods of the move from measured `start` to the projected first target. Without training
// geometry only the Hand terms apply, which bounds the duration from below.
export function entryPeriods(g: Geometry | undefined, start: number[], target: number[]) {
  let required = 0.5;
  for (const [side, arm, hand, end] of sides) {
    if (g) {
      const [translation, rotation] = displacement(g, side, start.slice(arm, hand), target.slice(arm, hand));
      required = Math.max(required, (peakSlope * translation) / 0.3, (peakSlope * rotation) / 2);
    }
    const travel = Math.max(...target.slice(hand, end).map((v, i) => Math.abs(v - start[hand + i])));
    required = Math.max(required, (peakSlope * travel) / 4);
  }
  const periods = Math.ceil(required * 30);
  if (publicationTicks * (1 + periods) + settleConfirmTicks >= entryTimeoutTicks)
    throw new Error(`${brandLabel()} entry cannot finish motion and feedback stability confirmation within 5 s`);
  return periods;
}
// The real planner moves the flanges along a Cartesian line through IK. This joint-space blend is that
// planner's IK seed path on the same clock, so Hands match exactly and Arms share the endpoints.
export function entryRows(start: number[], target: number[], periods: number) {
  return Array.from({ length: periods + 1 }, (_, i) => {
    const s = progress(i / periods);
    return i === periods ? target : start.map((a, j) => a + (target[j] - a) * s);
  });
}
const armRange = (2 * Math.PI) / 180;
const components = [
  [0, 7, armRange],
  [7, 27, 0.08],
  [27, 34, armRange],
  [34, 54, 0.08],
];
// Each Arm and Hand needs three consecutive fresh samples whose trailing 200 ms window moved at most
// 2 degrees (Arm) or 0.08 rad (Hand) per joint, counted from one Action period after the endpoint.
export class EntrySettle {
  private windows: [number, number[]][][] = components.map(() => []);
  private stable = components.map(() => 0);
  constructor(private endpoint: number) {}
  offer(tick: number, measured: number[]) {
    if (tick < this.endpoint + publicationTicks) return false;
    components.forEach(([from, to, range], c) => {
      const window = this.windows[c];
      window.push([tick, measured.slice(from, to)]);
      while (window.length > 2 && tick - window[1][0] >= settleWindowTicks) window.shift();
      const steady =
        window.length >= 3 &&
        tick - window[0][0] >= settleWindowTicks &&
        window[0][1].every((_, j) => {
          const values = window.map(([, q]) => q[j]);
          return Math.max(...values) - Math.min(...values) <= range;
        });
      this.stable[c] = steady ? this.stable[c] + 1 : 0;
    });
    return this.stable.every((count) => count >= 3);
  }
}
