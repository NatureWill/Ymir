import type { Vec3, Workcell } from '../sim/contract';

export function projectWorldFromMat4(
  worldPos: Vec3,
  mat4: number[],
  spec: Workcell,
  outW: number,
  outH: number,
): [number, number] | undefined {
  const px = mat4[12],
    py = mat4[13],
    pz = mat4[14];
  const dx = worldPos[0] - px,
    dy = worldPos[1] - py,
    dz = worldPos[2] - pz;
  const cx = mat4[0] * dx + mat4[1] * dy + mat4[2] * dz;
  const cy = mat4[4] * dx + mat4[5] * dy + mat4[6] * dz;
  const cz = mat4[8] * dx + mat4[9] * dy + mat4[10] * dz;
  const depth = -cz;
  if (depth <= 0.05) return undefined;
  const { width, height, verticalFovDeg } = spec.camera;
  const fy = (0.5 * height) / Math.tan((verticalFovDeg * Math.PI) / 360);
  const u = (fy * (cx / depth) + width * 0.5) * (outW / width);
  const v = (-fy * (cy / depth) + height * 0.5) * (outH / height);
  if (!Number.isFinite(u) || !Number.isFinite(v)) return undefined;
  return [u, v];
}

export function raycastHeadFromMat4(
  u1000: number,
  v1000: number,
  zPlaneM: number,
  mat4: number[],
  spec: Workcell,
): Vec3 | undefined {
  const { width, height, verticalFovDeg } = spec.camera;
  const fy = (0.5 * height) / Math.tan((verticalFovDeg * Math.PI) / 360);
  const u = (u1000 / 1000) * width;
  const v = (v1000 / 1000) * height;
  const dcx = (u - width * 0.5) / fy;
  const dcy = -(v - height * 0.5) / fy;
  const dcz = -1;
  const wx = mat4[0] * dcx + mat4[4] * dcy + mat4[8] * dcz;
  const wy = mat4[1] * dcx + mat4[5] * dcy + mat4[9] * dcz;
  const wz = mat4[2] * dcx + mat4[6] * dcy + mat4[10] * dcz;
  if (Math.abs(wz) < 1e-5) return undefined;
  const px = mat4[12],
    py = mat4[13],
    pz = mat4[14];
  const t = (zPlaneM - pz) / wz;
  if (t <= 0.05 || t > 5.0) return undefined;
  return [px + wx * t, py + wy * t, zPlaneM];
}
