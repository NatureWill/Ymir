import { deflateSync, inflateSync } from 'node:zlib';
import type { Vec3 } from '../sim/contract';

export interface CameraIntrinsics {
  width: number;
  height: number;
  fx: number;
  fy: number;
  cx: number;
  cy: number;
}

export interface HeadCameraPose {
  // World position of the camera optical center in meters.
  position: Vec3;
  // Row-major 3x3 world rotation matrix of the camera (+X right, +Y up, -Z forward look ray).
  rotation: [number, number, number, number, number, number, number, number, number];
  intrinsics: CameraIntrinsics;
}

export interface HudMarker {
  label: string;
  worldPos: Vec3;
  color: [number, number, number];
}

export interface AnnotateOptions {
  grid?: boolean;
  markers?: HudMarker[];
  camera?: HeadCameraPose;
  caption?: string;
  // Normalized [x1, y1, x2, y2] in 0..1000 image space.
  crop?: [number, number, number, number];
}

interface RgbaImage {
  width: number;
  height: number;
  data: Uint8Array;
}

// Extract camera pose (position + row-major 3x3 rotation) from a 12-float RenderLayout camera slice.
export function headPoseFromLayout(layoutPose: Float64Array, offset: number, intrinsics: CameraIntrinsics): HeadCameraPose {
  return {
    position: [layoutPose[offset], layoutPose[offset + 1], layoutPose[offset + 2]],
    rotation: [
      layoutPose[offset + 3],
      layoutPose[offset + 4],
      layoutPose[offset + 5],
      layoutPose[offset + 6],
      layoutPose[offset + 7],
      layoutPose[offset + 8],
      layoutPose[offset + 9],
      layoutPose[offset + 10],
      layoutPose[offset + 11],
    ],
    intrinsics,
  };
}

// Project a 3D world point onto pixel coordinates [px, py] in an output image of (outW, outH).
export function projectWorldToPixel(
  worldPos: Vec3,
  cam: HeadCameraPose,
  outW: number,
  outH: number,
): [number, number] | undefined {
  const dx = worldPos[0] - cam.position[0];
  const dy = worldPos[1] - cam.position[1];
  const dz = worldPos[2] - cam.position[2];
  const r = cam.rotation;
  // R^T * (p - pos): camera axes are columns of R (+X right, +Y up, -Z forward).
  const cx = r[0] * dx + r[3] * dy + r[6] * dz;
  const cy = r[1] * dx + r[4] * dy + r[7] * dz;
  const cz = r[2] * dx + r[5] * dy + r[8] * dz;
  const depth = -cz;
  if (depth <= 0.05) return undefined;
  const { width, height, fx, fy, cx: ox, cy: oy } = cam.intrinsics;
  const u = (fx * (cx / depth) + ox) * (outW / width);
  const v = (-fy * (cy / depth) + oy) * (outH / height);
  if (!Number.isFinite(u) || !Number.isFinite(v)) return undefined;
  return [u, v];
}

// Raycast a normalized 0..1000 image pixel onto the horizontal plane z = zPlaneM in world space.
export function raycastHeadPixel(
  uThousand: number,
  vThousand: number,
  zPlaneM: number,
  cam: HeadCameraPose,
): Vec3 | undefined {
  const { width, height, fx, fy, cx: ox, cy: oy } = cam.intrinsics;
  const u = (uThousand / 1000) * width;
  const v = (vThousand / 1000) * height;
  // Ray direction in camera frame (+X right, +Y up, -Z forward).
  const dirCam: Vec3 = [(u - ox) / fx, -(v - oy) / fy, -1];
  const r = cam.rotation;
  const dirWorld: Vec3 = [
    r[0] * dirCam[0] + r[1] * dirCam[1] + r[2] * dirCam[2],
    r[3] * dirCam[0] + r[4] * dirCam[1] + r[5] * dirCam[2],
    r[6] * dirCam[0] + r[7] * dirCam[1] + r[8] * dirCam[2],
  ];
  if (Math.abs(dirWorld[2]) < 1e-5) return undefined;
  const t = (zPlaneM - cam.position[2]) / dirWorld[2];
  if (t <= 0.05 || t > 5.0) return undefined;
  return [
    cam.position[0] + dirWorld[0] * t,
    cam.position[1] + dirWorld[1] * t,
    zPlaneM,
  ];
}

// CRC32 table for pure-TypeScript PNG chunk encoding.
const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(bytes: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

export function decodePng(png: Uint8Array): RgbaImage {
  const view = new DataView(png.buffer, png.byteOffset, png.byteLength);
  let width = 0;
  let height = 0;
  let bitDepth = 8;
  let colorType = 6;
  const idats: Uint8Array[] = [];
  let offset = 8;
  while (offset + 8 <= png.byteLength) {
    const len = view.getUint32(offset, false);
    const type = String.fromCharCode(png[offset + 4], png[offset + 5], png[offset + 6], png[offset + 7]);
    const start = offset + 8;
    if (type === 'IHDR') {
      width = view.getUint32(start, false);
      height = view.getUint32(start + 4, false);
      bitDepth = png[start + 8];
      colorType = png[start + 9];
    } else if (type === 'IDAT') {
      idats.push(png.subarray(start, start + len));
    } else if (type === 'IEND') {
      break;
    }
    offset = start + len + 4;
  }
  if (!width || !height || bitDepth !== 8 || (colorType !== 2 && colorType !== 6)) {
    throw new Error(`Unsupported PNG format (${width}x${height}, depth=${bitDepth}, colorType=${colorType})`);
  }
  const bpp = colorType === 6 ? 4 : 3;
  const stride = width * bpp;
  const totalIdat = idats.reduce((sum, c) => sum + c.byteLength, 0);
  const compressed = new Uint8Array(totalIdat);
  let pos = 0;
  for (const chunk of idats) {
    compressed.set(chunk, pos);
    pos += chunk.byteLength;
  }
  const raw = inflateSync(compressed);
  const recon = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)];
    const srcRow = y * (stride + 1) + 1;
    const dstRow = y * stride;
    for (let x = 0; x < stride; x++) {
      const byte = raw[srcRow + x];
      const a = x >= bpp ? recon[dstRow + x - bpp] : 0;
      const b = y > 0 ? recon[dstRow - stride + x] : 0;
      const c = x >= bpp && y > 0 ? recon[dstRow - stride + x - bpp] : 0;
      let val = byte;
      if (filter === 1) val = (byte + a) & 0xff;
      else if (filter === 2) val = (byte + b) & 0xff;
      else if (filter === 3) val = (byte + ((a + b) >> 1)) & 0xff;
      else if (filter === 4) val = (byte + paeth(a, b, c)) & 0xff;
      recon[dstRow + x] = val;
    }
  }
  if (bpp === 4) return { width, height, data: recon };
  const rgba = new Uint8Array(width * height * 4);
  for (let i = 0, j = 0; i < recon.length; i += 3, j += 4) {
    rgba[j] = recon[i];
    rgba[j + 1] = recon[i + 1];
    rgba[j + 2] = recon[i + 2];
    rgba[j + 3] = 255;
  }
  return { width, height, data: rgba };
}

function pngChunk(type: string, body: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + body.byteLength);
  const view = new DataView(out.buffer);
  view.setUint32(0, body.byteLength, false);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(body, 8);
  view.setUint32(8 + body.byteLength, crc32(out.subarray(4, 8 + body.byteLength)), false);
  return out;
}

export function encodePng(img: RgbaImage): Uint8Array {
  const { width, height, data } = img;
  // Encode as RGB (colorType 2) with Sub filter (1) for compact, fast PNG output.
  const stride = width * 3;
  const raw = new Uint8Array(height * (stride + 1));
  for (let y = 0; y < height; y++) {
    const rowOut = y * (stride + 1);
    raw[rowOut] = 1; // Sub filter
    let prevR = 0,
      prevG = 0,
      prevB = 0;
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 4;
      const r = data[idx],
        g = data[idx + 1],
        b = data[idx + 2];
      const o = rowOut + 1 + x * 3;
      raw[o] = (r - prevR) & 0xff;
      raw[o + 1] = (g - prevG) & 0xff;
      raw[o + 2] = (b - prevB) & 0xff;
      prevR = r;
      prevG = g;
      prevB = b;
    }
  }
  const ihdr = new Uint8Array(13);
  const ihdrView = new DataView(ihdr.buffer);
  ihdrView.setUint32(0, width, false);
  ihdrView.setUint32(4, height, false);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 2; // RGB
  const idat = deflateSync(raw, { level: 3 });
  const sig = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const c1 = pngChunk('IHDR', ihdr);
  const c2 = pngChunk('IDAT', new Uint8Array(idat.buffer, idat.byteOffset, idat.byteLength));
  const c3 = pngChunk('IEND', new Uint8Array(0));
  const out = new Uint8Array(sig.length + c1.length + c2.length + c3.length);
  let p = 0;
  for (const part of [sig, c1, c2, c3]) {
    out.set(part, p);
    p += part.length;
  }
  return out;
}

// Compact 3x5 bitmap font for crisp HUD numbers and tags.
const FONT: Record<string, string[]> = {
  '0': ['111', '101', '101', '101', '111'],
  '1': ['010', '110', '010', '010', '111'],
  '2': ['111', '001', '111', '100', '111'],
  '3': ['111', '001', '111', '001', '111'],
  '4': ['101', '101', '111', '001', '001'],
  '5': ['111', '100', '111', '001', '111'],
  '6': ['111', '100', '111', '101', '111'],
  '7': ['111', '001', '001', '010', '010'],
  '8': ['111', '101', '111', '101', '111'],
  '9': ['111', '101', '111', '001', '111'],
  L: ['100', '100', '100', '100', '111'],
  R: ['110', '101', '110', '101', '101'],
  T: ['111', '010', '010', '010', '010'],
  S: ['111', '100', '111', '001', '111'],
  C: ['111', '100', '100', '100', '111'],
  O: ['111', '101', '101', '101', '111'],
  N: ['101', '111', '111', '101', '101'],
  A: ['010', '101', '111', '101', '101'],
  E: ['111', '100', '110', '100', '111'],
  H: ['101', '101', '111', '101', '101'],
  D: ['110', '101', '101', '101', '110'],
  I: ['111', '010', '010', '010', '111'],
  P: ['111', '101', '111', '100', '100'],
  W: ['101', '101', '111', '111', '101'],
  U: ['101', '101', '101', '101', '111'],
  G: ['111', '100', '101', '101', '111'],
  M: ['101', '111', '111', '101', '101'],
  B: ['110', '101', '110', '101', '110'],
  F: ['111', '100', '110', '100', '100'],
  K: ['101', '101', '110', '101', '101'],
  V: ['101', '101', '101', '101', '010'],
  X: ['101', '101', '010', '101', '101'],
  Y: ['101', '101', '010', '010', '010'],
  Z: ['111', '001', '010', '100', '111'],
  '.': ['000', '000', '000', '000', '010'],
  '-': ['000', '000', '111', '000', '000'],
  '+': ['000', '010', '111', '010', '000'],
  '=': ['000', '111', '000', '111', '000'],
  ':': ['000', '010', '000', '010', '000'],
  ' ': ['000', '000', '000', '000', '000'],
};

function blendPixel(img: RgbaImage, x: number, y: number, r: number, g: number, b: number, a: number) {
  const ix = Math.round(x),
    iy = Math.round(y);
  if (ix < 0 || ix >= img.width || iy < 0 || iy >= img.height) return;
  const idx = (iy * img.width + ix) * 4;
  const inv = 1 - a;
  img.data[idx] = Math.round(img.data[idx] * inv + r * a);
  img.data[idx + 1] = Math.round(img.data[idx + 1] * inv + g * a);
  img.data[idx + 2] = Math.round(img.data[idx + 2] * inv + b * a);
  img.data[idx + 3] = 255;
}

function fillRect(img: RgbaImage, x0: number, y0: number, w: number, h: number, r: number, g: number, b: number, a: number) {
  for (let y = Math.max(0, y0); y < Math.min(img.height, y0 + h); y++) {
    for (let x = Math.max(0, x0); x < Math.min(img.width, x0 + w); x++) {
      blendPixel(img, x, y, r, g, b, a);
    }
  }
}

function drawText(img: RgbaImage, text: string, x: number, y: number, scale: number, r: number, g: number, b: number, a = 1) {
  const upper = text.toUpperCase();
  let cx = x;
  for (const ch of upper) {
    const glyph = FONT[ch];
    if (glyph) {
      for (let row = 0; row < 5; row++) {
        for (let col = 0; col < 3; col++) {
          if (glyph[row][col] === '1') {
            fillRect(img, cx + col * scale, y + row * scale, scale, scale, r, g, b, a);
          }
        }
      }
    }
    cx += 4 * scale;
  }
}

function drawCircle(img: RgbaImage, cx: number, cy: number, radius: number, r: number, g: number, b: number, a: number, filled: boolean) {
  const r2 = radius * radius;
  const inner2 = Math.max(0, (radius - 1.6) * (radius - 1.6));
  for (let dy = -Math.ceil(radius); dy <= Math.ceil(radius); dy++) {
    for (let dx = -Math.ceil(radius); dx <= Math.ceil(radius); dx++) {
      const d2 = dx * dx + dy * dy;
      if (d2 <= r2 && (filled || d2 >= inner2)) {
        blendPixel(img, cx + dx, cy + dy, r, g, b, a);
      }
    }
  }
}

function cropAndScale(img: RgbaImage, box: [number, number, number, number]): RgbaImage {
  const x1 = Math.max(0, Math.min(img.width - 2, Math.floor((box[0] / 1000) * img.width)));
  const y1 = Math.max(0, Math.min(img.height - 2, Math.floor((box[1] / 1000) * img.height)));
  const x2 = Math.max(x1 + 2, Math.min(img.width, Math.ceil((box[2] / 1000) * img.width)));
  const y2 = Math.max(y1 + 2, Math.min(img.height, Math.ceil((box[3] / 1000) * img.height)));
  const cw = x2 - x1;
  const ch = y2 - y1;
  const scale = cw < 320 ? 2 : 1;
  const outW = cw * scale;
  const outH = ch * scale;
  const out = new Uint8Array(outW * outH * 4);
  for (let oy = 0; oy < outH; oy++) {
    const sy = y1 + oy / scale;
    const y0 = Math.min(img.height - 1, Math.floor(sy));
    const y1i = Math.min(img.height - 1, y0 + 1);
    const fy = sy - y0;
    for (let ox = 0; ox < outW; ox++) {
      const sx = x1 + ox / scale;
      const x0 = Math.min(img.width - 1, Math.floor(sx));
      const x1i = Math.min(img.width - 1, x0 + 1);
      const fx = sx - x0;
      const dst = (oy * outW + ox) * 4;
      const i00 = (y0 * img.width + x0) * 4;
      const i10 = (y0 * img.width + x1i) * 4;
      const i01 = (y1i * img.width + x0) * 4;
      const i11 = (y1i * img.width + x1i) * 4;
      for (let c = 0; c < 3; c++) {
        const top = img.data[i00 + c] * (1 - fx) + img.data[i10 + c] * fx;
        const bot = img.data[i01 + c] * (1 - fx) + img.data[i11 + c] * fx;
        out[dst + c] = Math.round(top * (1 - fy) + bot * fy);
      }
      out[dst + 3] = 255;
    }
  }
  return { width: outW, height: outH, data: out };
}

// Annotate a calibrated Head camera PNG with optional 0..1000 grid, L/R fingertip markers, caption, and crop.
export function annotateHeadPng(png: Uint8Array, opts: AnnotateOptions): Uint8Array {
  const needsWork = Boolean(opts.grid || opts.markers?.length || opts.caption || opts.crop);
  if (!needsWork) return png;
  let img = decodePng(png);
  const { width, height } = img;

  // 1. Optional subtle 0..1000 coordinate grid.
  if (opts.grid) {
    for (let step = 100; step < 1000; step += 100) {
      const major = step === 500;
      const alpha = major ? 0.32 : 0.18;
      const gx = Math.round((step / 1000) * width);
      const gy = Math.round((step / 1000) * height);
      for (let y = 0; y < height; y++) {
        if (major || (y & 3) < 2) blendPixel(img, gx, y, 255, 255, 255, alpha);
      }
      for (let x = 0; x < width; x++) {
        if (major || (x & 3) < 2) blendPixel(img, x, gy, 255, 255, 255, alpha);
      }
      if (step % 200 === 0) {
        fillRect(img, gx + 2, 2, 16, 9, 15, 23, 42, 0.55);
        drawText(img, String(step), gx + 4, 4, 1, 226, 232, 240, 0.9);
        fillRect(img, 2, gy + 2, 16, 9, 15, 23, 42, 0.55);
        drawText(img, String(step), 4, gy + 4, 1, 226, 232, 240, 0.9);
      }
    }
  }

  // 2. Optional projected L/R fingertip crosshairs.
  if (opts.markers?.length && opts.camera) {
    for (const marker of opts.markers) {
      const px = projectWorldToPixel(marker.worldPos, opts.camera, width, height);
      if (!px) continue;
      const [mx, my] = px;
      const [r, g, b] = marker.color;
      // Outer dark halo for readability on light wood tables.
      drawCircle(img, mx, my, 9, 15, 23, 42, 0.75, false);
      drawCircle(img, mx, my, 7.5, r, g, b, 0.95, false);
      for (let d = -12; d <= 12; d++) {
        if (Math.abs(d) >= 4) {
          blendPixel(img, mx + d, my, r, g, b, 0.9);
          blendPixel(img, mx, my + d, r, g, b, 0.9);
        }
      }
      const lx = Math.round(mx + 10);
      const ly = Math.round(my - 8);
      fillRect(img, lx - 2, ly - 2, 10, 14, 15, 23, 42, 0.8);
      drawText(img, marker.label, lx, ly, 2, r, g, b, 1);
    }
  }

  // 3. Optional normalized crop [x1, y1, x2, y2] in 0..1000 space.
  if (opts.crop) {
    img = cropAndScale(img, opts.crop);
  }

  // 4. Optional top-left timestamp/event pill (drawn after crop so it is always legible).
  if (opts.caption) {
    const padX = 6;
    const textW = opts.caption.length * 8 + padX * 2;
    fillRect(img, 6, 6, textW, 18, 15, 23, 42, 0.78);
    drawText(img, opts.caption, 6 + padX, 10, 2, 241, 245, 249, 0.96);
  }

  return encodePng(img);
}
