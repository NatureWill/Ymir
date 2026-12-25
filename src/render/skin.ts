import type { Shape, Skin, Surface } from './geometry';

// A rotation matrix, row-major at `at`, as a unit quaternion w, x, y, z.
function quaternion(m: ArrayLike<number>, at: number, out: Float64Array, to: number) {
  const m00 = m[at], m01 = m[at + 1], m02 = m[at + 2];
  const m10 = m[at + 3], m11 = m[at + 4], m12 = m[at + 5];
  const m20 = m[at + 6], m21 = m[at + 7], m22 = m[at + 8];
  const trace = m00 + m11 + m22;
  let w, x, y, z;
  if (trace > 0) {
    const s = Math.sqrt(trace + 1) * 2;
    [w, x, y, z] = [s / 4, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s];
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1 + m00 - m11 - m22) * 2;
    [w, x, y, z] = [(m21 - m12) / s, s / 4, (m01 + m10) / s, (m02 + m20) / s];
  } else if (m11 > m22) {
    const s = Math.sqrt(1 + m11 - m00 - m22) * 2;
    [w, x, y, z] = [(m02 - m20) / s, (m01 + m10) / s, s / 4, (m12 + m21) / s];
  } else {
    const s = Math.sqrt(1 + m22 - m00 - m11) * 2;
    [w, x, y, z] = [(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, s / 4];
  }
  const n = Math.hypot(w, x, y, z);
  out[to] = w / n;
  out[to + 1] = x / n;
  out[to + 2] = y / n;
  out[to + 3] = z / n;
}

// A skin's vertices and normals in the world, with each bone at the pose `rows` gives it from `at` on: twelve values per
// bone, a position and a row-major rotation, in the order of the skin's bones.
// Each bone's motion from the bind pose is a dual quaternion. A vertex takes the blend of its bones' by their weights,
// so a bend keeps the skin's volume where a blend of matrices would pinch it. tests/fixtures/skin.json holds a
// reference geometry test case.
export function deform(skin: Skin, rows: ArrayLike<number>, at: number, vertices: Float32Array, normals: Float32Array) {
  const { bind, influences, weights } = skin;
  const count = skin.bones.length;
  // Per bone: the rotation's quaternion, then the dual part that holds the translation.
  const motion = new Float64Array(count * 8),
    turn = new Float64Array(9);
  for (let b = 0; b < count; b++) {
    const p = at + b * 12,
      q = b * 12;
    // The bone's pose after the bind: rotation P B, translation P b + p.
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 3; j++)
        turn[i * 3 + j] =
          rows[p + 3 + i * 3] * bind[q + 3 + j] + rows[p + 4 + i * 3] * bind[q + 6 + j] + rows[p + 5 + i * 3] * bind[q + 9 + j];
    const t = [0, 1, 2].map(
      (i) => rows[p + 3 + i * 3] * bind[q] + rows[p + 4 + i * 3] * bind[q + 1] + rows[p + 5 + i * 3] * bind[q + 2] + rows[p + i]
    );
    quaternion(turn, 0, motion, b * 8);
    const [w, x, y, z] = motion.subarray(b * 8, b * 8 + 4);
    motion[b * 8 + 4] = -0.5 * (t[0] * x + t[1] * y + t[2] * z);
    motion[b * 8 + 5] = 0.5 * (t[0] * w + t[1] * z - t[2] * y);
    motion[b * 8 + 6] = 0.5 * (-t[0] * z + t[1] * w + t[2] * x);
    motion[b * 8 + 7] = 0.5 * (t[0] * y - t[1] * x + t[2] * w);
  }
  const blend = new Float64Array(8);
  for (let v = 0; v < skin.vertices.length / 3; v++) {
    blend.fill(0);
    const first = influences[v * 4] * 8;
    for (let k = 0; k < 4; k++) {
      const weight = weights[v * 4 + k];
      if (!weight) continue;
      const b = influences[v * 4 + k] * 8;
      // A quaternion and its negative are one rotation. Each bone's is taken on the side of the first's.
      const side =
        motion[first] * motion[b] + motion[first + 1] * motion[b + 1] + motion[first + 2] * motion[b + 2] + motion[first + 3] * motion[b + 3];
      const signed = side < 0 ? -weight : weight;
      for (let i = 0; i < 8; i++) blend[i] += signed * motion[b + i];
    }
    const n = Math.hypot(blend[0], blend[1], blend[2], blend[3]) || 1;
    const w = blend[0] / n, x = blend[1] / n, y = blend[2] / n, z = blend[3] / n;
    const dw = blend[4] / n, dx = blend[5] / n, dy = blend[6] / n, dz = blend[7] / n;
    const tx = 2 * (dx * w - x * dw + (y * dz - z * dy)),
      ty = 2 * (dy * w - y * dw + (z * dx - x * dz)),
      tz = 2 * (dz * w - z * dw + (x * dy - y * dx));
    // p + 2 r × (r × p + w p), the rotation of p by the unit quaternion (w, r), for the vertex and then its normal.
    const at = v * 3;
    let px = skin.vertices[at], py = skin.vertices[at + 1], pz = skin.vertices[at + 2];
    let cx = y * pz - z * py + w * px, cy = z * px - x * pz + w * py, cz = x * py - y * px + w * pz;
    vertices[at] = px + 2 * (y * cz - z * cy) + tx;
    vertices[at + 1] = py + 2 * (z * cx - x * cz) + ty;
    vertices[at + 2] = pz + 2 * (x * cy - y * cx) + tz;
    px = skin.normals[at];
    py = skin.normals[at + 1];
    pz = skin.normals[at + 2];
    cx = y * pz - z * py + w * px;
    cy = z * px - x * pz + w * py;
    cz = x * py - y * px + w * pz;
    normals[at] = px + 2 * (y * cz - z * cy);
    normals[at + 1] = py + 2 * (z * cx - x * cz);
    normals[at + 2] = pz + 2 * (x * cy - y * cx);
  }
}

// A skin as rigid pieces, one per bone in the bones' order: every face with the bone that moves it most, in that bone's
// frame, and also with each other bone that moves it at least half as much. A piece moves as a shape does, by its
// bone's pose alone, so the pieces part where the skin bends. The faces two bones share lie in both their pieces, which
// overlap there and so open no gap at a moderate bend. The pieces serve where the skin itself cannot: a view marks,
// picks and previews the robot link by link, and a renderer that draws rigid shapes only draws the pieces in place of
// the skin. A bone that moves no face has an empty piece. `firstMesh` is the id of the first piece's surface.
export function skinPieces(skin: Skin, firstMesh: number): { shape: Shape; surface: Surface }[] {
  const { bind, faces, influences, weights } = skin;
  const count = skin.bones.length;
  // The bones of each face, face after face.
  const owners: number[][] = [],
    sizes = new Uint32Array(count),
    share = new Float64Array(count);
  for (let f = 0; f < faces.length / 3; f++) {
    share.fill(0);
    for (let corner = 0; corner < 3; corner++)
      for (let k = 0; k < 4; k++) share[influences[faces[f * 3 + corner] * 4 + k]] += weights[faces[f * 3 + corner] * 4 + k];
    const most = Math.max(...share);
    owners.push(Array.from(share.keys()).filter((b) => share[b] >= most / 2));
    for (const b of owners[f]) sizes[b]++;
  }
  const pieces = skin.bones.map((bone, b) => ({
    shape: {
      id: bone,
      name: `${skin.name}_${b}`,
      kind: 7,
      mesh: firstMesh + b,
      size: [0, 0, 0],
      color: skin.color,
      ...(skin.finish && { finish: skin.finish }),
      joint: skin.joints[b],
    } satisfies Shape,
    surface: { id: firstMesh + b, vertices: new Float32Array(sizes[b] * 9), normals: new Float32Array(sizes[b] * 9) },
  }));
  const filled = new Uint32Array(count);
  owners.forEach((bones, f) => {
    for (const b of bones) {
      const q = b * 12,
        { vertices, normals } = pieces[b].surface;
      for (let corner = 0; corner < 3; corner++) {
        const v = faces[f * 3 + corner] * 3,
          to = filled[b]++ * 3;
        for (let i = 0; i < 3; i++) {
          const r = q + 3 + i * 3;
          vertices[to + i] =
            bind[r] * skin.vertices[v] + bind[r + 1] * skin.vertices[v + 1] + bind[r + 2] * skin.vertices[v + 2] + bind[q + i];
          normals[to + i] = bind[r] * skin.normals[v] + bind[r + 1] * skin.normals[v + 1] + bind[r + 2] * skin.normals[v + 2];
        }
      }
    }
  });
  return pieces;
}
