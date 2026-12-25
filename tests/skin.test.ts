import { expect, test } from 'bun:test';
import type { Skin } from '../src/render/geometry';
import { deform, skinPieces } from '../src/render/skin';
import fixture from './fixtures/skin.json';

const skin: Skin = {
  name: 'sleeve',
  bones: [7, 9],
  joints: [undefined, 3],
  bind: Float64Array.from(fixture.bind.flat()),
  vertices: Float32Array.from(fixture.vertices.flat()),
  normals: Float32Array.from(fixture.normals.flat()),
  uvs: new Float32Array(fixture.vertices.length * 2),
  faces: Uint32Array.from(fixture.faces.flat()),
  influences: Uint32Array.from(fixture.influences.flat()),
  weights: Float32Array.from(fixture.weights.flat()),
  color: [0.1, 0.1, 0.1],
  finish: { roughness: 0.9, metallic: 0 },
};
const close = (found: ArrayLike<number>, expected: number[]) =>
  expected.forEach((value, i) => expect(found[i]).toBeCloseTo(value, 6));

test('a skin bends by the blend of its bones as dual quaternions', () => {
  const vertices = new Float32Array(skin.vertices.length),
    normals = new Float32Array(skin.normals.length);
  // The bones' rows start after one other row.
  deform(skin, [...new Array(12).fill(NaN), ...fixture.poses.flat()], 12, vertices, normals);
  close(vertices, fixture.expected.vertices.flat());
  close(normals, fixture.expected.normals.flat());
});

test('a skin at its bind pose is the mesh it states', () => {
  // A bone's pose at the bind is the inverse of its bind matrix. The second bone is bound at (1, 0, 0), unturned.
  const vertices = new Float32Array(skin.vertices.length),
    normals = new Float32Array(skin.normals.length);
  deform(skin, [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1], 0, vertices, normals);
  close(vertices, fixture.vertices.flat());
  close(normals, fixture.normals.flat());
});

test("a skin's pieces hold each face in the frame of each bone that moves it much", () => {
  const pieces = skinPieces(skin, 40);
  expect(pieces.map((p) => [p.shape.id, p.shape.name, p.shape.mesh, p.shape.joint, p.surface.id])).toEqual([
    [7, 'sleeve_0', 40, undefined, 40],
    [9, 'sleeve_1', 41, 3, 41],
  ]);
  expect(pieces[0].shape).toMatchObject({ kind: 7, color: skin.color, finish: skin.finish });
  // The second face is the first bone's, whose frame is the bind's. The first face, which the second bone moves three
  // times as much, is not.
  close(pieces[0].surface.vertices, [2, 0, 0, 2, 0, 0, 1, 0, 1]);
  expect(pieces[0].surface.vertices.length).toBe(9);
  // The second bone is bound at (1, 0, 0). The first face is its own, and it moves the second 1.25 to the first
  // bone's 1.75, so that face lies in both pieces.
  close(pieces[1].surface.vertices, [1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1]);
  close(pieces[1].surface.normals, [1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1]);
});
