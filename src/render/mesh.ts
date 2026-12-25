import * as T from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import type { Geometry, Shape, Skin } from './geometry';
import { deform } from './skin';
import { ashTexture } from './studio';
function tabletopTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = 1024;
  canvas.height = 512;
  const ctx = canvas.getContext('2d')!,
    pixels = ctx.createImageData(canvas.width, canvas.height);
  let seed = 271;
  for (let y = 0; y < canvas.height; y++)
    for (let x = 0; x < canvas.width; x++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      const v = 159 + (seed / 4294967296 - 0.5) * 9 + 0.8 * Math.sin(x / 39 + y / 41);
      const i = (y * canvas.width + x) * 4;
      pixels.data.set([v, v, v, 255], i);
    }
  ctx.putImageData(pixels, 0, 0);
  const texture = new T.CanvasTexture(canvas);
  texture.colorSpace = T.SRGBColorSpace;
  texture.anisotropy = 4;
  return texture;
}
// The material of a shape: its color or texture with its stated finish. A shape that states no finish has the
// default of its kind here. No robot part is named here: the robot package states the finish of each.
function surface(s: Pick<Shape, 'name' | 'color' | 'finish' | 'texture' | 'normalMap'>, object: boolean, maps: Map<number, T.Texture>) {
  // A normal map is laid by the surface's texture coordinates, which start at the image's first row. Its green
  // channel points up the image, so along falling coordinates.
  const relief =
    s.normalMap === undefined ? {} : { normalMap: maps.get(s.normalMap), normalScale: new T.Vector2(1, -1) };
  const color = new T.Color().setRGB(s.color[0], s.color[1], s.color[2], T.SRGBColorSpace);
  if (s.texture !== undefined)
    return new T.MeshStandardMaterial({
      ...(!object ? { color } : {}),
      map: maps.get(s.texture),
      metalness: s.finish?.metallic ?? 0.05,
      roughness: s.finish?.roughness ?? 0.6,
      ...relief,
    });
  let metalness = 0.14,
    roughness = 0.47;
  if (s.finish) {
    metalness = s.finish.metallic;
    roughness = s.finish.roughness;
  } else if (object) {
    const [r, g, b] = s.color.map((v) => Math.round(v * 255) / 255);
    color.setRGB(r, g, b, T.SRGBColorSpace);
    roughness = 0.46;
    metalness = 0.05;
  } else if (s.name === 'floor') {
    color.set(0xaaaaaa);
    roughness = 0.92;
    metalness = 0;
  } else if (s.name === 'table_top')
    return new T.MeshStandardMaterial({
      map: typeof document === 'undefined' ? ashTexture() : tabletopTexture(),
      roughness: 0.64,
    });
  return new T.MeshStandardMaterial({ color, metalness, roughness, ...relief });
}
export function surfaceBuffers(geometry: Geometry) {
  const buffers = new Map<number, T.BufferGeometry>();
  for (const mesh of geometry.surfaces) {
    const g = new T.BufferGeometry();
    g.setAttribute('position', new T.BufferAttribute(mesh.vertices, 3));
    g.setAttribute('normal', new T.BufferAttribute(mesh.normals, 3));
    if (mesh.uvs) g.setAttribute('uv', new T.BufferAttribute(mesh.uvs, 2));
    buffers.set(mesh.id, g);
  }
  return buffers;
}
// The geometry's textures, mipmapped. Their first row is where texture coordinates start.
export function textureMaps(geometry: Geometry) {
  const maps = new Map<number, T.Texture>();
  for (const t of geometry.textures) {
    const map = new T.DataTexture(t.pixels, t.width, t.height, T.RGBAFormat);
    map.colorSpace = t.linear ? T.NoColorSpace : T.SRGBColorSpace;
    map.wrapS = map.wrapT = t.clamp ? T.ClampToEdgeWrapping : T.RepeatWrapping;
    map.magFilter = T.LinearFilter;
    map.minFilter = T.LinearMipmapLinearFilter;
    map.generateMipmaps = true;
    map.anisotropy = t.clamp ? 8 : 4;
    map.needsUpdate = true;
    maps.set(t.id, map);
  }
  return maps;
}
// A shape's mesh at the pose each frame gives it. Shapes of one part and color share a material.
export function shapeMesh(
  s: Shape,
  buffers: Map<number, T.BufferGeometry>,
  materials: Map<string, T.Material>,
  maps: Map<number, T.Texture>,
  object = false,
) {
  const [x, y, z] = s.size;
  let g: T.BufferGeometry;
  switch (s.kind) {
    case 0:
      g = new T.PlaneGeometry(x * 4, y * 4);
      break;
    case 2:
      g = new T.SphereGeometry(x, 24, 16);
      break;
    case 4:
      g = new T.SphereGeometry(1, 24, 16).scale(x, y, z);
      break;
    case 5:
      g = new T.CylinderGeometry(x, x, y * 2, 48).rotateX(Math.PI / 2);
      break;
    case 6:
      g = new RoundedBoxGeometry(x * 2, y * 2, z * 2, 1, Math.min(0.0017, x / 4, y / 4, z / 4));
      break;
    case 7:
      g = buffers.get(s.mesh)!;
      break;
    default:
      throw new Error(`Unsupported workcell geometry ${s.kind}`);
  }
  const key = [s.name.split('_visual_')[0], s.color, s.texture, s.normalMap, s.finish?.roughness, s.finish?.metallic].join('/');
  let mat = materials.get(key);
  if (!mat) {
    mat = surface(s, object, maps);
    materials.set(key, mat);
  }
  const mesh = new T.Mesh(g, mat);
  mesh.name = s.name;
  mesh.castShadow = s.kind !== 0;
  mesh.receiveShadow = true;
  mesh.matrixAutoUpdate = false;
  return mesh;
}
// A skin's mesh in the world. It has the skin's form at its bind pose until poseSkin gives it a frame's.
export function skinMesh(skin: Skin, maps: Map<number, T.Texture>) {
  const g = new T.BufferGeometry();
  g.setAttribute('position', new T.BufferAttribute(skin.vertices.slice(), 3));
  g.setAttribute('normal', new T.BufferAttribute(skin.normals.slice(), 3));
  g.setAttribute('uv', new T.BufferAttribute(skin.uvs, 2));
  g.setIndex(new T.BufferAttribute(skin.faces, 1));
  const mesh = new T.Mesh(g, surface(skin, false, maps));
  mesh.name = skin.name;
  mesh.userData.skin = skin;
  mesh.castShadow = mesh.receiveShadow = true;
  mesh.matrixAutoUpdate = false;
  // Its vertices are world positions that change with every frame, so its bounds are found when they are asked for.
  mesh.frustumCulled = false;
  return mesh;
}
// Bends a skin's mesh to the poses of its bones, which `rows` holds from the row `row` on.
export function poseSkin(mesh: T.Mesh, rows: ArrayLike<number>, row: number) {
  const g = mesh.geometry,
    position = g.getAttribute('position') as T.BufferAttribute,
    normal = g.getAttribute('normal') as T.BufferAttribute;
  deform(mesh.userData.skin, rows, row * 12, position.array as Float32Array, normal.array as Float32Array);
  position.needsUpdate = normal.needsUpdate = true;
  g.boundingBox = g.boundingSphere = null;
}
export function matrix(out: T.Matrix4, v: Float64Array, o: number) {
  return out.set(
    v[o + 3],
    v[o + 4],
    v[o + 5],
    v[o],
    v[o + 6],
    v[o + 7],
    v[o + 8],
    v[o + 1],
    v[o + 9],
    v[o + 10],
    v[o + 11],
    v[o + 2],
    0,
    0,
    0,
    1,
  );
}
