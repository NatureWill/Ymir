import type { MjData, MjModel } from '@mujoco/mujoco';
import type { Physics } from '../physics/mujoco';
import { wristCamerasOf } from '../render/cameras';
import type { Finish, Geometry, ObjectPreview, Shape, Skin, Surface, Texture } from './protocol';

export interface VisualMesh {
  vertices: Float32Array;
  normals: Float32Array;
  faces: Uint32Array;
  faceNormals: Uint32Array;
  texcoords?: Float32Array;
  faceTexcoords?: Uint32Array;
}
type Stated = Finish & { color?: number[]; normalMap?: number; map?: number };
// What a package draws of its robot. `geoms` gives the drawn-only meshes by geom id: in the physics model each such
// geom is a small sphere. `finishes` gives, by geom id, how each drawn geom of the robot is finished, with the sRGB
// color that replaces the geom's own where the robot description states one. `covered` are the robot's geoms that lie
// under a skin, of which nothing is drawn. `added` are rigid parts beyond the model's geoms: each rides on a geom,
// with its mesh in that geom's frame. `skins` bend with the geoms they name as bones. `maps` are the images the
// finishes name, each by its position: a `normalMap` for a surface's relief, and a `map` for the base colour of a
// skin.
export interface Visuals {
  geoms: Map<number, number>;
  meshes: VisualMesh[];
  finishes: Map<number, Stated>;
  covered: Set<number>;
  added: { name: string; geom: number; mesh: number; finish: Stated }[];
  skins: (Pick<Skin, 'name' | 'bones' | 'vertices' | 'normals' | 'uvs' | 'faces' | 'influences' | 'weights'> & {
    bind: number[][];
    finish: Stated;
  })[];
  maps: { width: number; height: number; pixels: Uint8Array }[];
}
export function readVisuals(bytes: ArrayBuffer): Visuals {
  const fail = () => new Error('Invalid workcell visuals');
  const length = bytes.byteLength >= 4 ? new DataView(bytes).getUint32(0, true) : -1;
  if (length < 0 || length % 4 || 4 + length > bytes.byteLength) throw fail();
  let header: unknown;
  try {
    header = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 4, length)));
  } catch {
    throw fail();
  }
  const { format, geoms, meshes, ...rest } = (header ?? {}) as Record<string, unknown>;
  const version = ['ymir-visuals@1', 'ymir-visuals@2', 'ymir-visuals@3'].indexOf(format as string) + 1;
  const { finishes, finished } = version === 1 && rest.finishes === undefined ? { finishes: [], finished: [] } : rest;
  const { covered, added, skins, maps } = version < 3 && rest.covered === undefined ? { covered: [], added: [], skins: [], maps: [] } : rest;
  const count = (v: unknown) => Number.isSafeInteger(v) && (v as number) >= 0;
  const unit = (v: unknown) => typeof v === 'number' && v >= 0 && v <= 1;
  const lists = [meshes, geoms, finishes, finished, covered, added, skins, maps] as any[][];
  if (
    !version ||
    lists.some((list) => !Array.isArray(list)) ||
    lists[7].some((m) => !count(m?.width) || !count(m?.height)) ||
    lists[2].some(
      (f) =>
        !unit(f?.roughness) ||
        !unit(f?.metallic) ||
        (f.color !== undefined && !(Array.isArray(f.color) && f.color.length === 3 && f.color.every(unit))) ||
        (f.normalMap !== undefined && !(count(f.normalMap) && f.normalMap < lists[7].length)) ||
        (f.map !== undefined && !(count(f.map) && f.map < lists[7].length))
    ) ||
    lists[3].some((g) => !Array.isArray(g) || g.length !== 2 || !count(g[0]) || !count(g[1]) || g[1] >= lists[2].length) ||
    lists[0].some(
      (m) =>
        !count(m?.vertices) ||
        !count(m?.normals) ||
        !count(m?.faces) ||
        (m.texcoords !== undefined && !count(m.texcoords))
    ) ||
    lists[1].some(
      (g) => !Array.isArray(g) || g.length !== 2 || !count(g[0]) || !count(g[1]) || g[1] >= lists[0].length
    ) ||
    !lists[4].every(count) ||
    lists[5].some(
      (a) =>
        typeof a?.name !== 'string' ||
        !count(a.geom) ||
        !count(a.mesh) ||
        a.mesh >= lists[0].length ||
        !count(a.finish) ||
        a.finish >= lists[2].length
    ) ||
    lists[6].some(
      (s) =>
        typeof s?.name !== 'string' ||
        !Array.isArray(s.bones) ||
        !s.bones.length ||
        !s.bones.every(count) ||
        !Array.isArray(s.bind) ||
        s.bind.length !== s.bones.length ||
        s.bind.some((b: unknown) => !Array.isArray(b) || b.length !== 12 || !b.every(Number.isFinite)) ||
        !count(s.vertices) ||
        !count(s.faces) ||
        !count(s.finish) ||
        s.finish >= lists[2].length
    )
  )
    throw fail();
  let offset = 4 + length;
  const take = <T>(Kind: new (b: ArrayBuffer, o: number, n: number) => T, n: number) => {
    if (offset + n * 4 > bytes.byteLength) throw fail();
    const view = new Kind(bytes, offset, n);
    offset += n * 4;
    return view;
  };
  const parts = lists[0].map(({ vertices, normals, faces, texcoords }: Record<string, number | undefined>) => {
    const vCount = vertices as number,
      nCount = normals as number,
      fCount = faces as number;
    const mesh: VisualMesh = {
      vertices: take(Float32Array, vCount * 3),
      normals: take(Float32Array, nCount * 3),
      faces: take(Uint32Array, fCount * 3),
      faceNormals: take(Uint32Array, fCount * 3),
      ...(texcoords !== undefined && {
        texcoords: take(Float32Array, texcoords * 2),
        faceTexcoords: take(Uint32Array, fCount * 3),
      }),
    };
    if (
      mesh.faces.some((v) => v >= vCount) ||
      mesh.faceNormals.some((n) => n >= nCount) ||
      (texcoords !== undefined && mesh.faceTexcoords!.some((t) => t >= texcoords))
    )
      throw fail();
    return mesh;
  });
  const bent = lists[6].map(({ name, bones, bind, vertices, faces, finish }) => {
    const skin = {
      name: name as string,
      bones: bones as number[],
      bind: bind as number[][],
      vertices: take(Float32Array, vertices * 3),
      normals: take(Float32Array, vertices * 3),
      uvs: take(Float32Array, vertices * 2),
      faces: take(Uint32Array, faces * 3),
      influences: take(Uint32Array, vertices * 4),
      weights: take(Float32Array, vertices * 4),
      finish: lists[2][finish] as Stated,
    };
    if (skin.faces.some((v) => v >= vertices) || skin.influences.some((b) => b >= bones.length)) throw fail();
    return skin;
  });
  const images = lists[7].map(({ width, height }) => {
    if (offset + width * height * 4 > bytes.byteLength) throw fail();
    const pixels = new Uint8Array(bytes, offset, width * height * 4);
    offset += width * height * 4;
    return { width: width as number, height: height as number, pixels };
  });
  const drawn = new Map(lists[1] as [number, number][]);
  const stated = new Map((lists[3] as [number, number][]).map(([geom, kind]) => [geom, lists[2][kind] as Stated]));
  if (offset !== bytes.byteLength || drawn.size !== lists[1].length || stated.size !== lists[3].length) throw fail();
  return {
    geoms: drawn,
    meshes: parts,
    finishes: stated,
    covered: new Set(lists[4] as number[]),
    added: lists[5].map(({ name, geom, mesh, finish }) => ({ name, geom, mesh, finish: lists[2][finish] as Stated })),
    skins: bent,
    maps: images,
  };
}
// One vertex and normal per face corner, as the view draws flat-indexed triangles.
function corners(
  points: Float32Array,
  directions: Float32Array,
  indices: Int32Array | Uint32Array,
  normalIds: Int32Array | Uint32Array,
  offset: number,
  count: number,
  firstVertex: number,
  firstNormal: number,
  id: number,
  texture?: { coords: Float32Array; ids: Int32Array | Uint32Array; first: number }
): Surface {
  const vertices = new Float32Array(count * 3),
    normals = new Float32Array(count * 3),
    uvs = texture && new Float32Array(count * 2);
  for (let k = 0; k < count; k++) {
    const p = (firstVertex + indices[offset + k]) * 3;
    const n = (firstNormal + normalIds[offset + k]) * 3;
    for (let axis = 0; axis < 3; axis++) {
      vertices[k * 3 + axis] = points[p + axis];
      normals[k * 3 + axis] = directions[n + axis];
    }
    if (texture && uvs) {
      const t = (texture.first + texture.ids[offset + k]) * 2;
      uvs[k * 2] = texture.coords[t];
      uvs[k * 2 + 1] = texture.coords[t + 1];
    }
  }
  return { id, vertices, normals, ...(uvs && { uvs }) };
}
// A model texture's pixels as RGBA, for a 2D texture of three or four channels.
function readModelTexture(mj: Physics['mj'], m: MjModel, id: number): Texture {
  const width = m.tex_width[id],
    height = m.tex_height[id],
    channels = m.tex_nchannel[id],
    start = m.tex_adr[id],
    data = m.tex_data as Uint8Array;
  if (m.tex_type[id] !== mj.mjtTexture.mjTEXTURE_2D.value || (channels !== 3 && channels !== 4))
    throw new Error('Expected an RGB or RGBA 2D texture');
  const pixels = new Uint8Array(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    for (let c = 0; c < 3; c++) pixels[i * 4 + c] = data[start + i * channels + c];
    pixels[i * 4 + 3] = channels === 4 ? data[start + i * channels + 3] : 255;
  }
  return { id, width, height, pixels };
}
function readTexture(world: Physics, id: number): Texture {
  return readModelTexture(world.mj, world.model, id);
}
// The drawn shapes of the robot, or with `scene` those of the environment and of the objects the model holds. Object
// shapes name their object by its position in the model's objects.
export function readGeometry(world: Physics, visuals?: Visuals, scene = false): Geometry {
  const m = world.model;
  const shapes = [];
  const surfaces = new Map<number, Surface>();
  const textures = new Map<number, Texture>();
  const roles = world.mj.mjtTextureRole.mjNTEXROLE.value,
    rgb = world.mj.mjtTextureRole.mjTEXROLE_RGB.value;
  // The body each actuated joint moves, so a shape can name the nearest joint above it.
  const moved = new Map<number, number>();
  world.spec.joints.forEach((_, slot) => moved.set(m.jnt_bodyid[m.actuator_trnid[2 * slot]], slot));
  const named = [
    ...(visuals?.geoms.keys() ?? []),
    ...(visuals?.added.map((a) => a.geom) ?? []),
    ...(visuals?.skins.flatMap((s) => s.bones) ?? []),
  ];
  if ([...(visuals?.geoms.keys() ?? [])].some((id) => m.geom_type[id] !== 2) || named.some((id) => id >= m.ngeom))
    throw new Error('Workcell visuals do not match the model');
  // The actuated joint nearest above a geom.
  const jointOf = (geom: number) => {
    let body = m.geom_bodyid[geom];
    while (body > 0 && !moved.has(body)) body = m.body_parentid[body];
    return moved.get(body);
  };
  const colorOf = (geom: number, stated?: Stated) =>
    stated?.color?.slice() ?? Array.from((m.geom_rgba as Float32Array).subarray(geom * 4, geom * 4 + 3));
  // The package's maps follow the model's textures.
  const mapOf = (stated?: Stated) => (stated?.normalMap === undefined ? undefined : m.ntex + stated.normalMap);
  const baseOf = (stated?: Stated) => (stated?.map === undefined ? undefined : m.ntex + stated.map);
  const finishOf = ({ roughness, metallic }: Stated): Finish => ({ roughness, metallic });
  for (let id = 0; id < m.ngeom; id++) {
    if (m.geom_group[id] === 3 || m.geom_rgba[id * 4 + 3] === 0 || visuals?.covered.has(id)) continue;
    let body = m.geom_bodyid[id];
    const object = world.objects.findIndex((o) => o.body === body || o.parts.some((p) => p.body === body));
    if ((object >= 0 || world.environmentBodies.includes(body)) !== scene) continue;
    const drawn = visuals?.geoms.get(id);
    const kind = drawn === undefined ? Number(m.geom_type[id]) : 7,
      mesh = drawn === undefined ? Number(m.geom_dataid[id]) : m.nmesh + drawn;
    // The robot package states the finish of each geom its robot draws. Any other geom has the finish of its model
    // material, where that states a roughness and a metallic.
    const stated = visuals?.finishes.get(id);
    // A mesh with texture coordinates and a material whose base colour is a texture is drawn in that texture.
    const material = m.geom_matid[id],
      modelTex = drawn === undefined && kind === 7 && material >= 0 && m.mesh_texcoordadr[mesh] >= 0 ? m.mat_texid[material * roles + rgb] : -1;
    if (modelTex >= 0 && !textures.has(modelTex)) textures.set(modelTex, readTexture(world, modelTex));
    const statedMap = baseOf(stated);
    const texture = statedMap ?? (modelTex >= 0 ? modelTex : -1);
    const finish: Finish | undefined = stated
      ? finishOf(stated)
      : material >= 0 && m.mat_roughness[material] >= 0 && m.mat_metallic[material] >= 0
        ? { roughness: m.mat_roughness[material], metallic: m.mat_metallic[material] }
        : undefined;
    shapes.push({
      id,
      name: world.geomNames[id],
      kind,
      mesh,
      size: Array.from((m.geom_size as Float64Array).subarray(id * 3, id * 3 + 3)),
      color: colorOf(id, stated),
      ...(finish && { finish }),
      joint: jointOf(id),
      ...(object >= 0 && { object }),
      ...(texture >= 0 && { texture }),
      ...(mapOf(stated) !== undefined && { normalMap: mapOf(stated) }),
    });
    if (kind !== 7 || surfaces.has(mesh)) continue;
    if (drawn !== undefined) {
      const v = visuals!.meshes[drawn];
      surfaces.set(
        mesh,
        corners(
          v.vertices,
          v.normals,
          v.faces,
          v.faceNormals,
          0,
          v.faces.length,
          0,
          0,
          mesh,
          v.texcoords && v.faceTexcoords
            ? { coords: v.texcoords, ids: v.faceTexcoords, first: 0 }
            : undefined
        )
      );
      continue;
    }
    surfaces.set(
      mesh,
      corners(
        m.mesh_vert as Float32Array,
        m.mesh_normal as Float32Array,
        m.mesh_face as Int32Array,
        m.mesh_facenormal as Int32Array,
        m.mesh_faceadr[mesh] * 3,
        m.mesh_facenum[mesh] * 3,
        m.mesh_vertadr[mesh],
        m.mesh_normaladr[mesh],
        mesh,
        m.mesh_texcoordadr[mesh] >= 0
          ? {
              coords: m.mesh_texcoord as Float32Array,
              ids: m.mesh_facetexcoord as Int32Array,
              first: m.mesh_texcoordadr[mesh],
            }
          : undefined
      )
    );
  }
  if (scene || !visuals) return { shapes, surfaces: [...surfaces.values()], textures: [...textures.values()] };
  // What the package draws of the robot beyond the model's geoms.
  for (const { name, geom, mesh: slot, finish } of visuals.added) {
    const mesh = m.nmesh + slot;
    shapes.push({
      id: geom,
      name,
      kind: 7,
      mesh,
      size: [0, 0, 0],
      color: colorOf(geom, finish),
      finish: finishOf(finish),
      joint: jointOf(geom),
      ...(mapOf(finish) !== undefined && { normalMap: mapOf(finish) }),
    } satisfies Shape);
    const v = visuals.meshes[slot];
    if (!surfaces.has(mesh))
      surfaces.set(mesh, corners(v.vertices, v.normals, v.faces, v.faceNormals, 0, v.faces.length, 0, 0, mesh));
  }
  const skins = visuals.skins.map(
    ({ finish, bind, ...skin }): Skin => ({
      name: skin.name,
      bones: skin.bones,
      joints: skin.bones.map(jointOf),
      bind: Float64Array.from(bind.flat()),
      // Copies, which a worker may hand to its page.
      vertices: skin.vertices.slice(),
      normals: skin.normals.slice(),
      uvs: skin.uvs.slice(),
      faces: skin.faces.slice(),
      influences: skin.influences.slice(),
      weights: skin.weights.slice(),
      color: colorOf(skin.bones[0], finish),
      finish: finishOf(finish),
      ...(baseOf(finish) !== undefined && { texture: baseOf(finish) }),
      ...(mapOf(finish) !== undefined && { normalMap: mapOf(finish) }),
    })
  );
  // A map of numbers, as a normal map, is read as it is. A base colour map is sRGB color.
  const relief = new Set([...shapes, ...skins].flatMap((s) => (s.normalMap === undefined ? [] : [s.normalMap])));
  const skinColored = new Set(skins.flatMap((s) => (s.texture === undefined ? [] : [s.texture])));
  const shapeColored = new Set(shapes.flatMap((s) => (s.texture !== undefined && s.texture >= m.ntex ? [s.texture] : [])));
  for (const id of new Set([...relief, ...skinColored, ...shapeColored])) {
    const { width, height, pixels } = visuals.maps[id - m.ntex];
    textures.set(id, {
      id,
      width,
      height,
      pixels: pixels.slice(),
      ...(relief.has(id) && { linear: true }),
      ...(shapeColored.has(id) && { clamp: true }),
    });
  }
  return { shapes, surfaces: [...surfaces.values()], textures: [...textures.values()], skins };
}
function geomPoses(data: MjData, ids: number[]) {
  const positions = data.geom_xpos as Float64Array,
    rotations = data.geom_xmat as Float64Array;
  const out = new Float64Array(ids.length * 12);
  ids.forEach((id, i) => {
    out.set(positions.subarray(id * 3, id * 3 + 3), i * 12);
    out.set(rotations.subarray(id * 9, id * 9 + 9), i * 12 + 3);
  });
  return out;
}
export function poses(world: Physics, ids: number[]) {
  const data = world.data;
  const head = new Float64Array(12);
  head.set((data.cam_xpos as Float64Array).subarray(0, 3));
  head.set((data.cam_xmat as Float64Array).subarray(0, 9), 3);
  const bodyObj = world.mj.mjtObj.mjOBJ_BODY.value;
  const xpos = data.xpos as Float64Array,
    xmat = data.xmat as Float64Array;
  const bodyPair = (leftName: string, rightName: string) => {
    const leftId = world.mj.mj_name2id(world.model, bodyObj, leftName);
    const rightId = world.mj.mj_name2id(world.model, bodyObj, rightName);
    if (leftId < 0 || rightId < 0) return undefined;
    const out = new Float64Array(24);
    out.set(xpos.subarray(leftId * 3, leftId * 3 + 3), 0);
    out.set(xmat.subarray(leftId * 9, leftId * 9 + 9), 3);
    out.set(xpos.subarray(rightId * 3, rightId * 3 + 3), 12);
    out.set(xmat.subarray(rightId * 9, rightId * 9 + 9), 15);
    return out;
  };
  // The bodies the calibrated wrist cameras ride, and the forearm link two joints above each, which the wrist views
  // keep clear of.
  const { left, right } = wristCamerasOf(world.spec);
  const wrists = bodyPair(left.body, right.body);
  const forearm = (body: string) => (/link7$/.test(body) ? body.replace(/link7$/, 'link5') : '');
  const armLink5 = bodyPair(forearm(left.body), forearm(right.body));
  return {
    poses: geomPoses(data, ids),
    head,
    ...(wrists && { wrists }),
    ...(armLink5 && { armLink5 }),
  };
}
// Where the listed shapes would sit if every joint were at its command. This forward kinematics uses
// its own state, so presentation never touches the simulated one.
// A scene change replaces the model, and with it this state.
const commandStates = new WeakMap<Physics, { model: Physics['model']; data: MjData }>();
export function releaseCommandState(world: Physics) {
  commandStates.get(world)?.data.delete();
  commandStates.delete(world);
}
export function commandPoses(world: Physics, ids: number[], command: number[]) {
  let state = commandStates.get(world);
  if (state?.model !== world.model) {
    releaseCommandState(world);
    commandStates.set(world, (state = { model: world.model, data: new world.mj.MjData(world.model) }));
  }
  const data = state.data;
  const q = data.qpos as Float64Array;
  world.addresses.forEach((address, slot) => (q[address] = command[slot]));
  world.mj.mj_kinematics(world.model, data);
  return geomPoses(data, ids);
}
// Extracts standalone visual geometry and local geom transforms for a batch of catalog objects so the browser
// can render studio-lit 3D thumbnails without pre-baked image assets.
export function readObjectPreviews(world: Physics, names: string[]): ObjectPreview[] {
  const valid = [...new Set(names)].filter((name) => world.spec.objects.some((o) => o.name === name));
  if (!valid.length) return [];
  const { model: m, data } = world.compilePreview(valid);
  try {
    const mj = world.mj;
    const roles = mj.mjtTextureRole.mjNTEXROLE.value;
    const rgb = mj.mjtTextureRole.mjTEXROLE_RGB.value;
    const bodyObjType = mj.mjtObj.mjOBJ_BODY.value;
    const positions = data.geom_xpos as Float64Array;
    const rotations = data.geom_xmat as Float64Array;
    const bodyPos = data.xpos as Float64Array;

    const previews: ObjectPreview[] = [];
    for (const name of valid) {
      const rootBody = mj.mj_name2id(m, bodyObjType, name);
      if (rootBody <= 0) continue;
      const inSubtree = new Set<number>([rootBody]);
      for (let b = 1; b < m.nbody; b++) {
        let cur = b;
        while (cur > 0) {
          if (cur === rootBody) {
            inSubtree.add(b);
            break;
          }
          cur = m.body_parentid[cur];
        }
      }
      const shapes: Shape[] = [];
      const surfaces = new Map<number, Surface>();
      const textures = new Map<number, Texture>();
      const geomIds: number[] = [];

      for (let id = 0; id < m.ngeom; id++) {
        if (m.geom_group[id] === 3 || m.geom_rgba[id * 4 + 3] === 0) continue;
        if (!inSubtree.has(m.geom_bodyid[id])) continue;
        const kind = Number(m.geom_type[id]);
        const mesh = Number(m.geom_dataid[id]);
        const material = m.geom_matid[id];
        const texture =
          kind === 7 && material >= 0 && m.mesh_texcoordadr[mesh] >= 0 ? m.mat_texid[material * roles + rgb] : -1;
        if (texture >= 0 && !textures.has(texture)) textures.set(texture, readModelTexture(mj, m, texture));
        const finish: Finish | undefined =
          material >= 0 && m.mat_roughness[material] >= 0 && m.mat_metallic[material] >= 0
            ? { roughness: m.mat_roughness[material], metallic: m.mat_metallic[material] }
            : undefined;
        shapes.push({
          id,
          name: `${name}_${id}`,
          kind,
          mesh,
          size: Array.from((m.geom_size as Float64Array).subarray(id * 3, id * 3 + 3)),
          color: Array.from((m.geom_rgba as Float32Array).subarray(id * 4, id * 4 + 3)),
          ...(finish && { finish }),
          ...(texture >= 0 && { texture }),
        });
        geomIds.push(id);
        if (kind !== 7 || surfaces.has(mesh)) continue;
        surfaces.set(
          mesh,
          corners(
            m.mesh_vert as Float32Array,
            m.mesh_normal as Float32Array,
            m.mesh_face as Int32Array,
            m.mesh_facenormal as Int32Array,
            m.mesh_faceadr[mesh] * 3,
            m.mesh_facenum[mesh] * 3,
            m.mesh_vertadr[mesh],
            m.mesh_normaladr[mesh],
            mesh,
            m.mesh_texcoordadr[mesh] >= 0
              ? {
                  coords: m.mesh_texcoord as Float32Array,
                  ids: m.mesh_facetexcoord as Int32Array,
                  first: m.mesh_texcoordadr[mesh],
                }
              : undefined,
          ),
        );
      }

      const rx = bodyPos[rootBody * 3];
      const ry = bodyPos[rootBody * 3 + 1];
      const rz = bodyPos[rootBody * 3 + 2];
      const outPoses = new Float64Array(geomIds.length * 12);
      geomIds.forEach((id, i) => {
        outPoses[i * 12] = positions[id * 3] - rx;
        outPoses[i * 12 + 1] = positions[id * 3 + 1] - ry;
        outPoses[i * 12 + 2] = positions[id * 3 + 2] - rz;
        outPoses.set(rotations.subarray(id * 9, id * 9 + 9), i * 12 + 3);
      });
      previews.push({
        name,
        shapes,
        surfaces: [...surfaces.values()],
        textures: [...textures.values()],
        poses: outPoses,
      });
    }
    return previews;
  } finally {
    data.delete();
    m.delete();
  }
}
