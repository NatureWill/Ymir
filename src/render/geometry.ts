export interface Shape {
  id: number;
  name: string;
  kind: number;
  mesh: number;
  size: number[];
  // The shape's color as sRGB, each channel from 0 to 1.
  color: number[];
  // How the surface is finished, where the robot package or the model's material states it. Every renderer draws a
  // stated finish as it is, and a shape without one by the renderer's default.
  finish?: Finish;
  // The actuated joint nearest above this shape, as an index into the workcell's joints.
  joint?: number;
  // The object this shape belongs to, as an index into the scene's objects, its moving parts included.
  object?: number;
  // The base colour texture the shape is drawn in, by its id in the geometry's textures. Its color is then white.
  texture?: number;
  // The tangent-space normal map that gives the surface its small relief, by its id in the geometry's textures.
  normalMap?: number;
}
export interface Finish {
  roughness: number;
  metallic: number;
}
export interface Surface {
  id: number;
  vertices: Float32Array<ArrayBuffer>;
  normals: Float32Array<ArrayBuffer>;
  // One texture coordinate per vertex, with the origin at the image's first row, for a mesh that has them.
  uvs?: Float32Array<ArrayBuffer>;
}
// A texture as RGBA rows, first row first.
export interface Texture {
  id: number;
  width: number;
  height: number;
  pixels: Uint8Array<ArrayBuffer>;
  // Set for an image of numbers, such as a normal map, which is read as it is. Any other image is sRGB color.
  linear?: boolean;
  // Set when edge pixels should extend outside [0, 1] instead of tiling, as for a decal or wordmark.
  clamp?: boolean;
}
// A mesh of the robot that bends with its links, such as a glove. A frame gives the pose of each bone, and the mesh
// follows them by dual-quaternion skinning: see deform in ./skin.
export interface Skin {
  name: string;
  // The geoms whose poses move the skin, by geom id, and the actuated joint nearest above each, where there is one.
  bones: number[];
  joints: (number | undefined)[];
  // Twelve values per bone, a position and a row-major rotation: where a bind vertex is in the bone's frame.
  bind: Float64Array<ArrayBuffer>;
  // The mesh at the bind pose, with one normal and one texture coordinate per vertex, and three vertices per face.
  vertices: Float32Array<ArrayBuffer>;
  normals: Float32Array<ArrayBuffer>;
  uvs: Float32Array<ArrayBuffer>;
  faces: Uint32Array<ArrayBuffer>;
  // Four bones per vertex, each by its position in `bones`, and the weight of each. A vertex's weights sum to one.
  influences: Uint32Array<ArrayBuffer>;
  weights: Float32Array<ArrayBuffer>;
  // As a shape states them.
  color: number[];
  finish?: Finish;
  normalMap?: number;
}
export interface Geometry {
  shapes: Shape[];
  surfaces: Surface[];
  textures: Texture[];
  // The robot's skins. A frame holds the poses of their bones after those of the shapes.
  skins?: Skin[];
}
