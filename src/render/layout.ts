import type { Geometry, Skin } from './geometry';

// What a renderer outside the workbench draws from: one scene's geometry, where a frame keeps the pose of each part
// of it, the cameras, and the look of its surfaces. Any renderer reads this form, whatever it draws with, so the
// workbench's view, an offline renderer and a policy renderer show one scene.
export const renderSceneFormat = 'ymir-render-scene@3';

// How a frame's poses are laid out. A frame holds twelve numbers per row, a position and a row-major rotation:
// first the rigid shapes in the geometry's order, then the bones of each skin, skin by skin.
export interface RenderLayout {
  // The model's geom of each row, in row order.
  geoms: number[];
  // The number of rows of rigid shapes, which come first.
  rigid: number;
  // Each skin with the row of its first bone and the number of its bones.
  skins: { name: string; row: number; bones: number }[];
}
// The rows of a geometry's frames: its shapes, then the bones of its skins.
export function rigidLayout({ shapes, skins = [] }: Pick<Geometry, 'shapes' | 'skins'>): RenderLayout {
  const geoms = shapes.map((shape) => shape.id);
  const rigid = geoms.length;
  const rows = skins.map((skin: Skin) => {
    const row = geoms.length;
    geoms.push(...skin.bones);
    return { name: skin.name, row, bones: skin.bones.length };
  });
  return { geoms, rigid, skins: rows };
}

// A pinhole camera of a scene. A fixed camera states its pose, and one that rides the robot the row of the frame
// that carries it, with its pose in that row's frame.
export interface RenderCamera {
  name: string;
  width: number;
  height: number;
  verticalFovDeg: number;
  // A row-major 4 × 4 transform from the camera's frame, +X right, +Y up and the view along -Z, to the world's or
  // to the frame of the row it rides.
  pose: number[];
  row?: number;
}
// One image map of a look, as a path a look resolver gives or the bytes of the file.
export type LookMap = string | Uint8Array;
// How one surface of a scene is finished beyond its shape's own color: its maps, how many times they repeat across
// it, and the finish where no map states it.
export interface LookSurface {
  color?: LookMap;
  roughness?: LookMap;
  normal?: LookMap;
  repeat?: [number, number];
  roughnessFactor?: number;
  metallicFactor?: number;
}
// A named look: the finish of the scene's surfaces by the name of their shape, as `table_top`. A renderer may add
// what only it understands under `renderer`, keyed by its own id.
export interface Look {
  id: string;
  surfaces: Record<string, LookSurface>;
  renderer?: Record<string, unknown>;
}
// One scene as a renderer receives it.
export interface RenderScene {
  format: typeof renderSceneFormat;
  // The package and the station the scene's robot is of.
  packageSha256: string;
  station: string;
  geometry: Geometry;
  layout: RenderLayout;
  cameras: RenderCamera[];
  // The top of the work surface, and the scene's objects by name in the order of Shape.object.
  tableTopM: number;
  objects: string[];
  look?: Look;
}
// One frame of a scene: its tick and the poses of the layout's rows.
export interface RenderFrame {
  tick: number;
  poses: Float64Array;
}
// What an offline renderer draws: a scene and its frames in tick order.
export interface RenderSource {
  scene: RenderScene;
  physicsHz: number;
  frames: RenderFrame[];
}
