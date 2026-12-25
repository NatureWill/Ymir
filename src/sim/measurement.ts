import type { Joint, Vec3 } from './contract';

// What a physics backend reports to the scorer, the recording and a privileged policy.
export interface ObjectState {
  // Position and w, x, y, z orientation of the object frame.
  pose: number[];
  linearSpeed: number;
  angularSpeed: number;
  table: boolean;
  robot: string[];
  // Declared positions of the other objects in contact.
  touching: number[];
  // An object with moving parts also reports each part's joint position and velocity, in the order of its
  // catalog joints, in radians or meters. Contact with a part is contact with the object, and `robotParts`
  // names the parts the robot touches, `base` for the rest of the object, in name order. `robotOn` gives, for
  // each of those parts, the robot geoms on it, in name order: which hand holds a lever and which pushes a leaf.
  // A playback of another engine's recording does not carry it.
  joints?: number[];
  jointVelocities?: number[];
  robotParts?: string[];
  robotOn?: Record<string, string[]>;
  // How far each cell of an object's seam is severed, in the order of its cells: 0 while it is whole, 1 once it has
  // given way. A cell never heals. An object without a seam has none.
  rupture?: number[];
  // The object's named points in the world, each with its unit axis where the catalog gives one, by name.
  sites?: Record<string, { positionM: Vec3; axis?: Vec3 }>;
  // The least distance from each hand's geoms to the object's colliding geoms, in meters, up to 0.5 m: how far a
  // hand has withdrawn. It is measured when a rule reads it, of the state the measurement was taken in, so a rule
  // reads it while it observes. A playback of a recording does not carry it or the sites.
  handDistanceM?: { left: number; right: number };
}
// One entry per object the task declares, in its order.
export interface Measurement {
  objects: ObjectState[];
}
// A body's position and its translational Jacobian over an arm's joints. Privileged: only the teacher reads it.
export interface FingertipState {
  position: Vec3;
  arm: { joint: Joint; angle: number; jacobian: Vec3 }[];
}
// Bodies of one arm and hand at given joint positions, from the model alone. Privileged: only the teacher
// reads it.
export interface LimbPose {
  positions: Vec3[];
  // The first body's rotation, world from body, row by row.
  rotation: number[];
  // Three translational then three rotational rows for a world point that the first body carries, one
  // column per arm joint. Valid until the next query.
  jacobian(point: Vec3): number[][];
}
