import type { Physics } from '../physics/mujoco';
import type { Vec3 } from '../sim/contract';
import { openEpisode } from './open';
import { instantiate, type Task } from './task';

// What an object may do while the robot holds still before the start is reported: fall or rise, slide, turn, and
// still move when the check ends.
export const startLimits = {
  fellM: 0.003,
  movedM: 0.005,
  turnedRad: 0.087,
  restSpeedMS: 0.01,
  restTurnRadS: 0.1,
};
// The largest value over the seeds, and the first seed that gave it.
export interface Worst {
  value: number;
  seed: number;
}
export interface StartObject {
  name: string;
  // Down is positive: an object posed above where it rests falls, one posed in another is pushed up.
  fellM: Worst;
  movedM: Worst;
  turnedRad: Worst;
  peakSpeedMS: Worst;
  endSpeedMS: Worst;
  endTurnRadS: Worst;
  // The smallest share of the corners of its bounds that the workcell's camera frames at the start. Nothing is
  // drawn: an object behind another counts as framed.
  inView: Worst;
  // The smallest share of nine points of its bounds, the center and the corners drawn six tenths of the way in, that
  // the camera frames with no collision shape of the robot in front.
  inSight: Worst;
  findings: string[];
}
export interface StartCheck {
  task: string;
  seeds: number[];
  ticks: number;
  // How many of the seeds start from a layout no other seed has.
  layouts: number;
  // The seeds whose rule passes while the robot holds still.
  passed: number[];
  objects: StartObject[];
  findings: string[];
}

function rotate([w, x, y, z]: number[], [a, b, c]: Vec3): Vec3 {
  // v + 2 q × (q × v + w v), for the vector part q of a unit quaternion.
  const u: Vec3 = [y * c - z * b + w * a, z * a - x * c + w * b, x * b - y * a + w * c];
  return [a + 2 * (y * u[2] - z * u[1]), b + 2 * (z * u[0] - x * u[2]), c + 2 * (x * u[1] - y * u[0])];
}
// The starts of a task's episodes with the robot holding still for `ticks`: whether each object stays as posed, is
// left alone by the robot and stands in the camera's frame, whether the seeds differ, and whether the rule passes
// with nothing done.
export function checkStart(world: Physics, task: Task, seeds: number[], ticks: number): StartCheck {
  const { camera, objects: catalog } = world.spec,
    tanY = Math.tan((camera.verticalFovDeg * Math.PI) / 360),
    tanX = (tanY * camera.width) / camera.height;
  // A world point in the camera's frame, which looks along its own -z with x to the right.
  const framed = (point: Vec3) => {
    const [x, y, z] = [0, 1, 2].map((axis) =>
      point.reduce((sum, value, i) => sum + (value - camera.positionM[i]) * camera.cameraAxesWorld[i][axis], 0)
    );
    return z < 0 && Math.abs(x) <= -z * tanX && Math.abs(y) <= -z * tanY;
  };
  const names = task.scene.objects.map((o) => o.name),
    worst = () => ({ value: -Infinity, seed: seeds[0] }),
    reports = names.map((name) => ({
      name,
      fell: worst(),
      rose: worst(),
      moved: worst(),
      turned: worst(),
      peak: worst(),
      speed: worst(),
      turning: worst(),
      hidden: worst(),
      covered: worst(),
      touched: false,
    })),
    raise = (entry: Worst, value: number, seed: number) => {
      if (value > entry.value) Object.assign(entry, { value, seed });
    };
  // Whether a robot collision shape stands between the camera and a world point, in the scene the world holds now:
  // the sight line crosses the box around the shape, and for a mesh, the mesh.
  const behindRobot = (point: Vec3) => {
    const { model, data, mj } = world,
      sight = point.map((value, i) => value - camera.positionM[i]),
      length = Math.hypot(...sight),
      along = sight.map((value) => value / length);
    for (let g = 0; g < model.ngeom; g++) {
      if (!world.robotGeom(g) || !between(g)) continue;
      if (model.geom_type[g] !== mj.mjtGeom.mjGEOM_MESH.value) return true;
      const hit = mj.mj_rayMesh(model, data, g, camera.positionM, along, null);
      if (hit >= 0 && hit < length) return true;
    }
    return false;
    function between(g: number) {
      const at = (data.geom_xpos as Float64Array).subarray(3 * g, 3 * g + 3),
        turn = (data.geom_xmat as Float64Array).subarray(9 * g, 9 * g + 9),
        box = (model.geom_aabb as Float64Array).subarray(6 * g, 6 * g + 6);
      // The sight line in the geom's frame, clipped by the three slabs of its box. A box the camera stands in, as
      // that of its own mount, hides nothing.
      let enter = -Infinity,
        leave = 1;
      for (let axis = 0; axis < 3; axis++) {
        let from = -box[axis],
          along = 0;
        for (let i = 0; i < 3; i++) {
          from += (camera.positionM[i] - at[i]) * turn[3 * i + axis];
          along += (point[i] - camera.positionM[i]) * turn[3 * i + axis];
        }
        const half = box[3 + axis];
        if (Math.abs(along) < 1e-12) {
          if (Math.abs(from) > half) return false;
          continue;
        }
        const a = (-half - from) / along,
          b = (half - from) / along;
        enter = Math.max(enter, Math.min(a, b));
        leave = Math.min(leave, Math.max(a, b));
        if (enter > leave) return false;
      }
      return enter > 0;
    }
  };
  const layouts = new Set<string>(),
    passed: number[] = [];
  for (const seed of seeds) {
    const spec = instantiate(task, seed, ticks);
    layouts.add(JSON.stringify(spec.scene.objects.map((o) => [o.positionM, o.yawRad, o.pitchRad, o.rollRad])));
    const run = openEpisode(world, task, seed, { horizonTicks: ticks });
    const start = run.measured.objects.map((o) => [...o.pose]);
    start.forEach((pose, i) => {
      const [low, high] = catalog.find((entry) => entry.name === names[i])!.boundsM;
      const placed = (local: Vec3): Vec3 => {
        const at = rotate(pose.slice(3), local);
        return [pose[0] + at[0], pose[1] + at[1], pose[2] + at[2]];
      };
      const corners = Array.from(
          { length: 8 },
          (_, corner) => [0, 1, 2].map((axis) => ((corner >> axis) & 1 ? high : low)[axis]) as Vec3
        ),
        center = [0, 1, 2].map((axis) => (low[axis] + high[axis]) / 2) as Vec3,
        inner = [
          center,
          ...corners.map((corner) => corner.map((value, axis) => center[axis] + 0.6 * (value - center[axis])) as Vec3),
        ];
      raise(reports[i].hidden, 1 - corners.filter((corner) => framed(placed(corner))).length / 8, seed);
      raise(
        reports[i].covered,
        1 - inner.map(placed).filter((point) => framed(point) && !behindRobot(point)).length / 9,
        seed
      );
    });
    for (let tick = 0; tick < ticks; tick++) {
      run.advance(1);
      run.measured.objects.forEach((o, i) => {
        raise(reports[i].peak, o.linearSpeed, seed);
        if (o.robot.length) reports[i].touched = true;
      });
    }
    if (run.result().success) passed.push(seed);
    run.measured.objects.forEach(({ pose, linearSpeed, angularSpeed }, i) => {
      const from = start[i],
        along = Math.abs(pose[3] * from[3] + pose[4] * from[4] + pose[5] * from[5] + pose[6] * from[6]);
      raise(reports[i].fell, from[2] - pose[2], seed);
      raise(reports[i].rose, pose[2] - from[2], seed);
      raise(reports[i].moved, Math.hypot(pose[0] - from[0], pose[1] - from[1]), seed);
      raise(reports[i].turned, 2 * Math.acos(Math.min(1, along)), seed);
      raise(reports[i].speed, linearSpeed, seed);
      raise(reports[i].turning, angularSpeed, seed);
    });
  }
  const limits = startLimits;
  return {
    task: task.id,
    seeds,
    ticks,
    layouts: layouts.size,
    passed,
    objects: reports.map(({ name, fell, rose, moved, turned, peak, speed, turning, hidden, covered, touched }) => ({
      name,
      fellM: rose.value > fell.value ? { value: -rose.value, seed: rose.seed } : fell,
      movedM: moved,
      turnedRad: turned,
      peakSpeedMS: peak,
      endSpeedMS: speed,
      endTurnRadS: turning,
      inView: { value: 1 - hidden.value, seed: hidden.seed },
      inSight: { value: 1 - covered.value, seed: covered.seed },
      findings: [
        ...(fell.value > limits.fellM ? ['falls_at_start'] : []),
        ...(rose.value > limits.fellM ? ['rises_at_start'] : []),
        ...(moved.value > limits.movedM ? ['moves_at_start'] : []),
        ...(turned.value > limits.turnedRad ? ['turns_at_start'] : []),
        ...(speed.value > limits.restSpeedMS || turning.value > limits.restTurnRadS ? ['not_at_rest'] : []),
        ...(touched ? ['touched_by_robot'] : []),
        ...(hidden.value === 1 ? ['out_of_view'] : hidden.value > 0 ? ['partly_out_of_view'] : []),
        ...(hidden.value < 1 && covered.value > 0.5 ? ['hidden_by_robot'] : []),
      ],
    })),
    findings: [
      ...(layouts.size < seeds.length ? ['seeds_alike'] : []),
      ...(passed.length ? ['passes_without_robot'] : []),
    ],
  };
}
