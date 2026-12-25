import { expect, test } from 'bun:test';
import { startPose } from '../src/physics/backend';

test('a start pose rolls about x, pitches about y, then yaws', () => {
  const [roll, pitch, yaw] = [0.3, 0.5, 0.7],
    [, , , w, x, y, z] = startPose({ positionM: [0, 0, 0], yawRad: yaw, pitchRad: pitch, rollRad: roll });
  // The object's x axis after the three turns, by the quaternion and by the turns one after another.
  const byQuaternion = [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
    pitched = [Math.cos(pitch), 0, -Math.sin(pitch)],
    byTurns = [pitched[0] * Math.cos(yaw), pitched[0] * Math.sin(yaw), pitched[2]];
  byQuaternion.forEach((value, i) => expect(value).toBeCloseTo(byTurns[i], 12));
  // Its z axis also carries the roll.
  const up = [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)],
    rolled = [0, -Math.sin(roll), Math.cos(roll)],
    leaned = [rolled[2] * Math.sin(pitch), rolled[1], rolled[2] * Math.cos(pitch)];
  expect(up[2]).toBeCloseTo(leaned[2], 12);
  expect(up[0]).toBeCloseTo(leaned[0] * Math.cos(yaw) - leaned[1] * Math.sin(yaw), 12);
  // Without a pitch the pose is the one it was.
  expect(startPose({ positionM: [0, 0, 0], yawRad: yaw, rollRad: roll })).toEqual([
    ...[0, 0, 0],
    ...[Math.cos(yaw / 2) * Math.cos(roll / 2), Math.cos(yaw / 2) * Math.sin(roll / 2)],
    ...[Math.sin(yaw / 2) * Math.sin(roll / 2), Math.sin(yaw / 2) * Math.cos(roll / 2)],
  ]);
});
