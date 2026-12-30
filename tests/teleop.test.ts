import { afterAll, beforeAll, describe, expect, test } from 'bun:test';
import { mkdtemp, rm } from 'node:fs/promises';
import { join } from 'node:path';
import { agentAction } from '../src/agent/teleop-action';
import { localManifest, localPhysics, root } from '../src/host/local';
import { readTrace } from '../src/policy/remote-policy/recording';
import { policies, type Workcell } from '../src/sim/contract';
import { compareRecording, readRecording } from '../src/sim/recording';
import { openEpisode, replayEpisode } from '../src/task/open';
import { resolveTask, seedsOf } from '../src/task/task';
import {
  gripModes,
  readTeleopAction,
  readTeleopProgram,
  TeleopController,
  type TeleopProgram,
} from '../src/task/teleop';
import type { Physics } from '../src/physics/mujoco';

let spec: Workcell;
let world: Physics;

beforeAll(async () => {
  spec = await localManifest();
  world = await localPhysics(spec);
});

afterAll(() => {
  world?.close();
});

describe('Teleop validation', () => {
  test('a shared tool profile applies to home and cannot block a stop', () => {
    const convert = (action: string, profile: string) =>
      agentAction('stop_or_home', { side: 'both', action, profile }, () => undefined).action;
    expect(convert('stop', 'slow')).toEqual({ type: 'stop', side: 'both' });
    expect(convert('home', 'slow')).toEqual({ type: 'home', side: 'both', profile: 'slow' });
    expect(() => convert('stop', 'typo')).toThrow();
    expect(() => readTeleopAction({ type: 'stop', side: 'both', profile: 'slow' })).toThrow();
  });

  test('rejects unknown fields instead of executing part of an action', () => {
    expect(() => readTeleopAction({ type: 'nudge', side: 'left', deltaM: [0, 0, 0.05], timoutS: 1 })).toThrow();
  });

  test('validates atomic teleop actions and programs at the boundary', () => {
    expect(
      readTeleopAction({ type: 'move', side: 'left', center: [0.5, 0.15, 0.6], motion: 'arc', speed: 1.2 }),
    ).toEqual({ type: 'move', side: 'left', center: [0.5, 0.15, 0.6], motion: 'arc', speed: 1.2 });
    expect(readTeleopAction({ type: 'grip', side: 'both', mode: 'clasp', closure: 0.8, force: 'firm' })).toEqual({
      type: 'grip',
      side: 'both',
      mode: 'clasp',
      closure: 0.8,
      force: 'firm',
    });
    expect(readTeleopAction({ type: 'orient', side: 'left', approach: 'upright', yawDeg: 30 })).toEqual({
      type: 'orient',
      side: 'left',
      approach: 'upright',
      yawDeg: 30,
    });
    expect(() => readTeleopAction({ type: 'move', side: 'both', center: [0.5, 0, 0.6] })).toThrow();
    expect(() => readTeleopAction({ type: 'move', side: 'left', center: [0.5, NaN, 0.6] })).toThrow();
    expect(() => readTeleopAction({ type: 'grip', side: 'left', closure: 1.5 })).toThrow();
    expect(() => readTeleopAction({ type: 'grip', side: 'left', mode: 'invalid' })).toThrow();
    expect(() =>
      readTeleopProgram({
        format: 'ymir-jog@1',
        steps: [
          { tick: 100, action: { type: 'home', side: 'left' } },
          { tick: 50, action: { type: 'home', side: 'right' } },
        ],
      }),
    ).toThrow();
  });
});

describe('Atomic teleoperation composition', () => {
  test('composes point + hover + lower + nudge to complete push-block', async () => {
    const task = resolveTask(await Bun.file(join(root, 'examples/push.json')).json(), spec);
    const episode = openEpisode(world, task, seedsOf(task)[0], {
      policy: policies.teleop,
      unlimited: true,
      capture: true,
    });
    const controller = episode.controller as TeleopController;
    // Wait briefly for the block to settle on the table.
    episode.advance(120);
    const [bx, by, bz] = episode.measured.objects[0].pose;

    // 1. Switch left hand to pointing fingertip and hover behind the block (+Y side).
    controller.apply({ type: 'grip', side: 'left', mode: 'point', closure: 0 });
    controller.apply({ type: 'move', side: 'left', center: [bx, by + 0.06, bz + 0.08], motion: 'arc' });
    episode.advance(900);

    // 2. Lower straight down behind the block face.
    controller.apply({ type: 'nudge', side: 'left', deltaM: [0, 0, -0.075] });
    episode.advance(450);

    // 3. Push sideways (-Y) across the table in direct mode.
    controller.apply({ type: 'nudge', side: 'left', deltaM: [0, -0.14, 0] });
    episode.advance(720);

    // 4. Lift clear and return home, let the block settle.
    controller.apply({ type: 'nudge', side: 'left', deltaM: [0, 0, 0.08] });
    episode.advance(300);
    controller.apply({ type: 'home', side: 'left' });
    episode.advance(900);

    expect(episode.done).toBe(false);
    const result = episode.result();
    expect(result.travelM).toBeGreaterThan(0.05);
    expect(result.success).toBe(true);

    // Verify non-destructive snapshot exports a valid recording that replays bit-for-bit.
    const rec = episode.snapshot();
    expect(episode.done).toBe(false);
    const checked = readRecording(JSON.parse(JSON.stringify(rec)), spec, readTrace);
    const replay = replayEpisode(world, checked);
    replay.advance(checked.spec.horizonTicks);
    const cmp = compareRecording(checked, replay.recording());
    expect(cmp.matches).toBe(true);
  });

  test('composes pinch + hover + descend + adaptive grasp + lift on stack block', async () => {
    const task = resolveTask(await Bun.file(join(root, 'examples/stack.json')).json(), spec);
    const episode = openEpisode(world, task, seedsOf(task)[0], {
      policy: policies.teleop,
      unlimited: true,
    });
    const controller = episode.controller as TeleopController;
    episode.advance(120);
    // Pick the block on the left side (+Y) or whichever block has larger Y.
    const idx = episode.measured.objects[0].pose[1] >= episode.measured.objects[1].pose[1] ? 0 : 1;
    const [bx, by, bz] = episode.measured.objects[idx].pose;

    // 1. Open pinch and hover 6 cm above block.
    controller.apply({ type: 'grip', side: 'left', mode: 'pinch', closure: 0 });
    controller.apply({ type: 'move', side: 'left', center: [bx, by, bz + 0.06], motion: 'arc' });
    episode.advance(900);
    expect(controller.state().left.reachable).toBe(true);

    // 2. Lower onto block and close fingers (contact-adaptive opposed squeeze).
    controller.apply({ type: 'nudge', side: 'left', deltaM: [0, 0, -0.065] });
    episode.advance(450);
    controller.apply({ type: 'grip', side: 'left', closure: 1, force: 'med' });
    episode.advance(600);
    const graspState = controller.state().left;
    expect(graspState.contact).toBe(true);
    expect(graspState.held).toBe(true);
    expect(graspState.digitsContact[0]).toBe(true);

    // 3. Lift 12 cm straight up and verify the block stays held off the table.
    controller.apply({ type: 'nudge', side: 'left', deltaM: [0, 0, 0.12] });
    episode.advance(600);
    const lifted = episode.measured.objects[idx];
    expect(lifted.table).toBe(false);
    expect(lifted.pose[2]).toBeGreaterThan(bz + 0.07);
  });

  test('supports all grip modes, 3-axis wrist orientation, and bimanual sync nudges', async () => {
    const task = resolveTask(await Bun.file(join(root, 'examples/push.json')).json(), spec);
    const episode = openEpisode(world, task, seedsOf(task)[0], {
      policy: policies.teleop,
      unlimited: true,
    });
    const controller = episode.controller as TeleopController;

    // Position both hands symmetrically over the workspace.
    controller.apply({ type: 'move', side: 'left', center: [0.46, 0.18, 0.64], motion: 'arc' });
    controller.apply({ type: 'move', side: 'right', center: [0.46, -0.18, 0.64], motion: 'arc' });
    episode.advance(900);

    // Test every grip mode keeps working frame clean and reachable.
    for (const mode of gripModes) {
      controller.apply({ type: 'grip', side: 'both', mode, closure: 0.6 });
      episode.advance(180);
      const st = controller.state();
      expect(st.left.mode).toBe(mode);
      expect(st.right.mode).toBe(mode);
    }

    // Test bimanual sync nudge + pour roll orientation.
    controller.apply({ type: 'grip', side: 'both', mode: 'clasp', closure: 0 });
    controller.apply({ type: 'move', side: 'left', center: [0.48, 0.16, 0.66], motion: 'direct' });
    controller.apply({ type: 'move', side: 'right', center: [0.48, -0.16, 0.66], motion: 'direct' });
    episode.advance(450);

    const before = controller.state();
    controller.apply({ type: 'nudge', side: 'both', deltaM: [0, 0, 0.05], coupled: true });
    controller.apply({ type: 'orient', side: 'left', yawDeg: 25, pitchDeg: 10, rollDeg: -50 });
    episode.advance(600);

    const after = controller.state();
    expect(after.left.actual[2]).toBeGreaterThan(before.left.actual[2] + 0.035);
    expect(after.right.actual[2]).toBeGreaterThan(before.right.actual[2] + 0.035);
    expect(after.left.reachable).toBe(true);
    expect(after.left.yawDeg).toBe(25);
    expect(after.left.pitchDeg).toBe(10);
    expect(after.left.rollDeg).toBe(-50);
  });

  test('enforces reachability auto-pause, stall guard, contact stop, speed profiles, frames, pivot, and release lift', async () => {
    const task = resolveTask(await Bun.file(join(root, 'examples/stack.json')).json(), spec);
    const episode = openEpisode(world, task, seedsOf(task)[0], {
      policy: policies.teleop,
      unlimited: true,
    });
    const controller = episode.controller as TeleopController;
    episode.advance(120);

    // 1. Reachability auto-pause on out-of-reach target, then clean inward recovery.
    controller.apply({ type: 'move', side: 'left', center: [0.5, 0.16, 0.68], motion: 'arc', profile: 'fast' });
    episode.advance(420);
    expect(controller.state().left.stopReason).toBe('reached');

    controller.apply({ type: 'move', side: 'left', center: [1.05, 0.72, 0.65], motion: 'direct', profile: 'fast' });
    episode.advance(1200);
    const limited = controller.state().left;
    expect(limited.stopReason).toBe('unreachable');
    expect(limited.reachable).toBe(false);
    expect(limited.moving).toBe(false);
    expect(limited.stopDetail).toBeTruthy();

    controller.apply({ type: 'move', side: 'left', center: [0.5, 0.16, 0.68], motion: 'direct', profile: 'normal' });
    episode.advance(1200);
    expect(controller.state().left.reachable).toBe(true);
    expect(controller.state().left.stopReason).toBe('reached');

    // 2. Speed profile difference: creep moves much more gently than fast over the same window.
    const creepStart = controller.state().left.actual[1];
    controller.apply({ type: 'nudge', side: 'left', deltaM: [0, 0.08, 0], profile: 'creep' });
    episode.advance(300); // 0.5 s at creep (~0.032 m/s) -> ~1.5 cm
    const creepMoved = Math.abs(controller.state().left.actual[1] - creepStart);
    expect(creepMoved).toBeGreaterThan(0.004);
    expect(creepMoved).toBeLessThan(0.035);
    controller.apply({ type: 'stop', side: 'left' });
    episode.advance(60);
    expect(controller.state().left.stopReason).toBe('stopped');

    // 3. Camera-frame nudge (+X forward along Head camera ray goes +worldX and -worldZ).
    const beforeCam = controller.state().left.actual;
    controller.apply({ type: 'nudge', side: 'left', deltaM: [0.06, 0, 0], frame: 'camera', profile: 'normal' });
    episode.advance(420);
    const afterCam = controller.state().left.actual;
    expect(afterCam[0]).toBeGreaterThan(beforeCam[0] + 0.025);
    expect(afterCam[2]).toBeLessThan(beforeCam[2] - 0.025);

    // 4. Hand-frame nudge + pivot rotation shifts goalCenter to hold the offset pivot steady.
    controller.apply({ type: 'move', side: 'left', center: [0.48, 0.16, 0.68], motion: 'direct', profile: 'fast' });
    episode.advance(420);
    const prePivot = controller.state().left;
    controller.apply({ type: 'orient', side: 'left', rollDeg: -35, pivotOffsetM: 0.045, profile: 'slow' });
    episode.advance(420);
    const postPivot = controller.state().left;
    expect(postPivot.reachable).toBe(true);
    expect(postPivot.rollDeg).toBe(-35);
    expect(Math.hypot(postPivot.target[0] - prePivot.target[0], postPivot.target[1] - prePivot.target[1], postPivot.target[2] - prePivot.target[2])).toBeGreaterThan(0.005);

    // 5. Guarded contact stop (`until: 'contact'`) halts right on top of the block when probing down with point.
    const idx = episode.measured.objects[0].pose[1] >= episode.measured.objects[1].pose[1] ? 0 : 1;
    const [bx, by, bz] = episode.measured.objects[idx].pose;
    controller.apply({ type: 'orient', side: 'left', yawDeg: 0, pitchDeg: 0, rollDeg: 0, profile: 'fast' });
    controller.apply({ type: 'grip', side: 'left', mode: 'point', closure: 0 });
    controller.apply({ type: 'move', side: 'left', center: [bx, by, bz + 0.09], motion: 'arc', profile: 'fast' });
    episode.advance(600);
    controller.apply({
      type: 'nudge',
      side: 'left',
      deltaM: [0, 0, -0.11],
      profile: 'slow',
      until: 'contact',
    });
    episode.advance(900);
    const contactState = controller.state().left;
    expect(contactState.stopReason).toBe('contact');
    expect(contactState.moving).toBe(false);
    expect(contactState.actual[2]).toBeGreaterThan(bz);

    // 6. Grasp with pinch, then release with retractM -> opens clear of block and automatically lifts up.
    controller.apply({ type: 'grip', side: 'left', mode: 'pinch', closure: 0 });
    controller.apply({ type: 'move', side: 'left', center: [bx, by, bz + 0.005], motion: 'direct', profile: 'normal' });
    episode.advance(360);
    controller.apply({ type: 'grip', side: 'left', mode: 'pinch', closure: 1, force: 'med' });
    episode.advance(480);
    const preReleaseZ = controller.state().left.actual[2];
    controller.apply({ type: 'grip', side: 'left', closure: 0, retractM: 0.06 });
    episode.advance(900);
    expect(controller.state().left.actual[2]).toBeGreaterThan(preReleaseZ + 0.04);

    // 7. Body / self-collision guard stops before penetrating chest/torso and recovers cleanly when moving away.
    controller.apply({ type: 'orient', side: 'left', approach: 'side', profile: 'fast' });
    controller.apply({ type: 'move', side: 'left', center: [0.38, 0.12, 0.72], motion: 'direct', profile: 'fast' });
    episode.advance(600);
    expect(controller.state().left.stopReason).toBe('reached');

    controller.apply({ type: 'move', side: 'left', center: [0.12, 0.04, 0.72], motion: 'direct', profile: 'normal' });
    episode.advance(900);
    const bodyStop = controller.state().left;
    expect(bodyStop.stopReason).toBe('collision');
    expect(bodyStop.moving).toBe(false);
    expect(bodyStop.stopDetail).toContain('torso');
    expect(bodyStop.actual[0]).toBeGreaterThan(0.2);

    // Pulling back forward clears the collision guard and reaches cleanly.
    controller.apply({ type: 'move', side: 'left', center: [0.46, 0.16, 0.72], motion: 'direct', profile: 'fast' });
    episode.advance(600);
    expect(controller.state().left.stopReason).toBe('reached');
    expect(controller.state().left.reachable).toBe(true);

    // 8. Arm-to-arm self-collision guard stops left wrist/forearm before passing through right forearm,
    // and moving left hand far right (-Y) to the torso boundary recovers cleanly without deadlocking.
    controller.apply({ type: 'orient', side: 'both', approach: 'top', profile: 'fast' });
    controller.apply({ type: 'move', side: 'left', center: [0.54, 0.2, 0.66], motion: 'direct', profile: 'fast' });
    controller.apply({ type: 'move', side: 'right', center: [0.54, 0.02, 0.66], motion: 'direct', profile: 'fast' });
    episode.advance(600);
    controller.apply({ type: 'move', side: 'left', center: [0.54, -0.06, 0.66], motion: 'direct', profile: 'normal' });
    episode.advance(900);
    const armStop = controller.state().left;
    expect(armStop.stopReason).toBe('collision');
    expect(armStop.stopDetail).toContain('other');

    // Move right arm clear, push left arm far right (-Y) in arc mode past cross-body limit, then recover with +Y nudge + arc.
    controller.apply({ type: 'move', side: 'right', center: [0.5, -0.22, 0.66], motion: 'direct', profile: 'fast' });
    controller.apply({ type: 'move', side: 'left', center: [0.5, -0.35, 0.62], motion: 'arc', profile: 'normal' });
    episode.advance(1050);
    expect(['collision', 'unreachable']).toContain(controller.state().left.stopReason);
    controller.apply({ type: 'nudge', side: 'left', deltaM: [0, 0.015, 0], profile: 'normal' });
    episode.advance(300);
    expect(controller.state().left.stopReason).toBe('reached');
    controller.apply({ type: 'move', side: 'left', center: [0.5, 0.16, 0.66], motion: 'arc', profile: 'normal' });
    episode.advance(900);
    expect(controller.state().left.stopReason).toBe('reached');
    expect(controller.state().left.actual[1]).toBeGreaterThan(0.14);
  });

  test('never deadlocks in extreme poses, folded dual-arm chest stacks, tangential slides, or 30 Hz drags', async () => {
    const task = resolveTask(await Bun.file(join(root, 'examples/stack.json')).json(), spec);
    const fresh = () => {
      const ep = openEpisode(world, task, seedsOf(task)[0], { policy: policies.teleop, unlimited: true });
      ep.advance(60);
      return { ep, c: ep.controller as TeleopController };
    };

    // 1. Folded dual-arm chest stack (R high near chest, L directly below R near chest): both escape cleanly.
    for (const approach of ['top', 'upright', 'side'] as const) {
      const { ep, c } = fresh();
      c.apply({ type: 'orient', side: 'both', approach, profile: 'fast' });
      c.apply({ type: 'move', side: 'right', center: [0.22, -0.04, 0.86], motion: 'direct', profile: 'fast' });
      c.apply({ type: 'move', side: 'left', center: [0.24, -0.05, 0.66], motion: 'direct', profile: 'fast' });
      ep.advance(900);

      const lx0 = c.state().left.actual[0];
      c.apply({ type: 'nudge', side: 'left', deltaM: [0.02, 0, 0], profile: 'normal' });
      ep.advance(300);
      expect(c.state().left.stopReason).toBe('reached');
      expect(c.state().left.actual[0]).toBeGreaterThan(lx0 + 0.01);

      const rx0 = c.state().right.actual[0];
      c.apply({ type: 'nudge', side: 'right', deltaM: [0.02, 0, 0], profile: 'normal' });
      ep.advance(300);
      expect(c.state().right.stopReason).toBe('reached');
      expect(c.state().right.actual[0]).toBeGreaterThan(rx0 + 0.01);

      const targetZ = approach === 'side' ? 0.68 : 0.58;
      c.apply({ type: 'move', side: 'left', center: [0.5, 0.14, targetZ], motion: 'arc', profile: 'normal' });
      c.apply({ type: 'move', side: 'right', center: [0.5, -0.14, targetZ], motion: 'arc', profile: 'normal' });
      ep.advance(1200);
      expect(c.state().left.stopReason).toBe('reached');
      expect(c.state().left.reachable).toBe(true);
      expect(c.state().right.stopReason).toBe('reached');
      expect(c.state().right.reachable).toBe(true);
    }

    // 2. Tangential sliding along torso: diagonal inward + upward nudge slides up cleanly without penetrating chest.
    {
      const { ep, c } = fresh();
      c.apply({ type: 'move', side: 'left', center: [0.12, 0.06, 0.68], approach: 'side', motion: 'direct', profile: 'fast' });
      ep.advance(900);
      const s0 = c.state().left;
      expect(s0.stopReason).toBe('collision');
      c.apply({ type: 'nudge', side: 'left', deltaM: [-0.04, 0, 0.1], profile: 'normal' });
      ep.advance(900);
      const s1 = c.state().left;
      expect(s1.actual[2]).toBeGreaterThan(s0.actual[2] + 0.05);
      expect(s1.stopReason).toBe('collision');
    }

    // 3. Mutual two-arm collision + simultaneous separation.
    {
      const { ep, c } = fresh();
      c.apply({ type: 'move', side: 'left', center: [0.38, -0.05, 0.7], motion: 'direct', profile: 'fast' });
      c.apply({ type: 'move', side: 'right', center: [0.38, 0.05, 0.7], motion: 'direct', profile: 'fast' });
      ep.advance(900);
      c.apply({ type: 'nudge', side: 'left', deltaM: [0, 0.08, 0], profile: 'normal' });
      c.apply({ type: 'nudge', side: 'right', deltaM: [0, -0.08, 0], profile: 'normal' });
      ep.advance(600);
      expect(c.state().left.stopReason).toBe('reached');
      expect(c.state().right.stopReason).toBe('reached');
    }

    // 4. Extreme corners (head, chest, cross-over, max reach, extreme wrist roll) escape via nudge, arc, and joint-space home.
    const corners: {
      side: 'left' | 'right';
      target: [number, number, number];
      approach: 'top' | 'upright' | 'side';
      rollDeg?: number;
      pitchDeg?: number;
      escape: [number, number, number];
    }[] = [
      { side: 'left', target: [0.12, 0.0, 1.15], approach: 'upright', escape: [0.03, 0, 0] },
      { side: 'right', target: [0.18, -0.06, 0.92], approach: 'top', escape: [0.025, 0, -0.02] },
      { side: 'left', target: [0.3, -0.45, 0.68], approach: 'top', escape: [0, 0.025, 0] },
      { side: 'right', target: [1.05, -0.15, 0.72], approach: 'top', escape: [-0.03, 0, 0] },
      { side: 'left', target: [0.22, 0.04, 0.76], approach: 'top', rollDeg: 135, pitchDeg: 60, escape: [0.03, 0.02, 0] },
    ];
    for (const tc of corners) {
      const { ep, c } = fresh();
      c.apply({
        type: 'move',
        side: tc.side,
        center: tc.target,
        approach: tc.approach,
        rollDeg: tc.rollDeg,
        pitchDeg: tc.pitchDeg,
        motion: 'direct',
        profile: 'fast',
      });
      ep.advance(1100);
      const before = c.state()[tc.side].actual;
      c.apply({ type: 'nudge', side: tc.side, deltaM: tc.escape, profile: 'normal' });
      ep.advance(450);
      const afterNudge = c.state()[tc.side];
      expect(afterNudge.stopReason).toBe('reached');
      expect(
        Math.hypot(afterNudge.actual[0] - before[0], afterNudge.actual[1] - before[1], afterNudge.actual[2] - before[2]),
      ).toBeGreaterThan(0.01);

      const safeY = tc.side === 'left' ? 0.16 : -0.16;
      c.apply({
        type: 'move',
        side: tc.side,
        center: [0.5, safeY, 0.64],
        approach: 'top',
        yawDeg: 0,
        pitchDeg: 0,
        rollDeg: 0,
        motion: 'arc',
        profile: 'normal',
      });
      ep.advance(1200);
      expect(c.state()[tc.side].stopReason).toBe('reached');
      expect(c.state()[tc.side].reachable).toBe(true);

      // Joint-space home unwinds cleanly from extreme poses.
      c.apply({
        type: 'move',
        side: tc.side,
        center: tc.target,
        approach: tc.approach,
        rollDeg: tc.rollDeg,
        pitchDeg: tc.pitchDeg,
        motion: 'direct',
        profile: 'fast',
      });
      ep.advance(900);
      c.apply({ type: 'home', side: tc.side, profile: 'fast' });
      ep.advance(1200);
      expect(c.state()[tc.side].stopReason).toBe('reached');
      expect(c.state()[tc.side].active).toBe(false);
    }

    // 5. Continuous 30 Hz drag sweep across chest, head, cross-over, max reach, and back to table.
    {
      const { ep, c } = fresh();
      c.apply({ type: 'move', side: 'right', center: [0.45, -0.15, 0.68], motion: 'direct', profile: 'fast' });
      ep.advance(400);
      const waypoints: [number, number, number][] = [
        [0.12, -0.04, 0.78],
        [0.12, -0.02, 1.1],
        [0.35, 0.35, 0.72],
        [1.05, -0.6, 0.7],
        [0.48, -0.16, 0.64],
      ];
      for (const wp of waypoints) {
        const start = c.state().right.actual;
        for (let k = 1; k <= 15; k++) {
          const t = k / 15;
          c.apply({
            type: 'move',
            side: 'right',
            center: [start[0] + (wp[0] - start[0]) * t, start[1] + (wp[1] - start[1]) * t, start[2] + (wp[2] - start[2]) * t],
            motion: 'direct',
            profile: 'fast',
          });
          ep.advance(20);
        }
        ep.advance(200);
      }
      ep.advance(600);
      const end = c.state().right;
      expect(end.stopReason).toBe('reached');
      expect(end.reachable).toBe(true);
      expect(Math.hypot(end.actual[0] - 0.48, end.actual[1] + 0.16, end.actual[2] - 0.64)).toBeLessThan(0.015);
    }
  });

  test('runs scripted ymir-jog@1 program through CLI and replays recording', async () => {
    const tmp = await mkdtemp(join(root, 'artifacts', 'teleop-cli-'));
    try {
      const programPath = join(tmp, 'push.teleop.json');
      const recPath = join(tmp, 'push.rec.json');
      const program: TeleopProgram = {
        format: 'ymir-jog@1',
        steps: [
          { tick: 60, action: { type: 'grip', side: 'left', mode: 'point', closure: 0 } },
          { tick: 60, action: { type: 'move', side: 'left', center: [0.55, 0.23, 0.6], motion: 'arc' } },
          { tick: 900, action: { type: 'nudge', side: 'left', deltaM: [0, 0, -0.075] } },
          { tick: 1350, action: { type: 'nudge', side: 'left', deltaM: [0, -0.14, 0] } },
          { tick: 2100, action: { type: 'home', side: 'left' } },
        ],
      };
      await Bun.write(programPath, JSON.stringify(program));

      const run = Bun.spawn(
        [
          process.execPath,
          'src/host/cli.ts',
          'run',
          'examples/push.json',
          '--teleop',
          programPath,
          '--time-limit',
          '6',
          '--record',
          recPath,
        ],
        { cwd: root, stdout: 'pipe', stderr: 'pipe' },
      );
      const [stdout, stderr, code] = await Promise.all([
        new Response(run.stdout).text(),
        new Response(run.stderr).text(),
        run.exited,
      ]);
      expect(code, stderr).toBe(0);
      const out = JSON.parse(stdout);
      expect(out.policy).toEqual(policies.teleop);
      expect(out.episodes[0].success).toBe(true);

      const rep = Bun.spawn([process.execPath, 'src/host/cli.ts', 'replay', recPath], {
        cwd: root,
        stdout: 'pipe',
        stderr: 'pipe',
      });
      const [repOut, repErr, repCode] = await Promise.all([
        new Response(rep.stdout).text(),
        new Response(rep.stderr).text(),
        rep.exited,
      ]);
      expect(repCode, repErr).toBe(0);
      expect(JSON.parse(repOut).episodes[0].comparison.matches).toBe(true);
    } finally {
      await rm(tmp, { recursive: true, force: true });
    }
  });
});
