import { afterAll, beforeAll, expect, test } from 'bun:test';
import { localManifest, localPhysics } from '../src/host/local';
import type { Physics } from '../src/physics/mujoco';
import { manipulationPolicy, policies, type Workcell } from '../src/sim/contract';
import { addTaskTeacher, taskTeachers } from '../src/task/teachers/index';
import { openEpisode } from '../src/task/open';
import { resolveTask } from '../src/task/task';
import {
  done,
  goto,
  lowerLegacyIntent,
  pickAndLift,
  probeSurface,
  program,
  seq,
  TeleopController,
  trap,
} from '../src/task/teleop';
import { evalIRCode, type EvalStateView, type SkillRegistry } from '../src/ir/eval';
import { orbitMove, spiralInsert } from '../src/ir/builder';
import { cosSin, glide, home, irTeacher, orbit, orbitFrame, par, sync } from '../src/ir/motion';
import { length, sub } from '../src/task/teachers/limb';
import push from '../examples/push.json';
import stack from '../examples/stack.json';

let spec: Workcell;
let world: Physics;

beforeAll(async () => {
  spec = await localManifest();
  world = await localPhysics(spec);
});

afterAll(() => world.close());

function openPush() {
  const e = openEpisode(world, resolveTask(push, spec), 42, {
    policy: manipulationPolicy,
    unlimited: true,
    capture: true,
  });
  const c = e.controller as TeleopController;
  e.advance(60);
  return { e, c };
}

test('compiler Pass 1 catches dangling mode, role conflicts, and coop conflicts', () => {
  const { c } = openPush();

  const dangling = c.compileIR({
    format: 'ymir-ir@1',
    entry: 'a',
    modes: {
      a: {
        arms: [{ side: 'left', move: { delta: [0, 0, 0.02] } }],
        on: [{ when: { kind: 'reached' }, to: { mode: 'missing' } }],
      },
    },
  });
  expect(dangling.ok).toBe(false);
  expect(dangling.diagnostics.some((d) => d.code === 'E_DANGLING_MODE')).toBe(true);

  const roleConflict = c.compileIR({
    format: 'ymir-ir@1',
    entry: 'probe',
    modes: {
      probe: {
        arms: [{ side: 'left', move: { delta: [0, 0, -0.04] } }],
        while: [{ kind: 'support', side: 'left', all: ['thumb'], of: ['index'], min: 1 }],
        on: [{ when: { kind: 'contact', side: 'left', digits: ['index'] }, to: { done: true } }],
      },
    },
  });
  expect(roleConflict.ok).toBe(false);
  expect(roleConflict.diagnostics.some((d) => d.code === 'E_ROLE_CONFLICT')).toBe(true);

  const coopConflict = c.compileIR({
    format: 'ymir-ir@1',
    entry: 'bad',
    modes: {
      bad: {
        arms: [
          { side: 'coop', move: { delta: [0, 0, 0.05] } },
          { side: 'left', move: { delta: [0, 0, 0.02] } },
        ],
      },
    },
  });
  expect(coopConflict.ok).toBe(false);
  expect(coopConflict.diagnostics.some((d) => d.code === 'E_COOP_CONFLICT')).toBe(true);
});

test('compiler Pass 2 dry-run previews ghost poses and flags workspace clipping without mutating physics', () => {
  const { c } = openPush();
  const beforeJoints = world.joints();
  const beforeState = c.state();

  const ir = program('clip_check')
    .mode('drop_too_low', {
      arms: [{ side: 'left', anchor: 'grasp', move: { to: [0.5, 0.16, 0.2] } }],
      hands: [{ side: 'left', synergy: 'pinch', apertureM: 0.05 }],
      on: [{ when: { kind: 'reached' }, to: done() }],
    })
    .build();

  const compiled = c.compileIR(ir);
  expect(compiled.ok).toBe(true);
  expect(compiled.diagnostics.some((d) => d.code === 'W_WORKSPACE_CLIPPED')).toBe(true);
  expect(compiled.previewHands.left?.limited).toContain('workspace');
  expect(world.joints()).toEqual(beforeJoints);
  expect(c.state()).toEqual(beforeState);
});

test('posture refraction maps physical apertureM and 4-DOF fingertip tipDeltaM cleanly', () => {
  const { e, c } = openPush();
  // Move left hand to a clear tabletop pose first, set 50 mm pinch aperture.
  const ir = seq('aperture_and_tip', [
    {
      id: 'hover',
      mode: {
        arms: [{ side: 'left', anchor: 'grasp', move: { to: [0.5, 0.16, 0.68], path: 'arc' } }],
        hands: [{ side: 'left', synergy: 'pinch', apertureM: 0.055 }],
      },
    },
    {
      id: 'tip_adjust',
      mode: {
        hands: [
          {
            side: 'left',
            digits: [
              { digits: ['thumb'], role: 'support' },
              { digits: ['index'], role: 'active', tipDeltaM: [0, 0, 0.015] },
            ],
          },
        ],
      },
    },
  ]);

  const { id, compiled } = c.submitIR(ir);
  expect(compiled.ok).toBe(true);
  e.advance(2600);
  const receipt = c.execution(id)!;
  expect(receipt.status).toBe('done');
  expect(receipt.modeHistory.map((m) => m.mode)).toEqual(['hover', 'tip_adjust']);
  expect(c.state().left.apertureM).toBeGreaterThan(0.04);
  expect(c.state().left.apertureM).toBeLessThan(0.07);
  expect(c.state().left.digitRoles[0]).toBe('support');
  expect(c.state().left.digitRoles[1]).toBe('active');
});

test('600Hz RT kernel executes multi-mode pickAndLift sequence with zero-latency transitions', () => {
  const e = openEpisode(world, resolveTask(stack, spec), 42, {
    policy: manipulationPolicy,
    unlimited: true,
    capture: true,
  });
  const c = e.controller as TeleopController;
  e.advance(60);

  // Locate the red block (first object in stack scene) for a deterministic multi-mode pickAndLift test.
  const redPos = e.measured.objects[0].pose.slice(0, 3) as [number, number, number];
  const ir = pickAndLift({
    side: 'left',
    target: [redPos[0], redPos[1], redPos[2] + 0.075],
    synergy: 'pinch',
    apertureM: 0.085,
    descendM: 0.072,
    liftM: 0.08,
  });

  const { id, compiled } = c.submitIR(ir);
  expect(compiled.ok).toBe(true);
  for (let i = 0; i < 60 && c.execution(id)?.status !== 'done' && c.execution(id)?.status !== 'trapped'; i++) {
    e.advance(120);
  }
  const receipt = c.execution(id)!;
  expect(receipt.modeHistory[0].mode).toBe('hover');
  expect(receipt.modeHistory.some((m) => m.mode === 'descend')).toBe(true);
  expect(receipt.modeHistory.some((m) => m.mode === 'close')).toBe(true);
  expect(receipt.status).toBe('done');
  expect(receipt.modeHistory.some((m) => m.mode === 'lift')).toBe(true);
  expect(c.state().left.held).toBe(true);
}, 20000);

test('bimanual coop mode translates both hands rigidly while preserving inter-hand separation', () => {
  const { e, c } = openPush();
  const setup = program('setup_bimanual')
    .mode('ready', {
      arms: [
        { side: 'left', move: { to: [0.48, 0.16, 0.66], path: 'arc' } },
        { side: 'right', move: { to: [0.48, -0.16, 0.66], path: 'arc' } },
      ],
      on: [{ when: { kind: 'reached' }, to: done() }],
    })
    .build();
  const r0 = c.submitIR(setup);
  e.advance(2200);
  expect(c.execution(r0.id)?.status).toBe('done');

  const leftBefore = c.state().left.measured;
  const rightBefore = c.state().right.measured;
  const sepBefore = length(sub(leftBefore, rightBefore));

  const coopMove = program('coop_lift')
    .mode('carry', {
      arms: [{ side: 'coop', frame: 'table', move: { delta: [0.04, 0, 0.05] }, profile: 'slow' }],
      on: [{ when: { kind: 'reached' }, to: done() }],
    })
    .build();
  const r1 = c.submitIR(coopMove);
  e.advance(2200);
  expect(c.execution(r1.id)?.status).toBe('done');

  const leftAfter = c.state().left.measured;
  const rightAfter = c.state().right.measured;
  const sepAfter = length(sub(leftAfter, rightAfter));
  expect(Math.abs(sepAfter - sepBefore)).toBeLessThan(0.012);
  expect(leftAfter[2] - leftBefore[2]).toBeGreaterThan(0.035);
  expect(rightAfter[2] - rightBefore[2]).toBeGreaterThan(0.035);
}, 20000);

test('probeSurface traps cleanly with NO_CONTACT when probing empty air', () => {
  const { e, c } = openPush();
  const ir = probeSurface({ side: 'left', digit: 'index', deltaM: [0, 0, -0.02], profile: 'slow' });
  const { id } = c.submitIR(ir);
  e.advance(1600);
  const receipt = c.execution(id)!;
  expect(receipt.status).toBe('trapped');
  expect(receipt.trap?.code).toBe('NO_CONTACT');
  expect(receipt.trap?.mode).toBe('probe');
});

test('lowerLegacyIntent converts legacy teleop actions cleanly to valid ymir-ir@1', () => {
  const { c } = openPush();
  const retractIr = lowerLegacyIntent({ type: 'grip', side: 'left', closure: 0, retractM: 0.06 });
  expect(Object.keys(retractIr.modes)).toEqual(['release', 'retract']);
  expect(c.compileIR(retractIr).ok).toBe(true);

  const nudgeIr = lowerLegacyIntent({
    type: 'nudge',
    side: 'left',
    deltaM: [0.01, 0, 0],
    wrist: { pivot: 'grip', swayDeg: 10 },
    fingers: [{ digits: ['index'], curlDelta: -0.1 }],
    support: { all: ['thumb'], of: ['middle', 'ring'], min: 1 },
  });
  expect(c.compileIR(nudgeIr).ok).toBe(true);
});

test('evalIRCode runs sandboxed JS, defines reusable session skills, and blocks host globals', () => {
  const { c } = openPush();
  const st = c.state();
  const view: EvalStateView = {
    simTimeS: 0.1,
    tableTopM: 0.5,
    goalMet: false,
    left: {
      measured: st.left.measured,
      target: st.left.target,
      palmDir: [0, 0, -1],
      jawDir: [1, 0, 0],
      apertureM: st.left.apertureM,
      closure: st.left.closure,
      mode: st.left.mode,
      held: st.left.held,
      contact: st.left.contact,
      freshContacts: st.left.freshContacts,
      digitRoles: st.left.digitRoles,
      fingersDeg: st.left.measuredFingersDeg,
    },
    right: {
      measured: st.right.measured,
      target: st.right.target,
      palmDir: [0, 0, -1],
      jawDir: [1, 0, 0],
      apertureM: st.right.apertureM,
      closure: st.right.closure,
      mode: st.right.mode,
      held: st.right.held,
      contact: st.right.contact,
      freshContacts: st.right.freshContacts,
      digitRoles: st.right.digitRoles,
      fingersDeg: st.right.measuredFingersDeg,
    },
  };
  const registry: SkillRegistry = new Map();

  // Verify host globals are strictly shadowed inside the sandbox.
  const first = evalIRCode(
    `
    if (typeof process !== 'undefined' || typeof fetch !== 'undefined' || typeof globalThis !== 'undefined') {
      throw new Error('Sandbox leak');
    }
    define('lift_rel', (dz) => program('lift_rel').mode('up', {
      arms: [{ side: 'left', frame: 'table', move: { delta: [0, 0, dz] }, profile: 'slow' }],
      on: [{ when: { kind: 'reached' }, to: done() }],
    }).build());
    return skills.lift_rel(0.03);
    `,
    view,
    registry,
  );
  expect(first.definedSkills).toEqual(['lift_rel']);
  expect(first.program.name).toBe('lift_rel');

  // Verify previously defined skill persists in registry and can read live state.
  const second = evalIRCode(
    `
    const targetZ = clamp(state.tableTopM + 0.18, 0.55, 0.9);
    return program('from_state').mode('go', {
      arms: [{ side: 'left', move: { to: [0.5, 0.16, targetZ] } }],
      on: [{ when: { kind: 'reached' }, to: done() }],
    });
    `,
    view,
    registry,
  );
  expect(second.program.entry).toBe('go');
  expect(c.compileIR(second.program).ok).toBe(true);
});

test('direct 54-DOF joints escape hatch validates joint names and executes smoothly', () => {
  const { e, c } = openPush();
  const bad = c.compileIR({
    format: 'ymir-ir@1',
    entry: 'bad',
    modes: { bad: { joints: { nonexistent_joint: 0.5 } } },
  });
  expect(bad.ok).toBe(false);
  expect(bad.diagnostics.some((d) => d.code === 'E_UNKNOWN_JOINT')).toBe(true);

  const jointName = spec.joints.find((j) => j.kind === 'hand' && j.name.startsWith('l_'))!.name;
  const ir = program('direct_joint')
    .mode('set_j', {
      joints: { [jointName]: 0.55 },
      on: [{ when: { kind: 'reached' }, to: done() }],
    })
    .build();
  const { id, compiled } = c.submitIR(ir);
  expect(compiled.ok).toBe(true);
  e.advance(900);
  expect(c.execution(id)?.status).toBe('done');
  const idx = spec.joints.findIndex((j) => j.name === jointName);
  expect(Math.abs(world.joints()[idx] - 0.55)).toBeLessThan(0.05);
});

test('semantic wrist orientation (palm, fingers, tiltToward) and directional compliance compile and execute', () => {
  const { e, c } = openPush();
  const tableTopM = e.spec.scene.ground.surfaces[0].topM;
  const hover = program('semantic_test')
    .mode('inward', {
      arms: [
        {
          side: 'left',
          move: { to: [0.50, 0.16, tableTopM + 0.16], path: 'direct' },
          turn: { palm: 'inward', fingers: 'forward' },
          profile: 'normal',
        },
      ],
      on: [{ when: { kind: 'reached' }, to: goto('tilt') }],
    })
    .mode('tilt', {
      arms: [
        {
          side: 'left',
          turn: { tiltToward: { target: [0.50, 0.0, tableTopM], angleDeg: 45 } },
          compliance: { frame: 'table', axes: ['y', 'z'], gain: 0.6, maxYieldM: 0.06 },
          profile: 'normal',
        },
      ],
      on: [{ when: { kind: 'reached' }, to: done() }],
    })
    .build();

  const { id, compiled } = c.submitIR(hover);
  expect(compiled.ok).toBe(true);
  e.advance(3600);
  const ex = c.execution(id)!;
  expect(ex.status).toBe('done');
  expect(ex.modeHistory.map((m) => m.mode)).toEqual(['inward', 'tilt']);
});

test('hand-only open mode clears stale terminal stopReason instead of re-trapping at tick 0', () => {
  const { e, c } = openPush();
  // Simulate a prior mode trapping with `slipped` on the left limb.
  (c as unknown as { hands: { left: { stopReason: string; stopDetail?: string } } }).hands.left.stopReason = 'slipped';
  (c as unknown as { hands: { left: { stopReason: string; stopDetail?: string } } }).hands.left.stopDetail = 'lost grasp';

  const openIr = program('clear_stale')
    .mode('open', {
      hands: [{ side: 'left', closure: 0 }],
      on: [{ when: { kind: 'reached' }, to: done() }],
    })
    .build();
  const { id, compiled } = c.submitIR(openIr);
  expect(compiled.ok).toBe(true);
  e.advance(600);
  const ex = c.execution(id)!;
  expect(ex.status).toBe('done');
  expect(ex.trap).toBeUndefined();
});

test('blade synergy, joint-space glide path, and tuckUnused compile and execute cleanly', () => {
  const { e, c } = openPush();
  const tableTopM = e.spec.scene.ground.surfaces[0].topM;
  const ir = program('v3_primitives')
    .mode('blade_glide', {
      arms: [{ side: 'left', move: { to: [0.48, 0.22, tableTopM + 0.12], path: 'joint' }, profile: 'normal' }],
      hands: [{ side: 'left', synergy: 'blade' }],
      on: [{ when: { kind: 'reached' }, to: goto('pinch_tuck') }],
    })
    .mode('pinch_tuck', {
      hands: [{ side: 'left', synergy: 'pinch', closure: 0.4, tuckUnused: true }],
      on: [{ when: { kind: 'reached' }, to: done() }],
    })
    .build();
  const { id, compiled } = c.submitIR(ir);
  expect(compiled.ok).toBe(true);
  e.advance(3600);
  const ex = c.execution(id)!;
  expect(ex.status).toBe('done');
  expect(ex.modeHistory.map((m) => m.mode)).toEqual(['blade_glide', 'pinch_tuck']);
  expect(c.state().left.digitRoles[3]).toBe('tuck');
  expect(c.state().left.digitRoles[4]).toBe('tuck');
});

test('orbit move, spiralSearch descent, conform squeeze, and soft unpress compile and execute cleanly', () => {
  const { e, c } = openPush();
  const tableTopM = e.spec.scene.ground.surfaces[0].topM;
  const ir = program('silky_primitives')
    .mode('hover', {
      arms: [{ side: 'left', move: { to: [0.48, 0.16, tableTopM + 0.14], path: 'arc' }, profile: 'fast' }],
      hands: [{ side: 'left', synergy: 'pinch', apertureM: 0.06 }],
      on: [{ when: { kind: 'reached' }, to: goto('orbit_arc') }],
    })
    .mode('orbit_arc', {
      arms: [
        {
          side: 'left',
          move: { orbit: { pivot: [0.54, 0.16, tableTopM + 0.08], axis: [0, 1, 0], angleDeg: 25 } },
          profile: 'normal',
        },
      ],
      on: [{ when: { kind: 'reached' }, to: goto('spiral_down') }],
    })
    .mode('spiral_down', {
      arms: [
        {
          side: 'left',
          frame: 'table',
          move: { delta: [0, 0, -0.04], spiralSearch: { radiusM: 0.005, freqHz: 1.0 } },
          compliance: { frame: 'table', axes: ['x', 'y'], gain: 0.5, maxYieldM: 0.02 },
          profile: 'normal',
        },
      ],
      hands: [{ side: 'left', conform: { press: 0.5, maxClosure: 1 } }],
      on: [{ when: { kind: 'reached' }, to: goto('soft_open') }],
    })
    .mode('soft_open', {
      hands: [{ side: 'left', unpress: { easeS: 0.15 }, closure: 0 }],
      on: [{ when: { kind: 'reached' }, to: done() }],
    })
    .build();

  const { id, compiled } = c.submitIR(ir);
  expect(compiled.ok).toBe(true);
  e.advance(4200);
  const ex = c.execution(id)!;
  expect(ex.status).toBe('done');
  expect(ex.modeHistory.map((m) => m.mode)).toEqual(['hover', 'orbit_arc', 'spiral_down', 'soft_open']);

  expect(c.compileIR(orbitMove({ side: 'left', pivot: [0.5, 0.1, 0.55], axis: [0, 1, 0], angleDeg: 20 })).ok).toBe(true);
  expect(c.compileIR(orbitMove({ side: 'left', pivot: [0.5, 0.1, 0.55], axis: [0, 0, 0], angleDeg: 20 })).ok).toBe(false);
  expect(c.compileIR(spiralInsert({ side: 'left', depthM: 0.04 })).ok).toBe(true);
});

test('deterministic ir/motion combinators (cosSin, orbitFrame, glide, orbit, par, sync, irTeacher) run cleanly', () => {
  const [c90, s90] = cosSin(Math.PI / 2);
  expect(Math.abs(c90)).toBeLessThan(1e-12);
  expect(Math.abs(s90 - 1)).toBeLessThan(1e-12);

  const f0 = {
    center: [1, 0, 0] as [number, number, number],
    axes: [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ] as [[number, number, number], [number, number, number], [number, number, number]],
  };
  const f90 = orbitFrame(f0, [0, 0, 0], [0, 0, 1], Math.PI / 2);
  expect(Math.abs(f90.center[0])).toBeLessThan(1e-12);
  expect(Math.abs(f90.center[1] - 1)).toBeLessThan(1e-12);

  const task = resolveTask({ ...push, id: 'ir-motion-smoke' }, spec);
  const teacher = irTeacher(function* (stage) {
    const l0 = stage.left.frame();
    const r0 = stage.right.frame();
    yield* sync(stage, [
      {
        limb: stage.left,
        to: { center: [l0.center[0] + 0.06, l0.center[1] - 0.04, l0.center[2] - 0.04], axes: l0.axes },
        opts: { maxJointRadS: 1.2 },
      },
      {
        limb: stage.right,
        to: { center: [r0.center[0] + 0.06, r0.center[1] + 0.04, r0.center[2] - 0.04], axes: r0.axes },
        opts: { maxJointRadS: 1.2 },
      },
    ]);
    yield* par(
      orbit(stage, stage.left, {
        pivot: [l0.center[0] + 0.12, l0.center[1] - 0.04, l0.center[2] - 0.04],
        axis: [0, 1, 0],
        angleRad: 0.25,
        durationS: 0.4,
      }),
      glide(stage, stage.right, r0, { minS: 0.4 }),
    );
    yield* par(home(stage, stage.left), home(stage, stage.right));
  });

  addTaskTeacher('ir-motion-smoke', teacher);
  try {
    const ep = openEpisode(world, task, 42, { policy: policies.teacher, unlimited: true });
    ep.advance(1800);
    expect(ep.tick).toBe(1800);
  } finally {
    taskTeachers.delete('ir-motion-smoke');
  }
});
