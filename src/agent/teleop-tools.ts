import { Type } from '@sinclair/typebox';
import { ManipulationIRSchema } from '../ir/schema';

const TargetSideSchema = Type.Union([Type.Literal('left'), Type.Literal('right'), Type.Literal('both')]);
const ProfileSchema = Type.Union([
  Type.Literal('creep'),
  Type.Literal('slow'),
  Type.Literal('normal'),
  Type.Literal('fast'),
]);
const WaitSchema = Type.Union([Type.Literal('done'), Type.Number({ minimum: 0, maximum: 15 })]);
const FramesSchema = Type.Integer({
  minimum: 1,
  maximum: 8,
  description:
    'Keyframes to sample across [lastObservation, now] (1-8). Use 1-2 for calm positioning, 3-5 for contact probing, grasping, lifting, or dynamic motion.',
});
const CropSchema = Type.Tuple(
  [
    Type.Number({ minimum: 0, maximum: 1000 }),
    Type.Number({ minimum: 0, maximum: 1000 }),
    Type.Number({ minimum: 0, maximum: 1000 }),
    Type.Number({ minimum: 0, maximum: 1000 }),
  ],
  { description: 'Optional normalized zoom box [x1, y1, x2, y2] in 0..1000 image coordinates.' },
);
const WristSchema = Type.Union([Type.Literal('left'), Type.Literal('right'), Type.Literal('both')], {
  description:
    'Optional eye-in-hand wrist camera close-up(s) appended to the returned frames ("left", "right", or "both"). Use for millimeter-scale alignment (peg/tube insertion, drawer handles, lid edges, mid-air handover) where the oblique head view has depth parallax.',
});

const CodeSchema = Type.String({
  minLength: 1,
  maxLength: 24000,
  description:
    'Sandboxed JavaScript returning a ymir-ir@1 program (or ProgramBuilder). Scope provides: live `state` (left/right measured, apertureM, freshContacts, fingersDeg, tableTopM), builders (`program`, `seq`, `goto`, `done`, `trap`), skills (`probeSurface`, `pourAroundPivot`, `pickAndLift`, `inHandSwap`), vector math (`add`, `sub`, `scale`, `dot`, `cross`, `length`, `unit`, `clamp`), and in-session skill registry (`define(name, fn)` / `skills`).',
});

export const manipulationGuide = [
  '## Physical System 0 (ymir-ir@1 + Code Frontend)',
  '- You have FULL freedom across abstraction levels in `compile` and `exec`: pass either structured `program` JSON OR JavaScript `code` using live `state` (includes `palmDir`, `jawDir`, `measured`, `apertureM`, `freshContacts`, `tableTopM`), builders (`program`, `seq`, `pickAndLift`, `probeSurface`, `pourAroundPivot`, `inHandSwap`), and reusable session skills (`define(name, fn)` / `skills`).',
  '- Each mode combines orthogonal clauses: `arms` (SE(3) move with `path: "arc"|"direct"|"joint"` + semantic wrist orientation `palm`/`fingers`/`tiltToward` + directional `compliance` for constrained contact/hinges + `side: "coop"` bimanual), `hands` (synergies: `pinch`, `tip`, `wrap`, `clasp`, `point`, `hook`, `cup`, `blade` + `apertureM` + `tuckUnused: true` + per-digit roles & 4-DOF `tipDeltaM`), optional direct 54-DOF `joints` (radians), `while` invariants, and `on` zero-latency transitions.',
  '- `exec` ALREADY runs the 4-pass compiler before moving and rejects unsafe/invalid programs without moving the robot. Call `exec` directly for routine moves & adjustments; use `compile` mainly to dry-run novel tight-clearance or multi-mode trajectories, and use `observe({ probePixels: [[u, v], ...] })` whenever you just want 2D-to-3D tabletop coordinates without spending an extra `compile` turn.',
  '- Prefer `move: { pixel: [u, v], heightAboveTableM: 0.08, path: "arc" }` over guessing 3D meter coordinates. Table frame: +X forward (up on screen), +Y robot-left (left on screen), +Z straight up.',
  '- Pass `wrist: "left" | "right" | "both"` on `observe` or `exec` whenever you need a close-up eye-in-hand view (e.g., aligning a test tube over a rack hole, engaging a drawer handle, catching a hinged lid, or verifying finger contact).',
  '- Use `control` for immediate emergency `stop` or joint-space `home`.',
].join('\n');

export const teleopTools = [
  {
    name: 'observe',
    label: 'Observe Head Camera',
    description:
      'Pure perception without issuing motor commands. Returns proprioceptive hand state (measured pose, apertureM, digitRoles, freshContacts), events since last observation, and N keyframes sampled from the continuous timeline buffer. Use waitS > 0 to watch dynamic motion, or crop to zoom in.',
    parameters: Type.Object(
      {
        windowS: Type.Optional(
          Type.Number({
            minimum: 0,
            maximum: 30,
            description: 'Seconds to look back in the timeline buffer. Omit to span from last observation to now.',
          }),
        ),
        frames: Type.Optional(FramesSchema),
        waitS: Type.Optional(
          Type.Number({ minimum: 0, maximum: 5, description: 'Optional simulation seconds to watch before sampling.' }),
        ),
        crop: Type.Optional(CropSchema),
        grid: Type.Optional(Type.Boolean({ description: 'Show 0..1000 coordinate grid overlay (default true).' })),
        wrist: Type.Optional(WristSchema),
        probePixels: Type.Optional(
          Type.Array(
            Type.Tuple([
              Type.Number({ minimum: 0, maximum: 1000 }),
              Type.Number({ minimum: 0, maximum: 1000 }),
            ]),
            {
              minItems: 1,
              maxItems: 8,
              description: 'Optional list of [u, v] image pixels to raycast onto tableTopM + probeHeightM and return as `probedCenters` in 3D world meters.',
            },
          ),
        ),
        probeHeightM: Type.Optional(
          Type.Number({
            minimum: -0.02,
            maximum: 0.65,
            description: 'Height above table (meters, default 0) for `probePixels` raycasting.',
          }),
        ),
      },
      { additionalProperties: false },
    ),
  },
  {
    name: 'compile',
    label: 'Compile Manipulation IR / Code',
    description:
      'Run the Robotic LLVM 4-pass static compiler & kinematic dry-run WITHOUT moving the robot. Provide either `program` (ymir-ir@1 JSON) OR `code` (JS returning an IR using live `state`, builders, vector math, and `define`/`skills`). Returns ok, diagnostics, resolvedCenters, and estimatedDurationS.',
    parameters: Type.Object(
      {
        program: Type.Optional(ManipulationIRSchema),
        code: Type.Optional(CodeSchema),
      },
      { additionalProperties: false },
    ),
  },
  {
    name: 'exec',
    label: 'Execute Manipulation IR / Code',
    description:
      'Compile and execute a single-mode or multi-mode guarded micro-program on the 600Hz real-time kernel. Provide either `program` (ymir-ir@1 JSON) OR `code` (JS returning an IR using live `state`, builders, vector math, and `define`/`skills`). Returns execution trace (modeHistory + trap stack trace) and event-pinned keyframes.',
    parameters: Type.Object(
      {
        program: Type.Optional(ManipulationIRSchema),
        code: Type.Optional(CodeSchema),
        wait: Type.Optional(WaitSchema),
        maxWaitS: Type.Optional(Type.Number({ minimum: 0.1, maximum: 30 })),
        frames: Type.Optional(FramesSchema),
        grid: Type.Optional(Type.Boolean()),
        crop: Type.Optional(CropSchema),
        wrist: Type.Optional(WristSchema),
        driftPolicy: Type.Optional(Type.Union([Type.Literal('continue'), Type.Literal('abort')])),
      },
      { additionalProperties: false },
    ),
  },
  {
    name: 'control',
    label: 'Safety Control (Stop / Home)',
    description: 'High-priority safety interrupt: immediately halt motion ("stop") or smoothly unwind arm(s) in joint space ("home").',
    parameters: Type.Object(
      {
        action: Type.Union([Type.Literal('stop'), Type.Literal('home')]),
        side: Type.Optional(TargetSideSchema),
        profile: Type.Optional(ProfileSchema),
        wait: Type.Optional(WaitSchema),
        frames: Type.Optional(FramesSchema),
        grid: Type.Optional(Type.Boolean()),
      },
      { additionalProperties: false },
    ),
  },
] as const;
