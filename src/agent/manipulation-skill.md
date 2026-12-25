# Ymir Manipulation Skill (`ymir-ir@1`)

Compose short (1–4 mode) guarded micro-programs instead of blind single steps.
`exec` ALREADY runs the 4-pass static compiler before moving (and refuses invalid/unsafe programs cleanly), so **call `exec` directly for routine moves and adjustments**. Reserve `compile` for verifying novel tight-clearance trajectories or defining reusable skills, and use `observe({ probePixels: [[u, v], ...] })` to get 3D tabletop coordinates without wasting a `compile` turn.

## Hand Synergies (Choose the Right Affordance)
- `pinch` (3-finger tripod, default for blocks, balls, mugs, cans, **and thin tall tubes/caps** — the middle finger provides a 3rd stabilizing contact so tall objects cannot swing about the thumb-index axis! Set `tuckUnused: true` whenever reaching into drawers, tight spaces, or mid-air handovers so ring/pinky curl cleanly into the palm!)
- `tip` (2-finger fine precision pinch for flat/tiny items where 3rd finger would collide)
- `wrap` / `clasp` (5-finger enveloping / wide 145 mm grasp for bottles, jars, wide cylinders)
- `point` (index extended down, other digits tucked — for pressing buttons/switches and guiding hinged lids)
- `blade` (**flat upright palm blade** — straight fingers ahead, thumb up, palm facing inward; anchored at palm center! Ideal for sliding boxes flat along the table without tipping or wedging under them!)
- `hook` (4 fingers hook around horizontal handles, bars, or mallet shafts; anchored in the 4-finger cradle; `closure: 0` open -> `1` hooked)
- `cup` (**palm-up outboard posture anchored in the 4-finger cradle**, designed to slide under pot loop handles from below; pair with `path: "joint"` so the 100° wrist turnover glides smoothly in joint space without hitting Cartesian singularities!)

## Semantic Wrist Orientation (`turn`) — No Euler Sign Guessing!
Every observation reports `palmDir` (world direction palm/fingers face) and `jawDir` (thumb→finger axis).
Instead of guessing `yawDeg`/`pitchDeg`/`rollDeg`, use physical semantic orientation directly in `arms[i].turn`:
- `turn: { palm: "up" }` — palm faces up (underhand scoop/hook; pairs naturally with `synergy: "cup"` on pot handles)
- `turn: { palm: "inward", fingers: "forward" }` — side-grasp facing the table centerline (bottles, standing/lying cups, handles)
- `turn: { palm: "down", fingers: "forward" }` — standard top-down grasp
- `turn: { palm: [dx, dy, dz], fingers: [fx, fy, fz] }` — any arbitrary 3D world-frame orientation
- `turn: { tiltToward: { target: [u, v] | [x, y, z], angleDeg: 110 } }` — **tips the held cup/tool straight toward the target point (or `[u, v]` pixel!) by `angleDeg` around the exact horizontal perpendicular axis** (ideal for pouring into a bowl or righting a cup!).

## Directional Compliance (`compliance`) — For Doors, Drawers, Lids & Pegs
For constrained articulated mechanisms (hinged doors, sliding drawers, box lids, test-tube insertion), pure rigid position commands bind against the rail/hinge. Add `compliance` on the arm objective so the 600 Hz impedance controller yields smoothly along constraint axes while driving along the active axis:
```json
{
  "side": "left",
  "frame": "table",
  "move": { "delta": [-0.14, 0, 0] },
  "compliance": { "frame": "table", "axes": ["y", "z"], "gain": 0.65, "maxYieldM": 0.12 },
  "profile": "slow"
}
```
- **Sliding drawer (`drawer-block`)**: hook/pinch handle, pull along `-X` with `compliance: { axes: ["y", "z"], gain: 0.6 }`.
- **Hinged door / box lid (`open-door`, `close-box-lid`) & lip pouring (`pour-ice`)**: use `move: { orbit: { pivot: [px, py, pz], axis: [ax, ay, az], angleDeg } }` to trace an exact circular arc around a hinge or pouring lip without binding!
- **Peg/test-tube insertion (`test-tube`)**: grasp the cap with `conform: { press: 0.6 }` (per-digit contact-latched squeeze — stronger hold without sideways kick!), align using `wrist`, then lower with `spiralInsert({ side, depthM: 0.06, radiusM: 0.005 })` (or `move: { delta: [0, 0, -0.06], spiralSearch: { radiusM: 0.005 } }` + `compliance: { axes: ["x", "y"], gain: 0.55, maxYieldM: 0.025 }`), and release softly with `unpress: { easeS: 0.2 }, closure: 0` so fingers never flick the tube!

## Eye-in-Hand Wrist Camera (`wrist`) — Close-Up Alignment Without Head Parallax
The head camera views the table obliquely from above-behind, which creates depth parallax on small vertical targets. Pass `wrist: "left" | "right" | "both"` on `observe` or `exec` to append a close-up wrist-cuff camera looking directly past the fingertips at the grasp zone (`L` / `R` marker = grasp center):
- **Test-tube / peg insertion (`test-tube`)**: after lifting the tube and hovering over the rack, request `wrist: "left"` (or `"right"`) to see the tube tip vs the exact rack hole opening, adjust by 5–15 mm if off-center, then insert with `compliance`.
- **Drawer handle (`drawer-block`)**: request `wrist` when hovering in front of the drawer pull to verify finger clearance and handle alignment before closing.
- **Hinged lid (`close-box-lid`) / handover**: request `wrist: "both"` when aligning two hands at the same height so fingertips meet cleanly without colliding or tipping.

## Core Patterns
1. **Pick & Lift (4-Mode Micro-Program)**: `hover` (`synergy`, `apertureM: width + 0.03`, add `tuckUnused: true` in tight spaces) → `descend` (`on: [{ when: { kind: "contact", side }, to: { mode: "close" } }]`) → `close` (`closure: 1, force: "med"`, `on: [{ when: { kind: "held", side }, to: { mode: "lift" } }, { when: { kind: "timeout", seconds: 2.2 }, to: { trap: "NO_CONTACT" } }]`) → `lift` (`delta: [0, 0, 0.10]`, `while: [{ kind: "no_slip", side }]`).
2. **Flat Planar Box Pushing (Never Tip/Lift!)**: Use `synergy: "blade"` (`path: "joint"` to align palm facing the target area beside the box's far face, bottom edge ~15 mm above table), then push smoothly across with a flat palm stroke (`profile: "slow"`). Never poke a box from below or with a single fingertip!
3. **Gentle Precision Switch / Button Press**: Hover above switch in `synergy: "point"`, descend slowly with `on: [{ when: { kind: "contact", side, digits: ["index"] }, to: { mode: "press" } }]`, press down **only 8–12 mm** (`delta: [0, 0, -0.010]`, `timeoutS: 0.8`) so the fingertip never jams into surrounding housing, then lift clear.
4. **Pouring**: Hold cup beside & above bowl rim, then command `turn: { tiltToward: { target: [bowlU, bowlV], angleDeg: 115 } }`, pause ~0.8 s, then `turn: { palm: "inward" }` / upright and set down.
5. **Bimanual Pot Lift (`cup` + `path: "joint"` + `coop`)**: Use `synergy: "cup", closure: 0` with `move: { to/pixel, path: "joint" }` to flip both hands palm-up smoothly outboard beside each loop handle, slide inward under the bars (`delta: [0, -0.06, 0]` left / `[0, +0.06, 0]` right), close `closure: 1`, then lift rigidly together via `arms: [{ side: "coop", move: { delta: [0, 0, 0.14] }, profile: "slow" }]` (command 2–3 cm extra height to compensate for heavy-pot impedance sag!).
6. **Mid-Air Handover**: Pick with `pinch` + `tuckUnused: true`, carry to center, turn giving wrist outward ~90° so the object's top & opposite faces are clear, bring receiving hand (`pinch` + `tuckUnused: true`) **straight down from above** to pinch, hold together briefly, then open the giving hand slowly before retreating.
7. **Gentle Hinged Lid Closing (No Box Shift!)**: Position one `point` index fingertip (`palm: "up"`) **in front of the open lid to catch it**, use the other hand's `point` fingertip behind the lid's top edge to tip it gently past vertical onto the catching finger, then lower the catching finger smoothly along the hinge arc.
8. **Drawer / Peg Insertion**: For drawers, use `pinch` + `tuckUnused: true` so ring/pinky never snag the cabinet edge, and pull with `compliance: { axes: ["y", "z"], gain: 0.65 }`. For test tubes, use **3-finger `pinch`** (deep `closure: 1`, never 2-finger `tip`) to lock out swinging, center carefully over the hole, then lower slowly with `compliance: { axes: ["x", "y"], gain: 0.5, maxYieldM: 0.025 }`.
9. **In-Hand Finger Gaiting**: Mark stabilizing digits `role: "support"` with `while: [{ kind: "support", side, all: ["thumb"], of: ["ring", "pinky"], min: 1 }]`, and move active digits via `tipDeltaM: [dx, dy, dz]`.

## Sandboxed JS Code Frontend (`code`) — Exact Signatures
Both `compile({ code })` and `exec({ code })` accept sandboxed JS returning a `ymir-ir@1` object (or `ProgramBuilder`). Exact built-in scope:
- Live state: `state = { simTimeS, tableTopM, goalMet, left, right }` where each hand has `{ measured, target, palmDir, jawDir, apertureM, closure, mode, held, contact, freshContacts, digitRoles, fingersDeg }`.
- Vector math: `add(a, b)`, `sub(a, b)`, `scale(a, s)`, `dot(a, b)`, `cross(a, b)`, `length(a)`, `unit(a)`, `clamp(x, lo, hi)`.
- Builders:
  - `program(name?, { replace? })` -> `.mode(id, ControlMode)` -> `.build()`
  - `seq(name, [{ id: string, mode: ControlMode }, ...], { replace? })` -> `ManipulationIR` (auto-chains `reached` transitions)
  - `goto(modeName)` -> `{ mode: modeName }`, `done()` -> `{ done: true }`, `trap(code, detail?)` -> `{ trap: code, detail }`
- Ready-made skill functions (all return `ManipulationIR`):
  - `pickAndLift({ side, target: { pixel: [u, v], heightAboveTableM? } | [x, y, z], descendM?, liftM?, synergy?, apertureM?, force? })`
  - `probeSurface({ side, digit?, deltaM?, frame?, profile? })`
  - `pourAroundPivot({ side, swayDeg?, pivotOffsetM?, holdS?, profile? })`
  - `inHandSwap({ side, activeDigit, tipDeltaM, supportAll?, supportOf?, supportMin? })`
  - `orbitMove({ side, pivot, axis, angleDeg, profile?, compliance? })`
  - `spiralInsert({ side, depthM?, radiusM?, freqHz?, profile? })`
- Session skill registry: `define(name, fn)` registers `skills[name]` across turns in the current session.
- Direct 54-DOF escape hatch: any mode may set `joints: { left_joint4: 1.2, l_index_joint1: 0.6 }` (radians, hardware-limited).
