# Ymir Architecture & Design Contracts

This document specifies the implemented contracts of Ymir's open-source release (**MuJoCo + Three.js**, with GPU physics and GPU ray-traced rendering planned as `TBD` for a future release): the fixed-tick episode loop, Physical System 0 (`ymir-ir@1`), live teleoperation and MCP agents, task/scene/object contracts, extension points, the **Natura-1** policy loop and VLM orchestrator, recording/replay invariants, and end-to-end verification.

## Delivery order and release gates

| Gate | Scope | Acceptance Criteria |
| --- | --- | --- |
| 1. Fixed-tick controller & continuous stepping | Decode policy action blocks and append timed 54-DOF command blocks to a running 600 Hz episode through the robot's executors. | Deterministic PCHIP / T-Canvas target reconstruction, exposure scheduling, and history encoding; replaying issued commands reproduces the trajectory and verdict within `1e-7`. |
| 2. Natura-1 CLI & headless Three.js capture | Bind task prompts, controller profiles, and authenticated WSS endpoints to seeded episodes with portable provenance recordings. | Single world initialization per seed, exact horizon clipping, session release confirmation (`session_ended`), atomic recording output, and nonzero exit on transport faults. |
| 3. Browser Workbench & loopback relay | Share the exact same `Episode`, `TeleopRuntime`, and `Natura1Run` coordinator in-page through the loopback Bun relay. | Identical exposure ticks, action blocks, contacts, and verdicts between CLI and Chromium; full offline drop-to-replay compatibility. |
| 4. Authoring, VLM tools & MCP control | Expose task/scene/object schemas, VLM scene composition and first-frame prompt rewriting, and leased Streamable HTTP MCP control. | Identical task validation and hash resolution across CLI and Workbench; strict operator override (**Stop and take over**) and lapse-gated agent execution. |

## End-to-end check

`bun run sim e2e check` runs a fixed cohort of episodes ([`tests/e2e/cohort.json`](../tests/e2e/cohort.json)), one process per case, and compares each outcome against the tracked per-engine baseline ([`tests/e2e/baseline/`](../tests/e2e/baseline)) within the cohort's physical tolerances (`lengthM: 0.001`, `angleDeg: 2`, `ticks: 60`). [Implementation](../src/host/e2e.ts)

Each case reduces an episode to six ordered SHA-256 digests (`workcell`, `episode`, `issued`, `targets`, `motion`, `contacts`) plus structured `result` metrics:

- **`identical`**: Every digest and result value matches the tracked baseline bit-for-bit.
- **`within`**: Numeric fields with physical units (`…M`, `…Deg`, `…Rad`, `…Tick`, `…Ticks`) lie within the cohort's tolerance while unitless flags, counts, verdicts, and `episode` identity match exactly.
- **`changed` / `unexpected` / `error`**: Exceeds tolerance, ends with a different terminal reason, or fails to execute; `sim e2e check` exits nonzero.

Use `--tier quick` (5 core cases) during iteration and `--tier full --physics mujoco-wasm,mujoco-native` (all 12 cases across both CPU engines) before publishing physics, driver, or teacher changes. `sim e2e calibrate` runs every case twice to verify determinism before writing candidate baselines, and `sim e2e compare BEFORE AFTER` pinpoints the first tick where two runs diverge.

**Performance benchmark.** `bun run sim bench run --out DIR` measures process startup latency, per-tick stage breakdown (`control/drive`, `step`, `measure`, `score/record`) in microseconds, and end-to-end wall time of the longest quick-tier episode; `sim bench report RESULT.json --compare BASE.json` flags median shifts exceeding 5% with non-overlapping rounds. [Implementation](../src/host/bench.ts)

## Episode architecture

The Bun CLI and browser Worker resolve a task JSON and instantiate one seed into a self-contained `EpisodeSpec`: scene ground, object start poses, task prompt, and `horizonTicks`. `Episode.advance` executes the same five stages on every 1/600 s tick:

1. **Control** (`ActionSource.next`): Obtain 54-DOF joint targets for tick `k`.
2. **Drive** (`Executors.drive`): Apply arm/hand admission limits and stream trackers; log admitted targets.
3. **Step** (`Physics.step`): Step MuJoCo from tick `k` to `k + 1` and verify the simulation clock.
4. **Measure** (`Physics.measure`): Read joint angles, object poses/velocities, articulated part states, seam rupture, and robot/table/object contacts.
5. **Observe** (`Scorer.observe`): Evaluate the task's success rule every tick and sample the trajectory every 12 ticks (50 Hz).

For a bounded episode with a judge, `endAfterSuccess` latches the first passing summary after a physics step (tick 1 or later). The episode ends after `settleTicks` more ticks, subject to the original time limit. With `waitForIdle`, the controller must also report `hold` or have no phase. The delay does not restart if the verdict changes. The final verdict still follows the rule, including its `anytime` semantics. Unlimited sessions and replays ignore this option.

![Episode fixed-tick loop, Natura-1 block timeline, and asynchronous live agent loop.](images/episode-loop.svg)

### Independent backend selection

- **Physics (`--physics mujoco-wasm | mujoco-native`)**: `mujoco-wasm` runs in-process in Bun and inside the browser Web Worker. `mujoco-native` runs native Python MuJoCo `4.2.0` in a sidecar process over named pipes ([`scripts/physics_sidecar.py`](../scripts/physics_sidecar.py)), while the host's MuJoCo world mirrors the measured state for kinematics and Jacobian queries. GPU-accelerated batch physics is planned for a future release (`TBD`).
- **Rendering (`Three.js` WebGL / WebGPU)**: All operator Orbit views and calibrated sensor cameras (`Head`, `Wrist L`, `Wrist R`, and T-Canvas `448×384` composites) are rendered by Three.js ([`src/web/view.ts`](../src/web/view.ts)), both in the interactive Workbench and in headless Chromium for CLI camera capture, `Natura-1` rollouts, and headless `TeleopSession` observations. Standalone GPU ray-traced rendering is planned for a future release (`TBD`).

## Two execution profiles

**Interactive & local batch profile (implemented in TypeScript).** Bun and the browser Worker share the simulation core, `ymir-ir@1` compiler, 600 Hz RT kernel, `TeleopRuntime`, and `Natura1Run`. `sim batch` distributes episodes across `--jobs` parallel worker processes (with `--physics` multi-engine agreement reports, `--repeat` for stochastic model policies, `--motion-summary` kinematic statistics, and automatic `HTTP 429` gateway concurrency backoff).

![Interactive runtime layout across Bun and Chromium.](images/local-runtime.svg)

### Live teleoperation and agents

Manual control (`Live`/`Stage` 6-DOF gizmo), scripted teleoperation, the built-in sandboxed Pi agent, and external MCP clients all share [`TeleopController`](../src/task/teleop.ts) and [`TeleopRuntime`](../src/task/manipulation/runtime.ts) over **Physical System 0 (`ymir-ir@1`)**:

- **Hybrid control graphs (`ymir-ir@1`)**: Orthogonal arm motions (`arc`, `direct`, `joint`, wrist orientation constraints, compliance), hand synergies (`pinch`, `tip`, `wrap`, `clasp`, `point`, `hook`, `cup`, `blade`), `while` invariants, and event-driven `on` transitions, authored directly as JSON or synthesized via the sandboxed JS-to-IR DSL ([`src/ir/eval.ts`](../src/ir/eval.ts)).
- **4-pass compiler & 600 Hz RT kernel**: Validates control-flow graphs and units, runs an isolated kinematic and self-collision dry-run, injects safety invariants, and lowers postures through [`posture.ts`](../src/task/manipulation/posture.ts) onto the 600 Hz [`kernel.ts`](../src/task/manipulation/kernel.ts).
- **4 System-0 agent tools**: `observe` (Head + optional Wrist keyframes with calibrated pixel-raycast HUD grid), `compile` (dry-run verification), `exec` (monitored execution with `continue` or `abort` think-time drift policies), and `control` (`stop` or `home`).

#### External agents over MCP

`bun run sim serve`, `bun run dev`, and `bun run sim teleop serve` expose Streamable HTTP MCP at `http://127.0.0.1:<port>/mcp` (`mcpUrl`) and the Markdown operating guide at `http://127.0.0.1:<port>/agent/skill.md` (`skillUrl`). Hosts with MCP disabled (`mcp: 'none'`) return `404` for `/agent/skill.md`. All routes enforce loopback `Host` and `Origin` checks (`403` otherwise). Tool schemas and the `ymir://schema/ymir-ir@1` resource automatically normalize tuple schemas to JSON Schema 2020-12, and `resources/templates/list` returns `{ resourceTemplates: [] }`.

Control of a Workbench tab is governed by a pure three-state lease ([`src/agent/lease.ts`](../src/agent/lease.ts)):

- **`free`** (**Agents allowed**): The first agent tool call acquires control, locks simulation-mutating UI controls, and switches to the Agent workspace.
- **`agent`**: Only the lease holder's calls execute; other agents receive `agent_busy`. Control releases on `release`, session close, or 120 s of inactivity.
- **`operator`** (**Agents held off**): Clicking **Stop and take over** immediately halts both arms and blocks agent calls with `operator_holds_control` until the operator clicks **Hand back** (with a 1 s debounce guard). Any session that loses control without calling `release` is marked lapsed and must complete an `observe` before its next `exec` or `control({ action: "home" })` (`control_lapsed`); `control({ action: "stop" })` is always permitted.

## Task files and agent workflow

A task JSON (`schemaVersion: 1`) specifies `id`, `robot` (`"rokae-wuji"`), `scene` (a named scene in `assets/scenes/`, a relative scene path, or an inline scene), `episodes` (`{ "seeds": [...] }` or per-seed `{ seed, poses, prompt, success }` overrides), an optional `prompt` (up to 4,096 UTF-8 bytes), an optional `success` rule (`settle@1`, `push@1`, `stack@1`, or an extension rule, optionally with `"anytime": true`), and an optional `horizonTicks` (1–144,000 ticks at 600 Hz; default 18,000 = 30 s).

- **Multi-instance scene objects (`asset`, `color`)**: A scene object has a `name` that is unique in its scene (`^[a-z][a-z0-9_]{0,31}$`). An object without `asset` is the catalog object of that name. An object with `asset` is an instance of that catalog object under its own name, so one scene places any number of instances of one catalog object: `{ "name": "red_block" }`, `{ "name": "red_block_2", "asset": "red_block" }`, `{ "name": "marker_cube", "asset": "red_block", "color": "#2f6fed" }`. Rules, `jitterWith`, episode `poses`, contacts, and every per-object list of a recording use the scene `name`; bounds, mass, joints, seams, and affordances come from the `asset` entry in `workcell.objects` (`assetOf`, `instanceEntry` in [`src/sim/contract.ts`](../src/sim/contract.ts)). The optional `color` (`#rrggbb`) recolors the untextured primitive geoms of that instance and preserves each alpha; meshes and textured geoms keep their look. `resolveTask` omits an `asset` that equals the `name`, and rejects an unknown `asset`, an invalid `color`, a repeated `name`, and a `name` that the model gives to a moving part of another object (`<name>_<joint>`). `EpisodeSpec`, `ymir-episode@1`, replay, and playback keep `asset` and `color`, so a recording round-trips losslessly.
- **Scene Builder & Visual Prompt Rewriter**: `sim scene build` and the Workbench Scene Builder compose collision-free tabletop layouts deterministically (`--place`, `--inside`) or via a single-turn Pi VLM planner (`--prompt`), while `sim prompt rewrite` (and the Workbench **Rewrite from view** button) rewrites task instructions grounded in the tick-0 Head camera image.
  Editing an existing task starts from the selected seed's resolved poses (the first seed for CLI `--from`). XY moves and world yaw preserve height, tilt, and joint values and carry `jitterWith` followers rigidly. Moving a follower independently detaches it and seats it on the table if upright with all joints at zero. Rotating a follower in place keeps the link. Cancelled or rejected drags restore the preview without applying a task.
  In Evaluate, a built or saved scene keeps Script debug if it is on, and otherwise opens with Natura-1. **Save** stops a running VLM compose, waits for pending edits, and adds the task to the list only after it loads; a failure keeps the Scene Builder open and shows the error. `buildSandboxTask` fits any typed name to the task `id` pattern and shortens the prompt to 4,096 UTF-8 bytes.
  Multi-instance placement: `nextInstanceName(asset, objects)` names each instance (`red_block`, then `red_block_2`, `red_block_3`, ..., the least free number, within 32 characters). In the Workbench, a click on a catalog card always places one more instance at a free spot and selects it, and a card dropped on the viewport always places one more instance at that point or inside the container under it. Each card shows the live instance count (`×2`), and the placed list and stage bar label instances `<label> #1`, `<label> #2` when the table holds several of one asset. `sim scene build` adds an instance for each further `--place` of a catalog name (the first `--place` of a name that `--from` already holds moves that object), `--objects A,A` asks for two instances, and each repeated catalog name in a VLM `set_scene` plan is one instance (`place_object` with `another: true` adds one).
  Reach zone: `reachZoneOf(ground)` in [`src/scene/builder.ts`](../src/scene/builder.ts) is the tabletop area that the two arms reach: `x` 0.34–0.74 m and `y` ±0.42 m, intersected with the table area inset by 15 mm, or the whole inset table area where the two do not overlap. An object is in the zone when its XY center is. The Workbench draws the zone as a dashed box in the Orbit view while the Scene Builder is open, and never in Head or Wrist views. For the operator the box is only a hint: a catalog click prefers a free spot inside it, a drag, drop, nudge, or rotation may leave it, and an object outside it gets an amber ring and a status note. For an agent the zone is a constraint: `set_scene` and `place_object` move every table placement into it, report the change (`repaired`, `adjusted`), and skip or reject an object when the zone has no free space. An item placed inside a container goes where the container is. The agent reads the zone as `reachZoneM` in its instructions and in `get_scene`. The deterministic `sim scene build` options use the whole table.
- **Catalog objects, articulated parts & seams**: Catalog entries in `assets/objects/` support primitives, textured glTF/OBJ/OpenUSD visual meshes, convex or cell/sector-decomposed collision hulls, container `interiorM` / `interiorRadiusM`, `affordances` (`handle`, `head`), named `sites`, nested `hinge`/`slide` `parts`, and severable `seam` / `blade` constraints. `sim object check` verifies visual-to-collision surface agreement, and `sim scene check` verifies static stability and camera framing at episode start.
- **Built-in teachers & human style**: Teachers register by task ID via `addTaskTeacher` and share [`src/ir/motion.ts`](../src/ir/motion.ts) minimum-jerk combinators and pinch synergies. Passing `--teacher-style human` enables deterministic per-seed tempo variation, arched trajectories, soft landings, and natural idle-arm sway. Teachers run from the CLI (`--policy teacher`) and from page automation (`window.ymir.load(task, seed, 'teacher')`), and a replay drives a teacher's recording again. The Workbench Evaluate workspace offers no teacher: it opens a task with the station's Natura-1 policy, whether or not the task has a success rule. A station without a Natura-1 controller runs under Script debug. A bare scene file also opens under Script debug, and **Exit debug** switches it to Natura-1.

## Robot and appearance

The installation file [`assets/workcell.json`](../assets/workcell.json) defines `rokae-wuji@1` and its `nominal` station (`0.400 m` mount height, `0.500 m` tabletop height, controller `rokae-wuji-joint-pchip@1`). [`assets/robot.json`](../assets/robot.json) defines all arm and hand servo gains, coupled J6/J7 admission limits, 30 Hz / 250 Hz stream trackers, PBR surface `finishes`, and visual-only `drawn` parts (`ymir-drawn@1` dual-quaternion-skinned knitted gloves, dorsal nail plates/screws, link-6 caps, and woven-thread normal map).

- **Visual-mesh split (`visuals.bin` & `parts.bin`)**: Non-colliding visual meshes are separated into `visuals.bin` (`ymir-visuals@1`) while `parts.bin` (`ymir-parts@1`) stores modular MJCF robot and object library parts for fast load-time scene composition in both Bun and the browser Worker.
- **Work surface wood (`assets/looks/`)**: The work surface `table_top` wears the CC0 ambientCG `Wood095` color, roughness, and normal maps ([`assets/looks/UPSTREAM.md`](../assets/looks/UPSTREAM.md)) in the Orbit, Head, and Wrist views alike, so the operator and the policy see the same grain. The Workbench decodes the maps before it builds its first view, and each view owns one material that it keeps across scene changes.
- **Decorative N001 housing**: The operator Orbit view always displays the visual-only `N001` torso/head shell, in the Workbench and in `sim capture --view orbit`; there is no toggle or flag. The Workbench loads the shell before it builds its first view, and reports the error and opens without the shell if loading fails. The shell is excluded from physics collision geometry and is never rendered in Head or Wrist sensor observations.
- **Viewport modes & overlays**: The Orbit view supports `webgpu` (default, with automatic fallback) and `webgl` with GTAO ambient occlusion, plus non-intrusive operator overlays (translucent command ghost, 4-limb tracking-lag activity lanes, and interactive joint gauges) that never enter policy camera exposures.

## Scenes

Scenes live in [`assets/scenes/`](../assets/scenes/) in meters with `+Z` up and the robot base at the origin. `workstation.json` defines the `0.500 m` tabletop with a `3.33 ms` (2-tick) critically damped `solref` contact time constant. Object libraries compile independently of the robot via `bun run prepare:assets` with content-addressed per-object caching under `artifacts/object-cache/.compiled/`.

Both physics hosts ([`src/physics/mujoco.ts`](../src/physics/mujoco.ts) and [`scripts/physics_sidecar.py`](../scripts/physics_sidecar.py)) compose a scene from `robot.xml`, the ground, and one MJCF document per object. `Dynamics.scene` and `Physics.scene` accept catalog names (`string[]`) or `SceneObjectRef` objects (`{ name, asset?, color? }`). Each host unpacks `objects/<asset>.xml` with its meshes and textures once per catalog object. A catalog object under its own name and color is included as its library wrote it. Every other instance gets a generated `objects/__inst_<name>.xml` (`instanceDocument`): only the first instance of an asset in the scene keeps the `<asset>` section, so all instances share one copy of the meshes, textures, and materials; inside `<worldbody>` and `<equality>` the `name`, `body1`, and `body2` attributes that equal the asset name or start with `<asset>_` take the instance name; `mesh=` and `material=` references stay unchanged. Each host binds an instance to the catalog entry of its asset under the instance name, and the scene cache key holds every object's `(name, asset, color)`.

## Extension points

External programs and benchmark suites extend Ymir cleanly without modifying this repository:

- **`addRule(type, rule, goalSchema)`** ([`src/sim/rules/index.ts`](../src/sim/rules/index.ts)): Register custom physical scoring rules and merge TypeScript types via `AddedRules`.
- **`addTaskTeacher(taskId, create)`** ([`src/task/teachers/index.ts`](../src/task/teachers/index.ts)): Register privileged scripted teachers built with `scripted(...)`, `irTeacher(...)`, `Pinch`, and `fingertips`.
- **`YMIR_LIBRARIES`**: Colon-separated library IDs built via `bun run prepare:assets --assets DIR --id NAME`, merged at load time into the station's object catalog in both CLI and Workbench builds.
- **`YMIR_WORKBENCH`**: Path to an entry module bundled into both the Workbench page and Web Worker to register tasks (`addTask`), rule presentations (`addPresentation`), and bilingual strings (`addStrings`).
- **`YMIR_WORKCELL_DIR`**: Override the prepared package directory (defaults to `artifacts/workcell`).

## Natura-1 closed loop

[`Natura1Run`](../src/policy/natura-1/run.ts) coordinates WebSocket inference identically in the Bun CLI and browser Workbench (via the loopback Bearer-injecting relay in [`src/host/gateway.ts`](../src/host/gateway.ts), configured at `~/.config/ymir/natura-1.json` and served at `/natura-1/config` and `/natura-1/models`):

- **Single-view `448×256` Joint PCHIP (`rokae-wuji-joint-pchip@1`)**: Sends tick-0 `head_rgb` JPEG, prompt, and 81-channel anchor (`initial_state` or `initial_command`) encoded with [`assets/controllers/natura-1-training.json`](../assets/controllers/natura-1-training.json). Applies a deterministic 129-tick reply wait, plans and confirms a rest-to-rest quintic entry move, and executes 24-row (480-tick) / 26-row (520-tick) 30 Hz PCHIP blocks with 4 exposures per block (`+120, +240, +360, +480` ticks) and unclamped `history_action`.
- **Multi-camera T-Canvas `448×384` (`tcanvas_rgb` + `block_state`)**: Composites calibrated `448×256` Head RGB above bilateral `224×128` Left/Right Wrist RGB views (with tabletop near-plane and forearm link-5 anti-clipping guards). Supports zero-wait C¹ PCHIP **Sync** rollouts and **2.5 Hz Dual-Phase Async (`--natura-1-mode async`)** rollouts across two interleaved WebSocket sessions (`Phase A` at `0, 480, 960…` ticks and `Phase B` at `240, 720, 1200…` ticks) with causal `prefix_action` knot conditioning.
- **High-level VLM orchestrator (`--orchestrate`)**: [`runPiNatura1Orchestrator`](../src/agent/natura-1-orchestrator.ts) and [`executeNatura1Subtask`](../src/policy/natura-1/orchestrator.ts) drive multi-stage tasks through a persistent multi-turn Pi `AgentSession` planner (preserving prompt KV cache across subtasks) and a multi-frame temporal VLM verifier (`SimTemporalWindow` with `normal` and 12 s `extended` stall-confirmation windows), splicing consecutive `Natura1Run` subtasks seamlessly onto one continuous `Episode` via `createOffsetEpisodeHost`.

## Recording and replay

Every completed run writes an atomic `ymir-episode@1` JSON recording containing `spec`, `workcell`, `policy`, optional `physics`, optional `gloveGrip`, optional `goal`, optional `natura-1` session provenance (model ID, session ID, geometry SHA-256, exposure JPEGs, raw `8×81` actions, `history_action`, `prefix_action`, and per-block `requestMs`), sparse `issued` commands, 50 Hz `samples`, `contacts`, and `result`. `bun run sim replay` and Workbench drop-to-replay re-execute the recorded commands through the recorded workcell and verify trajectory and contact agreement within `1e-7`.

An early stop sets the recorded horizon to the final tick and includes its sample and measured joints. A Natura-1 host can report `done` before the requested tick. The runner discards unused captures, closes each active session with `end_session`, and keeps only blocks and target rows that started before the stop. A reply wait leaves the previous block's end unchanged. A stop before block zero can leave just the initial wait or a partial entry. Replay uses the recorded horizon and issued commands without evaluating a new stop condition.

## Physical validation

- **Wuji Hand 2.1 MIT execution (`wuji-v2-mit@1`)**: 250 Hz constrained third-order reference tracking with discrete braking bounds and MIT position-velocity servoing capped at URDF joint effort limits ([`src/robot/wuji.ts`](../src/robot/wuji.ts)).
- **Elliptic friction impedance (`impratio = 100`) & bilateral hand collision**: Prevents grasped objects from creeping under sustained tangential load while allowing natural slip above physical grip limits, with torsional fingertip contact (`condim 4`) and inter-hand collision enabled on `rokae-wuji@1`.
- **`--glove-grip` presets**: High-friction (`high`, `strong`, or custom `SLIDE,TORSION,ROLL`) `condim 6` hand-object contact presets recorded in `ymir-episode@1` for exact replay ([`src/physics/glove-grip.ts`](../src/physics/glove-grip.ts)). `sim run`, `batch`, `capture`, `serve`, and the Workbench page (`?gloveGrip=`) default to `high` on `mujoco-wasm`, and to `off` where `--physics` names another engine. `off` keeps the package friction. An episode opened through the API without a grip has none, and `sim e2e` and `sim bench` pass `--glove-grip off` so that `mujoco-wasm` and `mujoco-native` run the same contact model.
