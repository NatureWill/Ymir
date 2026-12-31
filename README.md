# Ymir — Physics Simulation for Robot Manipulation

Ymir is an open-source physics simulation platform for bimanual dexterous robot manipulation, licensed under [Apache-2.0](LICENSE). Its nominal workcell pairs dual 7-DOF ROKAE AR5-5-08 arms with dual 20-DOF Wuji Hand 2.1 dexterous hands and calibrated head and eye-in-hand wrist cameras. Given actuator commands, Ymir computes how the robot and objects move, what the cameras observe, and whether a task succeeds from measured physical contact and motion.

The workcell runs identically from a Bun CLI and a browser Workbench: both execute the same fixed-tick 600 Hz simulation loop, MuJoCo physics model, and Three.js sensor and operator views. GPU-accelerated physics and GPU ray-traced rendering are planned for a future release (`TBD`). [中文架构说明](README.zh-CN.md)

## Architecture

An episode has two halves:

- **Execution** owns the 600 Hz simulation clock. The episode runner advances fixed ticks, the controller issues 54-DOF joint targets, the robot's executors apply admission envelopes and stream trackers to produce actuator commands, and the task scorer judges measured motion and contact.
- **World** answers with MuJoCo physics (`mujoco-wasm` in-process/browser or `mujoco-native` sidecar) and Three.js rendering (`WebGL` / `WebGPU`, providing unified Head, Wrist, and Orbit views).

A recording (`ymir-episode@1`) captures issued actions, sampled state, contact transitions, and the terminal verdict for deterministic replay. Privileged teachers share deterministic algebraic motion combinators ([`src/ir/motion.ts`](src/ir/motion.ts)). Operators (via the `Live`/`Stage` remote), built-in Pi agents, and external MCP agents direct the hands by compiling [`ymir-ir@1`](src/ir/schema.ts) hybrid control graphs (or sandboxed JS scripts) through a 4-pass compiler onto the 600 Hz real-time kernel. Remote **Natura-1** physical foundation model policies stream action blocks over WebSocket (in single-view `448×256` PCHIP or multi-camera T-Canvas `448×384` Sync / 2.5 Hz Dual-Phase Async modes, optionally driven by the Pi high-level VLM orchestrator). Embedding repositories (such as [`ymir-tasks`](https://github.com/NatureWill/ymir-tasks)) extend Ymir with custom rules, teachers, scenes, and object libraries without modifying this repository.

![Execution sends 54-DOF joint targets to World (MuJoCo + Three.js, with GPU physics and GPU rendering TBD) and receives measurements, contacts and Head plus Wrist camera images.](docs/images/architecture.svg)

| Directory | Runs in | Owns |
| --- | --- | --- |
| [`src/sim`](src/sim) | Bun and Worker | Fixed-tick 600 Hz episode runner, scenes, episode spec, scoring rules, action sources, measurements, and `ymir-episode@1` recording format. |
| [`src/ir`](src/ir) | Bun and Worker | Physical System 0: [`ymir-ir@1`](src/ir/schema.ts) hybrid control graph schema, 4-pass [compiler](src/ir/compiler.ts), sandboxed [JS-to-IR frontend](src/ir/eval.ts), legacy lowering, and deterministic [`ir/motion`](src/ir/motion.ts) combinators. |
| [`src/task`](src/task) | Bun and Worker | Task resolution, seeded episode assembly, built-in teachers, 600 Hz [RT kernel](src/task/manipulation/kernel.ts), [posture refraction](src/task/manipulation/posture.ts), and shared [TeleopRuntime](src/task/manipulation/runtime.ts). |
| [`src/physics`](src/physics) | Bun and Worker | Physics adapter (`mujoco-wasm` default, `mujoco-native` sidecar alongside Bun) and glove-grip contact presets (`high` by default on `mujoco-wasm`). |
| [`src/robot`](src/robot) | Bun and Worker | ROKAE arm and Wuji Hand 2.1 executors (admission projector and 30 Hz / 250 Hz stream trackers). |
| [`src/policy/remote-policy`](src/policy/remote-policy) | Bun and Browser | Remote policy (**Natura-1** by default) session coordinator, brand and controller-profile registry, PCHIP and T-Canvas `448×384` Sync / Dual-Phase Async controllers, temporal subtask runner, wire codec, transport, and trace validation. |
| [`src/agent`](src/agent) | Bun and Browser | Shared 4 System-0 tools (`observe`, `compile`, `exec`, `control`), MCP Streamable HTTP server & control lease, Pi teleop extension, and Pi high-level VLM orchestrator for Natura-1. |
| [`src/vlm`](src/vlm) | Bun and Browser | Unified OpenAI-compatible VLM configuration, model discovery, role routing (`agent`, `scene`, `rewrite`), scene composer, and first-frame visual prompt rewriter. |
| [`src/web`](src/web) | Chromium | Workbench UI, floating Task & Scene Builder dock, unified `Live`/`Stage` remote, Agent workspace, Natura-1 orchestrator timeline, Three.js Orbit/Head/Wrist views, and Web Worker. |
| [`src/host`](src/host) | Bun | `sim` CLI, real-time teleoperation daemon (with headless Three.js camera rendering), loopback server, Natura-1 & VLM relays, batch runner, benchmark, and end-to-end verification suite. |

See [Architecture & Design](docs/initial-design.md) for detailed timing, contracts, and extension points.

## Quick Start

From the checkout root, run [`./scripts/setup.sh`](scripts/setup.sh) once, then start the Workbench. On macOS with Homebrew, `setup.sh` installs any missing `git`, `git-lfs`, `bun`, and `uv` tools automatically; on Linux, install those prerequisites first (`uv` automatically provisions Python 3.12). Install Chrome or Chromium (or set `CHROME_BIN`) for the Workbench and headless camera capture (`sim capture`, `sim teleop`, `sim prompt rewrite`, and `sim run --policy natura-1`).

```sh
./scripts/setup.sh
bun run dev
```

`setup.sh` pulls the Git LFS hardware archive (`assets/hardware/dex-rokae-wuji-urdf-20261124.zip`), installs locked Python (`uv`) and JavaScript (`bun`) dependencies, compiles the `nominal` ROKAE-Wuji workcell package and built-in object library under `artifacts/workcell/`, builds the browser bundle, validates `examples/push.json`, and runs `examples/drop.json`. Open the printed loopback URL in Chrome or Chromium.

### Record and Replay an Episode

```sh
bun run sim run examples/push.json --policy teacher --record artifacts/first-push.json
bun run sim replay artifacts/first-push.json
```

Use `--teacher-style human` for seeded human-like motion pacing, arched trajectories, and natural idle-arm sway:

```sh
bun run sim run examples/stack-three.json --policy teacher --teacher-style human --time-limit 10
```

### Stop on Success

In Workbench **Run Settings**, **Stop on success** is on by default. It ends a scored evaluation as soon as the rule passes. The browser remembers your choice. Export and replay use the actual run length.

For full episodes in `sim run` and `sim batch`, Natura-1 stops on success by default. Other policies run to the time limit. Use `--end-after-success 0` to stop immediately or supply a delay in simulation seconds. A CLI teacher also finishes its movement before stopping. Use `--end-after-success off` to disable this behavior. Omit the option for partial runs with `--ticks`.

### Physics Engines & Glove Grip

By default, episodes run on `mujoco-wasm`. Pass `--physics mujoco-native` on non-model runs to step native Python MuJoCo (`4.2.0`) in a sidecar process, or cross-check a recording across engines:

```sh
bun run sim run examples/push.json --policy teacher --physics mujoco-native --record artifacts/push-native.json
bun run sim replay artifacts/push-native.json --physics mujoco-wasm
```

On `mujoco-wasm`, runs, batches, captures, `serve`, and the Workbench page use the `high` glove grip by default. The grip raises hand-object contact friction with `condim 6` and noslip iterations, and the recording keeps it. Pass `--glove-grip strong` or `--glove-grip SLIDE,TORSION,ROLL` (or `?gloveGrip=` in the Workbench URL) to choose another grip, and `--glove-grip off` (`?gloveGrip=off`) to keep the package friction:

```sh
bun run sim run examples/push.json --policy teacher --record artifacts/push-grip.json
bun run sim run examples/push.json --policy teacher --glove-grip off --record artifacts/push-plain.json
```

Only `mujoco-wasm` applies a glove grip. A command whose `--physics` names `mujoco-native` defaults to `off` for all its engines, and refuses an explicit grip. `sim e2e` and `sim bench` always run with `--glove-grip off`, so their two engines stay comparable.

### Tasks, Scenes, Captures & Embedding Libraries

Inspect schemas, scenes, rules, and object collision alignment directly from the CLI:

```sh
bun run sim help
bun run sim schema
bun run sim inspect
bun run sim scene list
bun run sim rule list
bun run sim object check blue_block
bun run sim scene check examples/stack.json
bun run sim capture examples/stack-three.json --policy teacher --ticks 600 --view orbit --out artifacts/orbit-600.png
```

To load external object libraries (such as an external task repository prepared with `bun run prepare:assets --assets DIR --id NAME`), pass `YMIR_LIBRARIES`:

```sh
YMIR_LIBRARIES=my_objects bun run dev
```

## Run a Natura-1 Policy

Configure the remote **Natura-1** WebSocket gateway once with a local Bearer key file. `configure` verifies the key against `GET /v1/models` and stores only the gateway origin and key-file path in `~/.config/ymir/natura-1.json`:

```sh
bun run sim configure --natura-1-origin "wss://your-natura-1-gateway.example" --key-file ~/.config/ymir/natura-1.key
bun run sim models
bun run sim run examples/remote-policy-push.json --policy natura-1 --model natura-1-base --record artifacts/natura-1-push.json
bun run sim replay artifacts/natura-1-push.json
```

For T-Canvas `448×384` multi-camera (`head` + bilateral `wrist`) `block_state` checkpoints, pass `--natura-1-mode async` to enable **2.5 Hz Dual-Phase Async** inference (`P=2` interleaved WebSocket sessions with causal `prefix_action` splicing; single-view `448×256` models automatically fall back to `sync`).

### High-Level VLM Orchestrator for Natura-1

Configure an OpenAI-compatible VLM endpoint once via `sim configure vlm` (or environment variables `YMIR_VLM_BASE_URL`, `YMIR_VLM_MODEL`, `YMIR_VLM_KEY_FILE` / `YMIR_VLM_API_KEY`):

```sh
bun run sim configure vlm --base-url https://api.openai.com/v1 --model gpt-4o --key-file ~/.config/ymir/vlm.key
bun run sim configure vlm test
```

Add `--orchestrate` to `sim run` or `sim batch` (or enable **VLM orchestrator** under **Natura-1** in the Workbench) to decompose long-horizon multi-stage tasks into atomic subtasks monitored by a multi-frame temporal VLM verifier:

```sh
bun run sim run examples/stack-three.json --policy natura-1 --model natura-1-tcanvas \
  --orchestrate --record artifacts/orchestrated-stack.json
bun run sim batch examples/remote-policy-push.json --policy natura-1 --model natura-1-tcanvas \
  --jobs 4 --out artifacts/natura-1-batch
```

## Live Teleoperation, Scene Builder & External MCP Agents

Start the Workbench server to use interactive **Evaluate**, **Teleop** (`Live` & `Stage` 6-DOF gizmo + `ymir-ir@1` compiler), **Scene Builder** (3D drag-and-rotate object placement, VLM one-sentence scene composition, and first-frame visual prompt rewriting), and **Agent** workspaces. The Workbench lists the stacking examples (`stack-blocks`, `stack-three-blocks`, and `stack-blocks-in-order`) and opens any other task JSON from a file. **Evaluate** runs a task with Natura-1, or with joint targets under the Inspector's **Script debug**. Scripted teachers run from the CLI (`--policy teacher`), and **Replay** plays their recordings:

```sh
bun run sim serve
```

`sim serve` and `sim teleop serve` expose a loopback Streamable HTTP **MCP** server at `mcpUrl` (`http://127.0.0.1:<port>/mcp`) and a self-contained skill guide at `skillUrl` (`http://127.0.0.1:<port>/agent/skill.md`). Any MCP-compatible coding or robotics agent (such as Claude Code, Codex CLI, or Cursor) can drive the robot live while the Workbench locks operator simulation controls and offers one-click **Stop and take over**:

```sh
bun run sim teleop skill > SKILL.md
```

## Verification

Ensure Chrome or Chromium is installed (or set `CHROME_BIN`), then run:

```sh
bun run check
bun run test
bun run test:browser
bun run sim e2e check --tier full --physics mujoco-wasm,mujoco-native --out artifacts/e2e-full
```

Use `bun run test:changed --dry-run` to preview the tests selected for your branch and local edits, including untracked files. Omit `--dry-run` to run them. The comparison starts at the merge base with local `main`, or at `HEAD` when that base is unavailable. Shared code and unmapped files trigger the full Bun and Python suites. Workbench changes also select browser tests.

`bun run test:browser` runs four suites in parallel. Failed suites keep their captures under `artifacts/*-acceptance-*`. Set `YMIR_KEEP_ARTIFACTS=1` to keep successful captures too.

## License & Notices

Ymir is licensed under the [Apache License, Version 2.0](LICENSE). Bundled robot and camera component provenance and upstream license notices are documented in [`assets/hardware/notices/`](assets/hardware/notices/) and [`assets/housing/UPSTREAM.md`](assets/housing/UPSTREAM.md). The CC0-1.0 work-surface wood textures are documented in [`assets/looks/UPSTREAM.md`](assets/looks/UPSTREAM.md).
