# Contributing & Agent Guide for Ymir

## Documentation & Localization

- Write repository documentation, identifiers, code comments, commit messages, and pull request titles in English.
- Give each fact one home. [README](README.md) owns project positioning, setup, and everyday usage. [Architecture & design](docs/initial-design.md) owns component contracts, timing semantics, extension points, and end-to-end verification. Update the owning document whenever its contract changes.
- Keep browser interface strings synchronized across shared English and Chinese locale resources (`src/web/locale.ts`).
- Document commands only after verifying them from the documented entry point.

## Where Things Live

- Ymir holds the simulation core, the dual-arm ROKAE-Wuji workcell (`nominal`), the Three.js Workbench and headless camera views, the `ymir-ir@1` Physical System 0 compiler and 600 Hz RT kernel, the MCP and Pi agent bridges, the `Natura-1` policy coordinator, the extension registries, and minimal built-in example tasks.
- Task suites, custom objects, domain scenes, custom success rules, task-specific teachers, and localized Workbench strings belong in embedding repositories (such as [`ymir-tasks`](https://github.com/NatureWill/ymir-tasks)), registered through Ymir's [extension points](docs/initial-design.md#extension-points) without modifying Ymir itself.
- Describe each robot installation once, as a workcell profile (`workcells/<profile>/profile.json`, `robot.json`, and `stations.json`). Its geometry, finishes, dual-quaternion-skinned gloves, and calibrated cameras are compiled into its workcell package.
- Name the remote policy `remote-policy` in source paths, identifiers, and module names. Take every public name (CLI options, routes, recording keys, UI labels) from the brand in `src/policy/remote-policy/registry.ts`, which defaults to `Natura-1`.
- Setup and default tests require only tools every contributor can run locally (Git, Git LFS, Bun, `uv`, and Chrome/Chromium for browser tests).

## Development

- Implement the smallest change that delivers the requested behavior and reuse existing abstractions.
- Validate models, commands, and recordings at the boundary where they enter the system; inside that boundary, rely on established types and invariants.
- Use **Bun** as the sole JavaScript/TypeScript runtime for dependency installation, scripts, tests, and builds. Use strict TypeScript for the browser and **`uv`** for Python asset-compilation and `mujoco-native` environments. Update lockfiles (`bun.lock`, `uv.lock`) alongside manifest changes.
- Expose user operations through the CLI (`bun run sim ...`) before adding GUI controls. Use identical task files, validation rules, and operation semantics at both entry points. Keep machine-readable JSON results on `stdout` and diagnostics on `stderr`.
- Keep physics, control, scheduling, task scoring, rendering, and recording independently usable.

## Simulation & Data Invariants

- Advance physics on fixed 600 Hz simulation ticks. Schedule control, sensors, and scoring against those ticks; playback speed and display refresh affect presentation only.
- Keep commanded targets, measured state, policy observations, and privileged diagnostics distinct. Drive actuators through their physical limits and trackers. Score manipulation strictly from measured motion and contact.
- Tie each sensor observation to its simulation tick and calibrated camera. Keep viewport navigation, decorative housing, and debug overlays outside policy observations.
- Record asset and engine versions, solver settings, calibration, resolved configuration, and episode spec in `ymir-episode@1`. Commit completed recordings atomically.

## Verification

- Run `bun run check` and `bun run test` for every change, and `bun run test:browser` for any change affecting the Workbench, Three.js views, `Natura-1` browser transport, or MCP/agent UI.
- Run a single Bun test file with a leading `./` (`bun test ./tests/<file>.test.ts`) so substring filtering does not match sandbox symlinks under `artifacts/`.
- For changes that can alter what an episode computes (physics, timing, scoring, drivers, or teachers), run `bun run sim e2e check --tier full --physics mujoco-wasm,mujoco-native --out artifacts/e2e-check` against `tests/e2e/baseline/`.
- For changes that can alter stepping performance, measure before and after on the same machine with `bun run sim bench run --out artifacts/bench-run` and `bun run sim bench report`.
- Keep local benchmark traces, captures, and generated datasets under `artifacts/` (untracked).
