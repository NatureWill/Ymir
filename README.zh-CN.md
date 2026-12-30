# Ymir 架构与使用说明

Ymir 是面向双臂灵巧手桌面操作任务的开源物理仿真平台（[Apache-2.0](LICENSE)）。默认工位 `nominal` 由双臂 7 自由度 ROKAE AR5-5-08 机械臂、双手 20 自由度 Wuji Hand 2.1 灵巧手以及标定后的头部（Head）与眼在手腕部（Wrist）RGB 相机组成。当前第一版聚焦 **MuJoCo + Three.js** 跨平台技术栈；GPU 并行物理仿真与 GPU 光线追踪渲染将在后续版本发布（`TBD`）。[English README](README.md) · [详细架构与契约设计](docs/initial-design.md)

![Execution ⇄ World · Episode runner → Recording → Controller (ir/motion & ymir-ir@1 → 600 Hz kernel) · Agent / Live-Stage Remote ⇄ Controller ⇄ Natura-1 policy](docs/images/architecture.svg)

## 核心架构职责

一次 Episode 由两部分协同完成：**Execution** 掌握 600 Hz 固定仿真时钟、控制器与判分规则；**World** 通过 MuJoCo 物理引擎与 Three.js 渲染器计算机器人和物体的真实运动及相机观测。

| 模块 | 职责说明 | 代码位置 |
| --- | --- | --- |
| Episode runner | 持有 600 Hz 固定 tick 时钟，严格按 `control → drive → step → measure → score` 顺序推进，管理单局生命周期与采样。 | [`src/sim/episode.ts`](src/sim/episode.ts) |
| Controller & IR | 将策略输出转换为带生效 tick 的 54 自由度具名关节目标。支持保持姿态、动作脚本、回放、基于确定性运动组合子 [`ir/motion`](src/ir/motion.ts) 的 Teacher、基于 [`ymir-ir@1`](src/ir/schema.ts) 4-pass 编译器与 600 Hz 实时内核的遥操作/Agent 控制，以及远端 **Natura-1** 物理世界通用基础模型策略（含高层 VLM 编排器）。 | [`src/ir`](src/ir) · [`src/task/manipulation`](src/task/manipulation) · [`src/policy/natura-1`](src/policy/natura-1) |
| Executors | 模拟真实机器人驱动层的准入投影（关节限位与 J6/J7 耦合多边形）及三阶轨迹跟踪器（机械臂 30 Hz 流跟踪、灵巧手 250 Hz `wuji-v2-mit@1` MIT 伺服）。 | [`src/robot`](src/robot) |
| Task scorer | 仅根据实测物体运动、姿态与接触状态判定成败。内置 `settle@1`、`push@1` 与 `stack@1`；外部任务库可通过 `addRule` 扩展新规则。支持 `anytime` 首次达标锁存。 | [`src/sim/rules`](src/sim/rules) |
| Physics | 执行步进并返回实测关节角、物体位姿与接触拓扑。默认使用进程内/浏览器 Worker 内的 `mujoco-wasm`，CLI 同时支持旁路原生 `mujoco-native`（GPU 物理后端 `TBD`）。`mujoco-wasm` 下 `run`、`batch`、`capture`、`serve` 与 Workbench 页面默认启用 `high` 手套抓握摩擦（`--glove-grip` / `?gloveGrip=`），传 `off` 可恢复资产包原始摩擦；`--physics` 含 `mujoco-native` 时默认 `off`，显式指定抓握摩擦则会被拒绝。 | [`src/physics`](src/physics) · [`src/host/sidecar.ts`](src/host/sidecar.ts) |
| Renderer | 基于同一 tick 的几何与双四元数蒙皮（织物手套 + 法线贴图）位姿渲染统一的 Orbit 操作视角、Head 相机与左右手 Wrist 相机画面（GPU 光追后端 `TBD`）。桌面 `table_top` 在所有视角下使用同一套 CC0 ambientCG `Wood095` 木纹贴图（[`assets/looks/UPSTREAM.md`](assets/looks/UPSTREAM.md)）。 | [`src/web/view.ts`](src/web/view.ts) · [`src/render`](src/render) |
| Recording & Replay | 以 `ymir-episode@1` 格式原子保存下发动作、采样状态、接触事件、引擎与控制器溯源及最终判定，支持跨 CLI 与浏览器离线确定性回放。 | [`src/sim/recording.ts`](src/sim/recording.ts) |
| Agent · MCP · VLM | 内置沙箱 Pi Agent、外部 MCP Server（`/mcp` + 控制权租约锁与一键接管）、3D 场景自由搭建（Scene Builder）与首帧看图指令改写（Prompt Rewriter）。 | [`src/agent`](src/agent) · [`src/vlm`](src/vlm) · [`src/host/agent-host.ts`](src/host/agent-host.ts) |

## 快速上手

在仓库根目录执行一次初始化脚本，即可拉取 Git LFS 硬件资产、安装锁定依赖、编译 `nominal` 工位包与内置物品库，并完成自检：

```sh
./scripts/setup.sh
bun run dev
```

打开终端输出的本机地址，即可在浏览器 Workbench 中体验：

- **任务与场景搭建（左侧面板）**：切换内置叠放任务（`stack-blocks`、`stack-three-blocks`、`stack-blocks-in-order`）或导入的任务 JSON、编辑任务指令（支持基于首帧视觉的 VLM 看图改写），或进入 **Scene Builder** 从资产库点选/拖拽/旋转物品、用一句话让 VLM 自动组合桌面场景。
- **评测（Evaluate）**：使用 `Natura-1`（支持 **VLM orchestrator** 高层长程任务拆解与多帧时序校验）运行任务，或在 Inspector 的 **脚本调试** 中下发关节目标，查看实时关节误差轨道与推理延迟并导出录制文件。脚本化 Teacher（`baseline` 与拟人化 `human` 风格）通过 CLI `--policy teacher` 运行，其录制文件可在 **回放（Replay）** 中打开。
- **遥控（Teleop）**：通过 `Live` / `Stage` 双模式 6-DOF 交互手柄与手部解剖示意面板直接操控或编排多阶段 `ymir-ir@1` 控制图。
- **Agent 与外部 MCP 接入**：既可在浏览器内直接运行沙箱 Pi Agent，也可将 `bun run sim serve` 输出的 `mcpUrl` 与 `skillUrl` 配置给任意支持 Streamable HTTP MCP 的外部 Agent（如 Claude Code、Codex CLI 等）。外部 Agent 控机期间界面自动锁定仿真变更控件，点击 **停止并接管** 即可随时刹停双臂并收回控制权。

## Natura-1 策略与高层编排接入

1. **配置 Natura-1 网关**（仅保存网关地址与本地密钥文件路径至 `~/.config/ymir/natura-1.json`）：

```sh
bun run sim configure --natura-1-origin "wss://your-natura-1-gateway.example" --key-file ~/.config/ymir/natura-1.key
bun run sim models
bun run sim run examples/remote-policy-push.json --policy natura-1 --model natura-1-base --record artifacts/natura-1-push.json
```

2. **配置统一 OpenAI 兼容 VLM 端点并启用高层编排（`--orchestrate`）**：

```sh
bun run sim configure vlm --base-url https://api.openai.com/v1 --model gpt-4o --key-file ~/.config/ymir/vlm.key
bun run sim run examples/stack-three.json --policy natura-1 --model natura-1-tcanvas \
  --orchestrate --record artifacts/orchestrated-stack.json
```

## 外部任务集扩展

Ymir 将通用仿真内核与具体评测任务集解耦。外部任务仓库（如 [`ymir-tasks`](https://github.com/NatureWill/ymir-tasks)）无需修改本仓库代码，即可通过 `bun run prepare:assets --assets DIR --id NAME` 编译独立物品库，并通过 `YMIR_LIBRARIES` 与 `YMIR_WORKBENCH` 注入自定义物体、场景、判分规则、Teacher 及多语言界面文案。详见 [扩展点说明](docs/initial-design.md#extension-points)。
