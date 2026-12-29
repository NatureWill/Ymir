# Drawn Robot Parts Beyond the URDF

Visual-only attachments worn by the robot and referenced under `drawn` in `assets/robot.json`: dual-quaternion-skinned knitted gloves for both hands, dorsal fingertip plates and screws, and anodized link-6 end caps.

## `assets/hardware/rokae-wuji-drawn.npz`

- Generated deterministically by `scripts/build_drawn_parts.py` from `assets/hardware/dex-rokae-wuji-urdf-20261124.zip` (`ymir-drawn@1` format, SHA-256 `b9ba0bceb868de88564adcf5b7173dc92b672eaa16134a730197b38c7bde62af`).
- Each glove is extracted from a 1 mm signed distance field around the 21 hand links and covers, weighted to up to four bones per vertex for dual-quaternion skinning. Plates, screws, and link-6 caps (`18.6 mm` radius, `1.8 mm` thickness) are procedural meshes in link-local frames.

## `assets/hardware/glove-knit-normal.png`

- A `256 × 256` tangent-space woven-thread normal map (`ddb10138aea662c0ceab6b0db19908dd08e7e9fbaaaf1545c75321a7e46de5f7`).

## License & Scope

- Distributed with Ymir under Apache-2.0 alongside the Wuji Hand 2.1 MIT notice (`wuji_v2/LICENSE`).
- Visual-only: physics collision continues to use the rigid link and cover convex hulls compiled into the workcell package.
