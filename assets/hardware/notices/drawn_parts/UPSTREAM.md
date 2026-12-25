# Drawn Robot Parts Beyond the URDF

Visual-only attachments worn by the robot and referenced under `drawn` in `assets/robot.json`: dual-quaternion-skinned knitted gloves for both Wuji Hand 2.2 hands, dorsal fingertip plates and screws, and anodized link-6 end caps.

## `assets/hardware/rokae-wuji-drawn.npz`

- Generated deterministically by `scripts/build_drawn_parts.py` from `assets/hardware/n001-fixed-wuji-v22-20261223.zip` (`ymir-drawn@1` format, SHA-256 `618e28cdf7b117652ad3bc7706c0708c398da477d71d50f80069af1f4e051153`).
- Each glove is extracted from a 1 mm signed distance field around the 21 hand links, palm/finger covers, and 5 tactile fingertip frames (`*_tip_sensor_frame`), weighted to up to four bones per vertex for dual-quaternion skinning. Plates, screws, and link-6 caps (`18.6 mm` radius, `1.8 mm` thickness) are procedural meshes in link-local frames.

## `assets/hardware/glove-knit-normal.png`

- A `256 × 256` tangent-space woven-thread normal map (`ddb10138aea662c0ceab6b0db19908dd08e7e9fbaaaf1545c75321a7e46de5f7`).

## `assets/hardware/n001-chest-logo.png`

- A `1024 × 256` sRGB chest wordmark texture (`e653c1f703301eaadd1449959516f78051409723851bd265f977ebcdc030c20e`) clamped across the front chest enclosure panel (`demo_shell_body_front`).

## License & Scope

- Distributed with Ymir under Apache-2.0 alongside the Wuji Hand 2.2 MIT notice (`wuji_v2/LICENSE`).
- Visual-only attachments (`rokae-wuji-drawn.npz`): physics collision uses the rigid link, cover, tactile pad, and 80 enclosure convex hulls compiled into the workcell package.
