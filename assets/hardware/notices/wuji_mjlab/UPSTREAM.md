# Wuji Hand 2.2 Passive Joint Losses

- Upstream: `wuji-technology/wuji-mjlab` (commit `5bf954a0801990651af633b61b4137b60f40ab1d`, `src/wuji_mjlab/tasks/pen_spin/config/wuji_hand2/hand2_constants.py` and `src/wuji_mjlab/assets/robots/wuji_hand2/description.py`)
- License: Apache-2.0; see `LICENSE` and `NOTICE`

The 40 passive hand joint parameters (`dampingNmSPerRad`, `frictionlossNm`, and `armatureKgM2` in `assets/robot.json` and `hand_joint_losses.csv`) map the 20 calibrated right-hand Wuji Hand 2 coefficients to `{l,r}_*` Hand 2.2 joint names, with symmetric bilateral estimates for the 20 left-hand joints.
