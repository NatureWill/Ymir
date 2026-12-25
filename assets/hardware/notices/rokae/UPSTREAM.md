# ROKAE AR5-5-08 & Fixed Stand Enclosure Provenance

The bilateral ROKAE AR5-5-08 arm kinematic descriptions (`armL_base`, `armL_l1`..`armL_l7`, `armL_flange` and `armR_base`, `armR_l1`..`armR_l7`, `armR_flange`) and link collision meshes originate from ROKAE's `rokae_description` ROS package (version `0.0.4`) and retain their vendor terms (`LICENSE`), with meshoptimizer-simplified Lite `.obj` visual surfaces.

## Wrist Payload & Spacer Alignment

- Each seven-part bilateral wrist flange kit (`{left,right}_step_part_00`..`06` and `{left,right}_step_hand_assembly`) includes measured adapter, spacer, and fastener group inertias totaling `923.15 g` per flange (`armL_flange` / `armR_flange` subtree mass with Wuji Hand 2.2).
- `left_step_part_05` applies a `+90°` rotation about local `Z` so its oblong openings align with the hand mounting base while preserving the `5.0 mm` bearing separation.

## Fixed Stand Four-Piece Enclosure

- `torso_link` combines the 57 fixed-stand structural parts (`stand_000`..`stand_056`) with the four-panel torso and head enclosure (`demo_shell_body_front`, `demo_shell_body_rear`, `demo_shell_head_front`, `demo_shell_head_rear`), carrying the measured `2.06 kg` combined enclosure inertia (`fixed_shell_inertia.csv`), 80 sector-decomposed convex collision hulls (`meshes/collision/demo_shell/*.obj`), and the chest wordmark texture (`assets/hardware/n001-chest-logo.png`, SHA-256 `e653c1f703301eaadd1449959516f78051409723851bd265f977ebcdc030c20e`, distributed under Ymir's Apache-2.0 license).
