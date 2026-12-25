# Orbbec Gemini 336 Head Camera Assembly

- Upstream camera description & meshes: `OrbbecSDK_ROS2` (commit `549965ccbcc616a98574a89179878bf7acb2867c`, `orbbec_description/urdf/gemini_335_336.urdf.xacro`)
- License: Apache-2.0; see `ORBBEC_LICENSE`

## Optical Datum & Mounting Geometry

- Optical offsets follow the [Orbbec Gemini 330 Series Datasheet V1.8](https://orbbec-debian-repos-aws.s3.amazonaws.com/product/Gemini%20330%20series%20Datasheet-V1.8.pdf) (pages 39–42): depth-to-RGB `(14, 0, 2.02)` mm in optical axes and rear-M3-midpoint-to-RGB `(27.79, 11, 0)` mm in body axes (`(17.89, 11, 12.5)` mm from bottom screw frame).
- The head bracket mesh (`gemini336_head_bracket_20261016.stl`, SHA-256 `1eb030c79edc1f460195b4fc8a0215282208bcfc6f98db481212d0878cb65157`) mounts the camera at a 50° downward pitch with 45 mm rear M3 hole spacing and 130 mm bilateral arm mounting-plane spacing.
- At the nominal station (`0.400 m` mount height), the calibrated `head_camera_color_optical_frame` sits at nominal world coordinates derived from this rigid assembly.
