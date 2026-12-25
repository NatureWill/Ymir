# Orbbec Gemini 336 Head Camera Assembly

- Upstream camera description & optical frames: `OrbbecSDK_ROS2` (commit `549965ccbcc616a98574a89179878bf7acb2867c`, `orbbec_description/urdf/gemini_335_336.urdf.xacro`)
- License: Apache-2.0; see `ORBBEC_LICENSE`

## Optical Datum & Assembly 1 Mounting Geometry

- Optical offsets follow the [Orbbec Gemini 330 Series Datasheet V1.8](https://orbbec-debian-repos-aws.s3.amazonaws.com/product/Gemini%20330%20series%20Datasheet-V1.8.pdf) (pages 13–14, 39–42): depth-to-RGB `(14, 0, 2.02)` mm in optical axes and rear-M3-midpoint-to-RGB `(27.79, 11, 0)` mm in body axes (`(17.89, 11, 12.5)` mm from bottom screw frame).
- The Assembly 1 narrow head bracket (`head_camera_bracket_link`) mounts the camera at a 50° downward pitch, lowering the camera chain by `2.0 mm` relative to the earlier bracket (`world_to_head_camera_mount` Z `0.84489050479204 m`) so the Gemini 336 visor sits centered in the head enclosure aperture.
- At the `nominal` station (`0.400 m` mount height), the calibrated `head_camera_color_optical_frame` sits at `[0.0858630677, 0.011, 1.2392208148] m` in world coordinates.
