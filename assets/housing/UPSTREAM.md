# N001 Housing Assets

Decorative exterior shell that the Workbench orbit view can optionally display (`--housing` or the Housing toggle): the four-piece `N001_Lite` chest and head shell, the Orbbec Gemini 336 visor, and the chest wordmark.

This shell is visual-only in the operator orbit view (`src/web/robot-housing.ts`). It is excluded from physics collision geometry and from all head/wrist sensor camera renders.

| File | SHA-256 |
| --- | --- |
| `n001-shell.json` | `a96d119f4629e3e51f964631d4ceb6378f3e616ee87db14ee16fb0bfb0f1a45b` |
| `n001-shell.bin` | `82767753f43c235be20d763b28a47eb7b037d0c8563eed22c404e3f9c2e34f90` |
| `n001-chest-logo.png` | `e653c1f703301eaadd1449959516f78051409723851bd265f977ebcdc030c20e` |

## Format & Coordinate Frame

- `n001-shell.json` defines 14 mesh parts totaling 67,672 triangles, referencing little-endian `float32` vertex/normal/UV buffers and `uint32` triangle indices inside `n001-shell.bin`.
- Vertices are in meters in the `torso_link` frame (`+X` forward, `+Z` up), spanning `0.763 m` to `1.285 m` around the `0.972 m` column top, fitted to the `nominal` (`0.400 m` mount) station.
- `n001-chest-logo.png` is a `1024 × 256` RGB chest wordmark texture.

## License

- The `N001_Lite` housing meshes and chest texture are distributed with Ymir under the repository's Apache-2.0 license.
- Camera visor geometry derived from Orbbec Gemini 335/336 meshes is covered by Apache-2.0 (`assets/hardware/notices/head_camera/ORBBEC_LICENSE`).
