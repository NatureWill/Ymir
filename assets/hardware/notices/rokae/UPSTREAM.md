# ROKAE AR5-5-08 Visualization Provenance

The ROKAE arm kinematic descriptions and visualization STL meshes bundled in the workcell archive originate from ROKAE's `rokae_description` ROS package (version `0.0.4`) and retain their vendor terms (`LICENSE`).

## Included Models

- Left arm: `AR5-5_08L-W4C6C11.urdf.xacro` (upstream SHA-256 before package-URI normalization: `5fe9446cc88003266de3fae785e454b4ebfff096ff776f3d50340be80909ed79`)
- Right arm: `AR5-5_08R-W4C1C9-ZY2.urdf.xacro` (upstream SHA-256 before package-URI normalization: `df9e7154cd923b09f757e779bc46384c5bc0b0c6848aa892b6fed49119fd6` / normalized in archive)
- Visual meshes: eight binary STL link meshes per side under `meshes/<model>/visual/`

The bundled descriptions retain the upstream link frames, joint axes, limits, inertias, visual/collision geometry, and inline materials, excluding ROS hardware transmissions and `ros2_control` plugins.
