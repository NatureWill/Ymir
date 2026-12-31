"""Compile the articulated workcell of a workcell profile for native and WASM MuJoCo.

The build lives in the package scripts/assets. This module is its command and keeps every name importable from here.
"""

# ruff: noqa: E402, F401
import sys
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from types import ModuleType

from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assets import catalog, common, config, library, mesh, mjcf, oss, package, workcell
from assets.catalog import AFFORDANCES, CATALOG, SEAM_CELLS, USD_LAYER, USD_PRIM, read_catalog, task_object_names
from assets.common import MEMBER, OBJECT_NAME, ROOT, check_fields, numbers
from assets.config import (
    ASSETS,
    DEFAULT_ENVIRONMENT,
    DEFAULT_URDF,
    DRAWN_FORMAT,
    DRAWN_FORMATS,
    HOUSING_MODES,
    HULLS_FORMAT,
    LOOK_NAME,
    SCENES,
    SCENE_NAME,
    STATION_NAME,
    WORKCELLS,
    profile_directories,
    profile_path,
    read_drawn,
    read_environments,
    read_ground,
    read_hulls,
    read_map,
    read_profile,
    read_robot,
    read_stations,
    resolve_asset,
)
from assets.library import (
    COMPILE_WORKERS,
    CONVERTED,
    add_objects,
    add_seams,
    check_names,
    compile_library,
    compile_objects,
    compile_one_object,
    compiled_key,
    compiler_version,
    damp_objects,
    drawn_shape,
    object_affordances,
    object_bounds,
    object_entry,
    object_mass,
    object_parts,
    once,
    publish_library,
    read_compiled,
    write_compiled,
)
from assets.mesh import (
    GLB_COMPONENTS,
    PNG_SIGNATURE,
    STL_FACE,
    TEXTURE_PIXELS,
    TEXTURE_PIXELS_PER_M,
    box_mesh,
    cell_hulls,
    closest_barycentric,
    collision_vertices,
    convex_hull,
    encode_obj,
    encode_png,
    encode_stl,
    prepare_collision_mesh,
    prepare_stl,
    read_glb,
    read_gltf,
    read_mesh,
    read_obj,
    read_usd,
    simplify_drawn,
    texture_png,
    usd_files,
    visual_mesh,
)
from assets.mjcf import (
    FINGER_NAMES,
    HAND_CONTACT,
    OPTICAL,
    ROBOT_CONTACT,
    TORSO_BODIES,
    TORSO_CONTACT,
    actuate,
    arm_tracker,
    check_frames,
    contact_default,
    environment_bodies,
    finger_contact,
    fingertip_contact,
    hands_meet,
    prepare_meshes,
    robot_mjcf,
    set_arm_damping,
    torso_meets_arms,
)
from assets.oss import (
    OSS_HOST_RE,
    RemoteFile,
    check_digest,
    fetch,
    mirror_url_for,
    oss_credentials,
    oss_endpoint_info,
    sign_oss_v4,
    urlopen_asset,
)
from assets.package import (
    PARTS_FORMAT,
    SCENE_MODEL,
    SHAPE_ARRAYS,
    VISUALS_FORMAT,
    check_physics,
    drawn_geoms,
    hand_geoms,
    pack_files,
    package_digest,
    part_files,
    part_finishes,
    place_drawn,
    robot_part,
    scene_document,
    split_visuals,
)
from assets.workcell import HZ, SCENE_CENTER, TRAINING_GEOMETRY, VERTICAL_FOV_DEG, compile_pack, main, read_archive


class Facade(ModuleType):
    """This module's type. A name set here, as a test's patch does, is set in each module of the package that holds it,
    so that the build uses the new value."""

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if not name.startswith("__"):
            for module in (common, oss, mesh, config, mjcf, package, catalog, library, workcell):
                if name in vars(module):
                    setattr(module, name, value)


sys.modules[__name__].__class__ = Facade

if __name__ == "__main__":
    main()
