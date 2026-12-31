"""Compile the articulated workcell of a workcell profile for native and WASM MuJoCo."""

import argparse
import json
import os
import shutil
import tempfile
import zipfile
from hashlib import file_digest, sha256
from importlib.metadata import distribution
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from .common import ROOT
from .config import (
    ASSETS,
    DEFAULT_ENVIRONMENT,
    read_drawn,
    read_environments,
    read_hulls,
    read_profile,
    read_robot,
    resolve_asset,
)
from .mjcf import (
    OPTICAL,
    actuate,
    arm_tracker,
    check_frames,
    contact_default,
    environment_bodies,
    robot_mjcf,
    set_arm_damping,
)
from .oss import fetch
from .package import (
    hand_geoms,
    pack_files,
    package_digest,
    part_finishes,
    place_drawn,
    robot_part,
    scene_document,
    split_visuals,
)

HZ = 600
# The remote policy's frozen training geometry as a prepared workcell holds it.
TRAINING_GEOMETRY = "training-geometry.json"
# Native cameras use the scene extent for clipping. Parked catalog objects are outside the workcell.
SCENE_CENTER = "0.45 0 0.65"
VERTICAL_FOV_DEG = 56


def compile_pack(assembly, mount_height, pack, environments, config, robot_config, notices_dir, drawn, hulls=None):
    """Compile one package of the archive's robot at a mount height and return its manifest. `config` is the workcell
    profile, as read_profile gives it."""
    source, robot, assets, meshes, urdf = robot_mjcf(
        assembly,
        mount_height,
        urdf=config["urdf"],
        hulls=hulls,
        fingertips=robot_config["hand"].get("fingertipContact"),
        torso=config["torsoCollision"],
    )
    mesh_dir = pack / "meshes"
    mesh_dir.mkdir()
    for name, content in assets.items():
        (mesh_dir / name).write_bytes(content)
    ET.SubElement(robot, "statistic", center=SCENE_CENTER, extent="2")
    ET.SubElement(
        robot,
        "option",
        timestep=str(1 / HZ),
        integrator="implicitfast",
        solver="Newton",
        cone="elliptic",
        # Frictional constraints 100 times harder than normal ones. At MuJoCo's default of 1, a grasp that
        # friction holds creeps between the pads at millimeters per second.
        impratio="100",
        iterations="50",
        tolerance="1e-9",
    )
    world = robot.find("worldbody")
    world.extend(environment_bodies(environments[DEFAULT_ENVIRONMENT]))
    contact = contact_default(environments[DEFAULT_ENVIRONMENT])
    if contact is not None:
        # The scene's contact default holds for the whole package model. robot_part takes it out of the robot.
        default = robot.find("default")
        if default is None:
            default = ET.Element("default")
            robot.insert(1, default)
        if default.find("geom") is not None:
            raise ValueError("The robot description sets geom defaults of its own: join the scene's contact to them")
        default.append(contact)
    ET.SubElement(
        world.find(f'.//body[@name="{OPTICAL}"]'),
        "camera",
        name="head_rgb",
        quat="0 1 0 0",
        fovy=str(VERTICAL_FOV_DEG),
    )
    actuators = ET.SubElement(robot, "actuator")
    joints = actuate(source, world, actuators, robot_config)
    # In-memory assets keep the staging directory out of the compiled MJB.
    mesh_assets = {f"meshes/{n}": v for n, v in assets.items()}
    # Damp the arm servos for the inertia of the robot as built so far.
    set_arm_damping(
        mujoco.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"), mesh_assets),
        actuators,
        joints,
        robot_config["arm"]["servo"]["dampingRatio"],
    )
    hand_tracker = robot_config["hand"]["tracker"]["profile"]
    # Each hand joint's MIT command has a velocity input. Its gain keeps the command's Kd:Kp ratio.
    hand_servo = robot_config["hand"]["servo"]
    hand_kv = hand_servo["stiffnessNmPerRad"] * hand_servo["mitKd"] / hand_servo["mitKp"]
    hands = [joint for joint in joints if joint["kind"] == "hand"]
    for joint in hands:
        speed = hand_tracker["velocityRadS"]
        ET.SubElement(actuators, "velocity", name=joint["name"] + "_velocity",
                      joint=joint["name"], kv=str(hand_kv), ctrlrange=f"{-speed} {speed}")
    ET.indent(robot)
    xml_path = pack / "workcell.xml"
    ET.ElementTree(robot).write(xml_path, encoding="utf-8", xml_declaration=True)
    model = mujoco.MjModel.from_xml_string(xml_path.read_text(), assets=mesh_assets)
    if model.nu != len(joints) + len(hands) or model.nq != len(joints):
        raise ValueError("Expected one position input per joint and the hand's velocity inputs, and the robot's joints alone")
    for i, joint in enumerate(joints):
        if model.actuator(i).name != joint["name"]:
            raise ValueError("Unexpected actuator order")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    center = data.camera("head_rgb").xpos.copy()
    if abs(data.body("platform_world").xpos[2] - mount_height) > 1e-8:
        raise ValueError(
            f"Check the ground-to-platform transform: optical center {center}"
        )
    scene = {g.get("name") for body in environment_bodies(environments[DEFAULT_ENVIRONMENT]) for g in body.iter("geom")}
    placed = place_drawn(model, drawn)
    physics, physics_tree, visuals = split_visuals(
        model, robot, mesh_assets, set(), part_finishes(model, robot_config["finishes"], scene, placed), placed
    )
    # The robot in the installation's scene, compiled from the robot's part as a host composes a scene, is the
    # physics model.
    parts = robot_part(physics_tree, environments[DEFAULT_ENVIRONMENT], mesh_assets)
    composed = mujoco.MjModel.from_xml_string(scene_document(environments[DEFAULT_ENVIRONMENT]), parts)
    for name in dir(physics):
        value = getattr(physics, name, None)
        if not name.startswith("_") and isinstance(value, np.ndarray):
            other = getattr(composed, name)
            if value.shape != other.shape or not np.array_equal(value, other, equal_nan=True):
                raise ValueError(f"Composing the scene from its parts changed {name}")
    (pack / "parts.bin").write_bytes(pack_files(parts))
    # The work surface of the installation's scene lies where the manifest says.
    surfaces = []
    for name, environment in environments.items():
        top = composed.geom("table_top")
        table = environment["table"]
        if abs(top.pos[2] + top.size[2] - table["topM"]) > 1e-12:
            raise ValueError(f"The table of environment {name} is not at its topM")
        area = list(zip(table["centerM"], table["halfSizeM"], strict=True))
        surfaces.append(
            {
                "name": name,
                "tableTopM": table["topM"],
                "tableAreaM": [[round(c - h, 9) for c, h in area], [round(c + h, 9) for c, h in area]],
            }
        )
    model_path = pack / "workcell.mjb"
    mujoco.mj_saveModel(physics, str(model_path))
    (pack / "visuals.bin").write_bytes(visuals)
    digest = sha256(model_path.read_bytes()).hexdigest()
    shutil.copytree(notices_dir, pack / "licenses")
    notices = pack / "licenses/mujoco"
    notices.mkdir()
    dist = distribution("mujoco")
    for item in dist.files or ():
        if ".dist-info/licenses/" in str(item):
            shutil.copy2(dist.locate_file(item), notices / item.name)
    (pack / "geometry-check.json").write_text(
        json.dumps(check_frames(source, model, joints), indent=2) + "\n"
    )
    (pack / "mesh-hashes.json").write_text(json.dumps(meshes, indent=2) + "\n")
    (pack / "hand-tracker.json").write_text(json.dumps(hand_tracker, indent=2) + "\n")
    package = package_digest(pack)
    # The calibrated cameras, where the description states them: each wrist camera rides a body of the model.
    cameras = {key: {k: v for k, v in robot_config[key].items() if k != "source"} for key in ("wristCameras", "tcanvas") if key in robot_config}
    for side in ("left", "right") if "wristCameras" in cameras else ():
        body = cameras["wristCameras"][side]["body"]
        if mujoco.mj_name2id(physics, mujoco.mjtObj.mjOBJ_BODY, body) < 0:
            raise ValueError(f"The {side} wrist camera rides a body the robot does not have: {body}")
    return {
        "schemaVersion": 1,
        "id": config["id"],
        "engine": mujoco.__version__,
        "physicsHz": HZ,
        "modelFile": f"{package}/workcell.mjb",
        "visualsFile": f"{package}/visuals.bin",
        "visualsSha256": sha256(visuals).hexdigest(),
        "partsFile": f"{package}/parts.bin",
        "partsSha256": sha256((pack / "parts.bin").read_bytes()).hexdigest(),
        "packageSha256": package,
        "modelSha256": digest,
        "joints": joints,
        "handTracker": hand_tracker,
        "armTracker": arm_tracker(robot_config["arm"], joints),
        # The geoms of each hand that touch objects: its palm, its fingers and, among those, its fingertips.
        "hands": hand_geoms(physics, joints),
        "archiveSha256": config["archiveSha256"],
        # The work surface of the installation's scene, which the package's own model holds: the top height of
        # the box named table_top, and its horizontal extent, minimum then maximum x and y.
        "environments": surfaces,
        "camera": {
            "name": "head_rgb",
            "opticalFrame": OPTICAL,
            "positionM": center.tolist(),
            "cameraAxesWorld": data.camera("head_rgb").xmat.reshape(3, 3).tolist(),
            "verticalFovDeg": VERTICAL_FOV_DEG,
            "width": 448,
            "height": 256,
            "calibration": "nominal",
        },
        "solver": {
            "integrator": "implicitfast",
            "solver": "Newton",
            "cone": "elliptic",
            "impratio": 100,
            "iterations": 50,
            "tolerance": 1e-9,
        },
        "urdfSha256": sha256(urdf.read_bytes()).hexdigest(),
        "meshSetSha256": sha256(
            json.dumps(meshes, sort_keys=True).encode()
        ).hexdigest(),
        **({"sourceRevision": config["sourceRevision"]} if "sourceRevision" in config else {}),
        **cameras,
    }


def read_archive(profile, stated, cache, fail):
    """The hardware archive of a profile as an open file: the file a run names, the profile's own, or the one the
    profile's URL serves, kept in the cache of pinned downloads under its digest."""
    path = stated or profile["archive"]
    if not path.is_file():
        if stated or "archiveUrl" not in profile:
            fail(f"Missing hardware archive at {path}. Run git lfs pull or pass --urdf-zip PATH")
        fetch({"url": profile["archiveUrl"], "sha256": profile["archiveSha256"]}, cache)
        path = cache / profile["archiveSha256"]
    source = path.open("rb")
    if file_digest(source, "sha256").hexdigest() != profile["archiveSha256"]:
        source.seek(0)
        pointer = source.readline(64).rstrip(b"\r\n") == b"version https://git-lfs.github.com/spec/v1"
        source.close()
        if pointer:
            fail("Hardware archive is a Git LFS pointer. Run git lfs pull or pass --urdf-zip PATH")
        fail(f"Hardware archive checksum differs from {profile['path']}")
    source.seek(0)
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        help="The workcell profile: its name in the profile directories, or the path of its profile.json. "
        "Defaults to YMIR_WORKCELL_PROFILE, then to the repository's default profile.",
    )
    parser.add_argument(
        "--urdf-zip",
        type=Path,
        help="Path to the hardware ZIP. Defaults to the archive the profile names.",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/workcell")
    parser.add_argument(
        "--object-cache",
        type=Path,
        default=ROOT / "artifacts/object-cache",
        help="Content-addressed downloads, where an archive a profile states by URL is kept",
    )
    args = parser.parse_args()
    try:
        config = read_profile(args.profile)
    except ValueError as error:
        parser.error(str(error))
    geometry = config.get("trainingGeometry")
    if geometry and sha256(geometry.read_bytes()).hexdigest() != config["trainingGeometrySha256"]:
        raise ValueError(f"Incorrect training geometry {geometry}")
    environments = read_environments(config["scene"])
    roots = [config["directory"], ASSETS]
    robot_config = read_robot(config["robot"])
    stated = robot_config["drawn"]
    drawn = read_drawn({**stated, "parts": str(config["drawnParts"])} if "drawnParts" in config else stated, roots)
    pieces = robot_config["hand"].get("collisionHulls")
    hulls = read_hulls(resolve_asset(pieces["hulls"], roots)) if pieces else None
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as staging:
        temp = Path(staging)
        assembly = temp / config["archive"].stem
        with read_archive(config, args.urdf_zip, args.object_cache.resolve(), parser.error) as source:
            with zipfile.ZipFile(source) as archive:
                archive.extractall(temp)
        notices_dir = temp / "notices"
        shutil.copytree(config["notices"], notices_dir)
        (notices_dir / "hardware.json").write_text(
            json.dumps(
                {
                    "source": config["archive"].name,
                    "sha256": config["archiveSha256"],
                    "terms": "Bundled hardware visualization and collision geometry; see individual component notices in this directory.",
                    "derivatives": "Simplified visual meshes and per-part rigid convex collision hulls.",
                },
                indent=2,
            )
            + "\n"
        )

        def publish_json(path, value):
            path.parent.mkdir(parents=True, exist_ok=True)
            staged = temp / "publish.json"
            staged.write_text(json.dumps(value, indent=2) + "\n")
            os.replace(staged, path)

        stations, compiled = {}, {}
        for name, station in config["stations"].items():
            key = station["mountHeightM"]
            if key not in compiled:
                pack = temp / ("pack-" + name)
                pack.mkdir()
                item = compile_pack(
                    assembly, station["mountHeightM"], pack, environments, config, robot_config, notices_dir, drawn, hulls
                )
                address = output / item["packageSha256"]
                if not address.exists():
                    try:
                        pack.rename(address)
                    except OSError:
                        if not address.is_dir():
                            raise
                compiled[key] = item
            item = {
                **compiled[key],
                "station": {"id": name, **station},
            }
            stations[name] = item
            publish_json(
                output / "manifests" / item["packageSha256"] / (name + ".json"), item
            )
        # Frozen training coordinates are a separately addressed controller asset.
        if geometry:
            staged_geometry = temp / TRAINING_GEOMETRY
            shutil.copyfile(geometry, staged_geometry)
            os.replace(staged_geometry, output / TRAINING_GEOMETRY)
        manifest = stations[config["defaultStation"]]
        publish_json(output / "workcell.json", manifest)
        publish_json(output / "stations.json", stations)
        # What the hosts read of the profile the packages were prepared from.
        publish_json(output / "profile.json", {"name": config["name"], **config["installation"]})
    print(
        json.dumps(
            {
                "manifest": str(output / "workcell.json"),
                "profile": config["name"],
                "modelSha256": manifest["modelSha256"],
                "joints": len(manifest["joints"]),
                "actuators": len(manifest["joints"]) + sum(j["kind"] == "hand" for j in manifest["joints"]),
            }
        )
    )
