"""Compile the articulated workcell of a workcell profile for native and WASM MuJoCo."""

import argparse
import copy
import hmac
import io
import json
import multiprocessing
import os
import platform
import re
import shutil
import struct
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from importlib.metadata import distribution
from math import isfinite, pi, radians, sqrt
from pathlib import Path
from xml.etree import ElementTree as ET

import fast_simplification
import mujoco
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
HZ = 600
OPTICAL = "head_camera_color_optical_frame"
# The repository's files that a profile or a robot description may name without a directory of its own.
ASSETS = ROOT / "assets"
# The repository's workcell profiles, one directory each with a profile.json, and the file that names the default.
WORKCELLS = ROOT / "workcells"
STATION_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,31}")
LOOK_NAME = re.compile(r"[a-z][a-z0-9_-]{0,31}")
HOUSING_MODES = ("always", "toggle", "off")
# The robot description inside a hardware archive, unless its profile names another.
DEFAULT_URDF = "urdf/dex_rokae_wuji_v2_head.urdf"
# The remote policy's frozen training geometry as a prepared workcell holds it.
TRAINING_GEOMETRY = "training-geometry.json"
# Precomputed convex pieces of collision meshes: a file of this family holds them.
HULLS_FORMAT = re.compile(r"ymir-[a-z0-9-]+@1")
# The free objects a task can place, one file each. Objects a task omits wait out of the scene.
CATALOG = ROOT / "assets/objects"
OBJECT_NAME = re.compile(r"[a-z][a-z0-9_]{0,31}")
# What a colliding primitive of an object's base may declare it is for: where a hand takes the object, and the
# striking head of a tool. The teachers read these instead of guessing them from the collision shapes.
AFFORDANCES = ("handle", "head")
# The most cells of a seam. Each adds three constraint rows to the scene while it holds.
SEAM_CELLS = 64
# The most processes that compile a library's objects at once.
COMPILE_WORKERS = 32
# The places a task can set its objects, one file each, and the one a task that names none uses.
SCENES = ROOT / "assets/scenes"
SCENE_NAME = re.compile(r"[a-z][a-z0-9-]{0,31}")
DEFAULT_ENVIRONMENT = "workstation"
GLB_COMPONENTS = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}
# A pinned file may be one member of a zip archive, named by its path inside the archive.
MEMBER = re.compile(r"(?!.*(^|/)\.\.?(/|$))[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
USD_LAYER = re.compile(r"\.usd[ac]?$")
USD_PRIM = re.compile(r"(/[A-Za-z_][A-Za-z0-9_]*)+")
# A drawn mesh's base colour texture is halved until no side exceeds this many pixels, or this many pixels per meter
# of the mesh's largest extent, whichever is fewer.
TEXTURE_PIXELS = 1024
TEXTURE_PIXELS_PER_M = 8000
STL_FACE = np.dtype(
    [("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]
)
FINGER_NAMES = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")


def numbers(value, count, positive=False):
    """Whether a value is a list of count finite numbers, all positive when asked."""
    return (
        isinstance(value, list)
        and len(value) == count
        and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)
            for v in value
        )
        and (not positive or all(v > 0 for v in value))
    )


def check_fields(value, shape, path, field=""):
    """Check parsed JSON against a shape: nested key sets that end in (test, expected) pairs."""
    if isinstance(shape, tuple):
        test, expected = shape
        if test(value):
            return
    else:
        expected = "the keys " + ", ".join(shape)
        if isinstance(value, dict) and set(value) == set(shape):
            prefix = field + "." if field else ""
            for key, inner in shape.items():
                check_fields(value[key], inner, path, prefix + key)
            return
    shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    where = f"{field} in {shown}" if field else shown
    raise ValueError(f"Invalid {where}: expected {expected}")


def profile_directories():
    """Where a profile is looked up by its name: the directories YMIR_WORKCELL_PROFILES_DIR lists, separated by
    colons, then the repository's own."""
    stated = [Path(d) for d in os.environ.get("YMIR_WORKCELL_PROFILES_DIR", "").split(":") if d]
    return [*stated, WORKCELLS]


def profile_path(reference=None):
    """The profile.json a name or a path states. Without one it is the profile YMIR_WORKCELL_PROFILE names, or the
    repository's default. A name is looked up in the profile directories, and a path may name the profile's
    directory."""
    reference = str(
        reference
        or os.environ.get("YMIR_WORKCELL_PROFILE")
        or json.loads((WORKCELLS / "default.json").read_text())["profile"]
    )
    if "/" in reference or reference.endswith(".json"):
        path = Path(reference).expanduser().resolve()
        path = path / "profile.json" if path.is_dir() else path
        if not path.is_file():
            raise ValueError(f"Missing workcell profile {path}")
        return path
    for directory in profile_directories():
        path = directory / reference / "profile.json"
        if path.is_file():
            return path.resolve()
    searched = ", ".join(str(d) for d in profile_directories())
    raise ValueError(f"Unknown workcell profile {reference}. Searched {searched}")


def resolve_asset(stated, roots):
    """A file a profile or a robot description names: beside the first of `roots` that holds it."""
    for root in roots:
        if (root / stated).exists():
            return (root / stated).resolve()
    raise ValueError(f"Missing {stated}. Searched {', '.join(str(r) for r in roots)}")


def read_stations(value, path):
    """A profile's stations, each a mount height and optionally the controller profile and the machine it stands
    for."""
    valid = (
        isinstance(value, dict)
        and bool(value)
        and all(
            isinstance(name, str)
            and STATION_NAME.fullmatch(name)
            and isinstance(s, dict)
            and {"mountHeightM"} <= set(s) <= {"mountHeightM", "controller", "machineId"}
            and type(s["mountHeightM"]) in (int, float)
            and isfinite(s["mountHeightM"])
            and s["mountHeightM"] >= 0
            and all(isinstance(s[key], str) and s[key] for key in ("controller", "machineId") if key in s)
            for name, s in value.items()
        )
    )
    if not valid:
        raise ValueError(f"Invalid stations in {path}: expected named stations, each with a mountHeightM")
    return value


def read_profile(reference=None):
    """A workcell profile, checked where it enters the build: what stands in for one robot installation as data. It
    names the hardware archive and the robot description, and states the installation's scene, object library and
    stations with the defaults a host opens them with. A path in it starts from the profile's own directory.

    Returns the profile with `path` and `directory`, the files it names resolved, and `installation`: what the hosts
    read of it."""
    path = profile_path(reference)
    directory = path.parent
    profile = json.loads(path.read_text())
    text = (lambda v: isinstance(v, str) and bool(v), "a non-empty string")
    digest = (lambda v: isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) is not None, "a SHA-256 digest")
    shape = {
        "name": (lambda v: v == directory.name, "the name of the profile's directory"),
        "id": text,
        "archive": text,
        "archiveSha256": digest,
        "robot": text,
        "notices": text,
        "scene": (lambda v: isinstance(v, str) and SCENE_NAME.fullmatch(v) is not None, "the name of a scene"),
        "library": text,
        "stations": (lambda v: isinstance(v, (str, dict)) and bool(v), "the stations, or the file that holds them"),
    }
    optional = {
        "archiveUrl": (lambda v: isinstance(v, str) and v.startswith("https://"), "an https URL"),
        "urdf": (lambda v: isinstance(v, str) and MEMBER.fullmatch(v) is not None, "a path inside the archive"),
        "drawnParts": text,
        "trainingGeometry": text,
        "trainingGeometrySha256": digest,
        "defaultStation": text,
        "defaultGloveGrip": text,
        "tableLook": (lambda v: isinstance(v, str) and LOOK_NAME.fullmatch(v) is not None, "the name of a look"),
        "housing": (
            lambda v: isinstance(v, dict)
            and {"mode"} <= set(v) <= {"mode", "asset"}
            and v["mode"] in HOUSING_MODES
            and ("asset" not in v or (isinstance(v["asset"], str) and LOOK_NAME.fullmatch(v["asset"]) is not None)),
            "a mode of " + ", ".join(HOUSING_MODES) + " and optionally the asset's name",
        ),
        "torsoCollision": (lambda v: isinstance(v, bool), "true or false"),
        "sourceRevision": text,
    }
    shape.update({key: test for key, test in optional.items() if key in profile})
    check_fields(profile, shape, path)
    if ("trainingGeometry" in profile) != ("trainingGeometrySha256" in profile):
        raise ValueError(f"Invalid {path}: expected trainingGeometry and trainingGeometrySha256 together")
    stations = profile["stations"]
    if isinstance(stations, str):
        stations = json.loads(resolve_asset(stations, [directory]).read_text())
    stations = read_stations(stations, path)
    default = profile.get("defaultStation", "nominal")
    if default not in stations:
        raise ValueError(f"Invalid {path}: expected the station {default} among {', '.join(stations)}")
    roots = [directory, ASSETS]
    return {
        **profile,
        "path": path,
        "directory": directory,
        "stations": stations,
        "defaultStation": default,
        # The archive may be absent where the profile states a URL to fetch it from.
        "archive": (directory / profile["archive"]).resolve(),
        "robot": resolve_asset(profile["robot"], roots),
        "notices": resolve_asset(profile["notices"], roots),
        **({"drawnParts": resolve_asset(profile["drawnParts"], roots)} if "drawnParts" in profile else {}),
        **(
            {"trainingGeometry": resolve_asset(profile["trainingGeometry"], roots)}
            if "trainingGeometry" in profile
            else {}
        ),
        "urdf": profile.get("urdf", DEFAULT_URDF),
        "torsoCollision": profile.get("torsoCollision", False),
        "installation": {
            "id": profile["id"],
            "archiveSha256": profile["archiveSha256"],
            "scene": profile["scene"],
            "library": profile["library"],
            "stations": stations,
            "defaultStation": default,
            **{
                key: profile[key]
                for key in ("defaultGloveGrip", "tableLook", "housing", "trainingGeometrySha256")
                if key in profile
            },
        },
    }


def read_ground(path=SCENES / f"{DEFAULT_ENVIRONMENT}.json"):
    """The fixed part of a scene, as a package's environment: a box work surface named table_top, where tasks set
    their objects, and fixed box and plane fixtures, each named, in the scene's frame. A scene has one work surface
    so far."""
    rgba = (lambda v: numbers(v, 4) and all(0 <= x <= 1 for x in v), "four numbers from 0 to 1")

    def fixtures(value):
        names = [f.get("name") for f in value if isinstance(f, dict)] if isinstance(value, list) else []
        return (
            len(names) == len(value)
            and len(set(names)) == len(names)
            and all(
                isinstance(f["name"], str)
                and OBJECT_NAME.fullmatch(f["name"])
                and f["name"] != "table_top"
                and set(f) == {"name", "type", "posM", "halfSizeM", "rgba"}
                and f["type"] in ("box", "plane")
                and numbers(f["posM"], 3)
                and numbers(f["halfSizeM"], 3 if f["type"] == "box" else 2, True)
                and rgba[0](f["rgba"])
                for f in value
            )
        )

    surface = {
        "name": (lambda v: v == "table", "the name table"),
        "topM": (lambda v: numbers([v], 1, True), "a positive height in meters"),
        "centerM": (lambda v: numbers(v, 2), "x and y in meters"),
        "halfSizeM": (lambda v: numbers(v, 2, True), "positive x and y in meters"),
        "thicknessM": (lambda v: numbers([v], 1, True), "a positive thickness in meters"),
        "rgba": rgba,
        "friction": (lambda v: numbers(v, 3, True), "three positive friction coefficients"),
    }
    scene = json.loads(path.read_text())
    shape = {
        "schemaVersion": (lambda v: v == 1, "1"),
        "id": (lambda v: v == path.stem, "the file's name"),
        "surfaces": (lambda v: isinstance(v, list) and len(v) == 1 and isinstance(v[0], dict), "one work surface"),
        "fixtures": (
            fixtures,
            "uniquely named boxes and planes, other than table_top, with posM, halfSizeM and rgba",
        ),
    }
    if "contact" in scene:
        positive = (lambda v: numbers([v], 1, True), "a positive number")
        shape["contact"] = {"timeConstS": positive, "dampingRatio": positive}
    check_fields(scene, shape, path)
    (table,) = scene["surfaces"]
    check_fields(table, surface, path, "surfaces.0")
    return {
        "table": {k: v for k, v in table.items() if k != "name"},
        "fixtures": scene["fixtures"],
        **({"contact": scene["contact"]} if "contact" in scene else {}),
    }


def contact_default(environment):
    """The geom default a scene's contact states, or None: how a contact closes where a geom states no time constant
    of its own. It holds for the whole document the scene is compiled in."""
    contact = environment.get("contact")
    if contact is None:
        return None
    return ET.Element("geom", solref=f"{float(contact['timeConstS'])!r} {contact['dampingRatio']!r}")


def read_environments(scene):
    """The environments a package holds: the default one, which is the fixed part of the installation's scene."""
    if not isinstance(scene, str) or not SCENE_NAME.fullmatch(scene):
        raise ValueError("Name the installation's scene, a file of assets/scenes without its extension")
    if not (SCENES / f"{scene}.json").is_file():
        raise ValueError(f"Missing the scene {scene}")
    return {DEFAULT_ENVIRONMENT: read_ground(SCENES / f"{scene}.json")}


def environment_bodies(environment):
    """An environment's geometry as a static body. Its geoms follow the robot's in the compiled model, so robot geom
    ids, which the render asset uses, do not depend on the environment."""

    def text(values):
        return " ".join(repr(float(v)) for v in values)

    body = ET.Element("body", name="environment")
    table = environment["table"]
    half = table["thicknessM"] / 2
    ET.SubElement(
        body,
        "geom",
        name="table_top",
        type="box",
        pos=text([*table["centerM"], table["topM"] - half]),
        size=text([*table["halfSizeM"], half]),
        rgba=text(table["rgba"]),
        friction=text(table["friction"]),
        contype="1",
        conaffinity="3",
    )
    for fixture in environment["fixtures"]:
        # A plane's third size is the spacing of its rendered grid.
        size = fixture["halfSizeM"] if fixture["type"] == "box" else [*fixture["halfSizeM"], 0.05]
        ET.SubElement(
            body,
            "geom",
            name=fixture["name"],
            type=fixture["type"],
            pos=text(fixture["posM"]),
            size=text(size),
            rgba=text(fixture["rgba"]),
            contype="1",
            conaffinity="3",
        )
    return [body]


def read_robot(path=None):
    """The arm and hand settings of a robot description, checked where they enter the build: the active profile's
    unless a path is given. Arm lists run J1-J7. A description may also state workspace and soft limits of the arm
    joints, precomputed convex pieces and the contact of the hands' collision meshes, and the calibrated wrist
    cameras with the composite observation drawn from them."""
    path = Path(path) if path is not None else read_profile()["robot"]
    text = (lambda v: isinstance(v, str) and bool(v), "a non-empty string")
    positive = (lambda v: numbers([v], 1, True), "a positive number")
    joints = (lambda v: numbers(v, 7, True), "seven positive numbers")
    angles = (lambda v: numbers(v, 7), "seven numbers")
    limits = (
        lambda v: (
            isinstance(v, list)
            and len(v) == 7
            and all(numbers(pair, 2) and pair[0] < pair[1] for pair in v)
        ),
        "seven [lower, upper] pairs",
    )
    coupled = (
        lambda v: (
            isinstance(v, list)
            and all(
                isinstance(c, dict)
                and set(c) == {"coefficients", "upperBoundDeg"}
                and numbers(c["coefficients"], 7)
                and numbers([c["upperBoundDeg"]], 1)
                for c in v
            )
        ),
        "half-spaces with seven coefficients and an upperBoundDeg",
    )
    tracker = {
        "algorithm": text,
        "segmentS": positive,
        "responseTimeS": positive,
        "dampingRatio": positive,
    }
    shape = {
        "arm": {
            "servo": {
                "source": text,
                "stiffnessNmPerRad": joints,
                "dampingRatio": positive,
                "armatureKgM2": positive,
            },
            "controlLimits": {
                "source": text,
                "positionJointLimitsDeg": limits,
                "coupledConstraintsDeg": coupled,
                "forceMotionInsetDeg": (
                    lambda v: numbers([v], 1) and v >= 0,
                    "a non-negative number of degrees",
                ),
            },
            "home": {"source": text, "positionsDeg": {"left": angles, "right": angles}},
            "tracker": {
                "source": text,
                "profile": {
                    **tracker,
                    "velocityRadS": joints,
                    "accelerationRadS2": joints,
                    "jerkRadS3": joints,
                    "eefAngularVelocityRadS": positive,
                },
            },
        },
        "hand": {
            "servo": {
                "source": text,
                "stiffnessNmPerRad": positive,
                "mitKp": positive,
                "mitKd": positive,
                "armatureKgM2": positive,
            },
            "tracker": {
                "source": text,
                "profile": {
                    **tracker,
                    "execution": {"id": text, "commandHz": positive},
                    "velocityRadS": positive,
                    "accelerationRadS2": positive,
                    "jerkRadS3": positive,
                },
            },
        },
    }
    robot = json.loads(path.read_text())
    # What a description may state beside the settings every robot has.
    bounds = (
        lambda v: isinstance(v, list)
        and len(v) == 7
        and all(pair is None or (numbers(pair, 2) and pair[0] < pair[1]) for pair in v),
        "seven [lower, upper] pairs, or null for a joint without one",
    )
    group = lambda holder, key: holder.get(key, {}) if isinstance(holder, dict) and isinstance(holder.get(key), dict) else {}  # noqa: E731
    for key in ("workspaceJointLimitsDeg", "softAvoidanceStartDeg"):
        if key in group(group(robot, "arm"), "controlLimits"):
            shape["arm"]["controlLimits"][key] = bounds
    hand_stated = group(robot, "hand")
    robot = robot if isinstance(robot, dict) else {}
    if "losses" in hand_stated:
        shape["hand"]["servo"].pop("armatureKgM2", None)
        shape["hand"]["losses"] = {
            "source": text,
            "joints": (
                lambda v: (
                    isinstance(v, dict)
                    and len(v) == 40
                    and all(
                        isinstance(k, str)
                        and re.fullmatch(r"[lr]_(thumb|index_finger|middle_finger|ring_finger|pinky)_[a-z_]+", k)
                        and isinstance(loss, dict)
                        and set(loss) == {"dampingNmSPerRad", "frictionlossNm", "armatureKgM2"}
                        and all(isinstance(loss[f], (int, float)) and not isinstance(loss[f], bool) and np.isfinite(loss[f]) for f in loss)
                        and loss["dampingNmSPerRad"] >= 0
                        and loss["frictionlossNm"] >= 0
                        and positive[0](loss["armatureKgM2"])
                        for k, loss in v.items()
                    )
                ),
                "40 per-joint hand loss records with non-negative dampingNmSPerRad/frictionlossNm and positive armatureKgM2",
            ),
        }
    if "collisionHulls" in hand_stated:
        shape["hand"]["collisionHulls"] = {"source": text, "hulls": text}
    if "fingertipContact" in hand_stated:
        shape["hand"]["fingertipContact"] = {
            "source": text,
            "solref": (lambda v: numbers(v, 2), "a time constant and a damping ratio"),
            "solimp": (lambda v: numbers(v, 3, True), "three positive numbers"),
        }
    pixels = (lambda v: type(v) is int and v > 0, "a positive number of pixels")
    rows = (lambda v: type(v) is int and v >= 0, "a number of rows")
    size = (lambda v: isinstance(v, list) and len(v) == 2 and all(pixels[0](x) for x in v), "a width and a height in pixels")
    if "wristCameras" in robot:
        camera = {
            "body": text,
            "focalLengthPx": (lambda v: numbers(v, 2, True), "a horizontal and a vertical focal length in pixels"),
            "bodyFromCamera": (
                lambda v: numbers(v, 16) and v[12:] == [0, 0, 0, 1],
                "a row-major 4 x 4 transform",
            ),
        }
        shape["wristCameras"] = {
            "source": text,
            "imageSize": size,
            "left": camera,
            "right": camera,
            "hiddenParts": (lambda v: isinstance(v, list) and all(text[0](x) for x in v), "substrings of part names"),
        }
    if "tcanvas" in robot:
        shape["tcanvas"] = {
            "source": text,
            "width": pixels,
            "height": pixels,
            "head": {
                "imageSize": size,
                "focalLengthPx": (lambda v: numbers([v], 1, True), "a focal length in pixels"),
                "height": pixels,
                "fittedHeight": pixels,
                "padY": rows,
            },
            "wrist": {"width": pixels, "fittedHeight": pixels, "padY": rows},
        }
    unit = (lambda v: numbers([v], 1) and 0 <= v <= 1, "a number from 0 to 1")
    shape["finishes"] = {
        "source": text,
        "kinds": (
            lambda v: (
                isinstance(v, dict)
                and bool(v)
                and all(
                    isinstance(kind, dict)
                    and {"roughness", "metallic"} <= set(kind) <= {"color", "roughness", "metallic", "normalMap", "map"}
                    and unit[0](kind["roughness"])
                    and unit[0](kind["metallic"])
                    and ("color" not in kind or (isinstance(kind["color"], str) and re.fullmatch("#[0-9a-f]{6}", kind["color"])))
                    and text[0](kind.get("normalMap", "none"))
                    and text[0](kind.get("map", "none"))
                    for kind in v.values()
                )
            ),
            "named finishes, each a roughness and a metallic from 0 to 1, an optional #rrggbb color, an optional normalMap and an optional map",
        ),
        "parts": (
            lambda v: isinstance(v, list)
            and all(isinstance(rule, list) and len(rule) == 2 and all(isinstance(x, str) and x for x in rule) for rule in v),
            "[pattern, finish] pairs",
        ),
    }
    shape["drawn"] = {
        "source": text,
        "parts": text,
        "maps": (
            lambda v: isinstance(v, dict) and all(text[0](name) and text[0](file) for name, file in v.items()),
            "named image files",
        ),
    }
    check_fields(robot, shape, path)
    for pattern, kind in robot["finishes"]["parts"]:
        if kind not in robot["finishes"]["kinds"]:
            raise ValueError(f"Invalid finishes.parts in {path.name}: {pattern} names an unknown finish {kind}")
    for name, kind in robot["finishes"]["kinds"].items():
        for key in ("normalMap", "map"):
            if key in kind and kind[key] not in robot["drawn"]["maps"]:
                raise ValueError(f"Invalid finishes.kinds in {path.name}: {name} names an unknown map {kind[key]}")
    canvas = robot.get("tcanvas")
    if canvas is not None:
        head, wrist = canvas["head"], canvas["wrist"]
        if (
            head["padY"] + head["fittedHeight"] > head["height"]
            or head["height"] + wrist["padY"] + wrist["fittedHeight"] > canvas["height"]
            or 2 * wrist["width"] > canvas["width"]
        ):
            raise ValueError(f"Invalid tcanvas in {path.name}: expected the head band and the wrist row within the canvas")
    return robot


def read_map(path):
    """An image as rows of 8-bit RGBA, first row first. MuJoCo decodes it, as it decodes the textures of objects."""
    name = "map" + path.suffix
    model = mujoco.MjModel.from_xml_string(
        f'<mujoco><asset><texture name="map" type="2d" file="{name}"/><material name="map" texture="map"/></asset></mujoco>',
        {name: path.read_bytes()},
    )
    width, height, channels = int(model.tex_width[0]), int(model.tex_height[0]), int(model.tex_nchannel[0])
    if channels not in (3, 4):
        raise ValueError(f"Invalid map {path.name}: expected an RGB or RGBA image")
    pixels = np.full((height, width, 4), 255, dtype=np.uint8)
    pixels[..., :channels] = np.asarray(model.tex_data[: width * height * channels]).reshape(height, width, channels)
    return pixels


# The file of drawn robot parts beyond the URDF.
DRAWN_FORMAT = "ymir-drawn@1"
DRAWN_FORMATS = (DRAWN_FORMAT, "ymir-drawn@2")


def read_drawn(stated, root=ASSETS):
    """What is drawn of the robot beyond the visuals of its description, checked where it enters the build: the file
    scripts/build_drawn_parts.py writes, and the images the finishes name.

    A skin is a mesh that bends with drawn geoms of the model, its `bones`. `bind` takes a vertex into the
    frame of each bone's body at the pose the file states, `influences` and `weights` give each vertex up to four bones,
    and `covers` names the geoms that lie under the skin and are not drawn. A part is a rigid mesh in the frame of the
    body whose geom it rides `on`. The file gives no pose in the frame of a drawn geom: MuJoCo lays that frame along the
    principal axes of the simplified mesh, and the simplification differs between machines."""
    roots = [Path(r) for r in root] if isinstance(root, (list, tuple)) else [Path(root)]
    path = resolve_asset(stated["parts"], roots)
    fields = {
        "skin": {"bones", "bind", "covers", "vertices", "normals", "uvs", "faces", "influences", "weights"},
        "part": {"on", "vertices", "normals", "faces"},
    }
    groups = {kind: {} for kind in fields}
    with np.load(path, allow_pickle=False) as file:
        found = str(file["format"]) if "format" in file.files else "a file that states no format"
        if found not in DRAWN_FORMATS:
            raise ValueError(
                f"Invalid drawn parts in {path.name}: expected {DRAWN_FORMAT}, not {found}. Run scripts/build_drawn_parts.py"
            )
        for key in file.files:
            if key in ("format", "pose"):
                continue
            kind, _, rest = key.partition("/")
            name, _, field = rest.partition("/")
            if kind not in fields or field not in fields[kind]:
                raise ValueError(f"Invalid drawn parts in {path.name}: unexpected {key}")
            groups[kind].setdefault(name, {})[field] = file[key]
        pose = json.loads(str(file["pose"])) if "pose" in file.files else None

    def mesh(name, item, kind):
        if set(item) != fields[kind]:
            return False
        vertices, faces = item["vertices"], item["faces"]
        return (
            vertices.ndim == 2
            and vertices.shape[1] == 3
            and len(vertices) > 0
            and item["normals"].shape == vertices.shape
            and faces.ndim == 2
            and faces.shape[1] == 3
            and len(faces) > 0
            and faces.min() >= 0
            and faces.max() < len(vertices)
            and bool(np.isfinite(vertices).all() and np.isfinite(item["normals"]).all())
        )

    def skin(name, item):
        if not mesh(name, item, "skin"):
            return False
        count, bones = len(item["vertices"]), len(item["bones"])
        influences, weights, bind = item["influences"], item["weights"], item["bind"]
        return (
            bones > 0
            and len(set(item["bones"].tolist())) == bones
            and bind.shape == (bones, 4, 4)
            and bool(np.isfinite(bind).all() and np.allclose(bind[:, 3], [0, 0, 0, 1]))
            and item["uvs"].shape == (count, 2)
            and influences.shape == (count, 4)
            and weights.shape == (count, 4)
            and influences.min() >= 0
            and influences.max() < bones
            and weights.min() >= 0
            and bool(np.allclose(weights.sum(axis=1), 1, atol=1e-4))
        )

    numbered = isinstance(pose, dict) and all(isinstance(k, str) and numbers([v], 1) for k, v in pose.items())
    broken = [name for name, item in groups["skin"].items() if not skin(name, item)]
    broken += [name for name, item in groups["part"].items() if not mesh(name, item, "part")]
    if not numbered or broken or set(groups["skin"]) & set(groups["part"]):
        raise ValueError(f"Invalid drawn parts in {path.name}: expected a pose and whole skins and parts, not {broken or 'this'}")
    maps = {name: read_map(resolve_asset(file, roots)) for name, file in stated["maps"].items()}
    return {"skins": groups["skin"], "parts": groups["part"], "pose": pose, "maps": maps}


def encode_stl(points, faces):
    triangles = points[faces]
    normal = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    length = np.linalg.norm(normal, axis=1)
    valid = length > 0
    records = np.zeros(valid.sum(), dtype=STL_FACE)
    records["vertices"] = triangles[valid]
    records["normal"] = normal[valid] / length[valid, None]
    return bytes(80) + struct.pack("<I", len(records)) + records.tobytes()


def convex_hull(points):
    """The convex hull of a point set, with its faces wound outward."""
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    triangles = points[faces]
    normal = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    reverse = (normal * hull.equations[:, :3]).sum(axis=1) < 0
    faces[reverse] = faces[reverse][:, [0, 2, 1]]
    return hull, faces


def cell_hulls(surfaces, counts, sectors=1, through=None, about=2):
    """The convex parts a drawn surface collides as when it gives no collision files: the points of the convex hull of
    what the surface has in each cell of a grid over its bounds, cell by cell in grid order. Along each axis the grid
    has a count of equal cells, or is cut at the given positions. With sectors, each cell is also cut into that many
    equal sectors about the line along the axis about, 0 to 2, through the point through, or through the middle of
    the bounds, as a round shell wants.
    surfaces are (points, faces) triangle meshes in one frame. A cell whose share of the surface is flat or empty has
    none."""
    triangles = np.concatenate([np.asarray(points, dtype=float)[np.asarray(faces)] for points, faces in surfaces])
    low, high = triangles.reshape(-1, 3).min(0), triangles.reshape(-1, 3).max(0)
    # The planes between the cells of each axis, and with them the two ends.
    cuts = [
        np.linspace(low[axis], high[axis], along + 1)[1:-1] if type(along) is int else np.array(along, dtype=float)
        for axis, along in enumerate(counts)
    ]
    ends = [np.concatenate([[-np.inf], cut, [np.inf]]) for cut in cuts]

    def cell(values, axis):
        return np.searchsorted(cuts[axis], values, side="right")

    # The two axes across the line the sectors turn about, in cyclic order, and where the line crosses them.
    plane = [(about + 1) % 3, (about + 2) % 3]
    center = np.array(through if through is not None else (low + high) / 2, dtype=float)[plane]

    def across(polygon, axis, limit, keep_below):
        """The part of a convex polygon on one side of a plane across an axis."""
        return within(polygon, polygon[:, axis] - limit if keep_below else limit - polygon[:, axis])

    def before(polygon, angle, keep_before):
        """The part of a convex polygon on one side of the half-plane at an angle about the center line."""
        ahead = (polygon[:, plane] - center) @ np.array([-np.sin(angle), np.cos(angle)])
        return within(polygon, ahead if keep_before else -ahead)

    def within(polygon, side):
        """The part of a convex polygon where side, a value at each corner that is linear over it, is not positive."""
        kept = []
        for k, point in enumerate(polygon):
            after, ahead = polygon[(k + 1) % len(polygon)], side[(k + 1) % len(polygon)]
            if side[k] <= 0:
                kept.append(point)
            if (side[k] < 0 < ahead) or (ahead < 0 < side[k]):
                kept.append(point + (after - point) * (side[k] / (side[k] - ahead)))
        return np.array(kept).reshape(-1, 3)

    def sector(points):
        return np.floor(np.arctan2(*(points[:, plane] - center).T[::-1]) % (2 * np.pi) / (2 * np.pi / sectors)).astype(int) % sectors

    shares = {}
    first = np.stack([cell(triangles[:, :, axis].min(1), axis) for axis in range(3)], axis=1)
    last = np.stack([np.searchsorted(cuts[axis], triangles[:, :, axis].max(1), side="left") for axis in range(3)], axis=1)
    whole = (first == last).all(1)
    if sectors > 1:
        # A triangle that touches the center line or reaches into another sector is cut.
        around = sector(triangles.reshape(-1, 3)).reshape(-1, 3)
        off = np.linalg.norm(triangles[:, :, plane] - center, axis=2).min(1) > 1e-9
        whole &= off & (around == around[:, :1]).all(1)
        first = np.concatenate([first, around[:, :1]], axis=1)
    for index, triangle in zip(first[whole], triangles[whole]):
        shares.setdefault(tuple(index), []).append(triangle)
    for triangle in triangles[~whole]:
        polygons = [((), triangle)]
        for axis in range(3):
            cut = []
            for index, polygon in polygons:
                reach = int(np.searchsorted(cuts[axis], polygon[:, axis].max(), side="left"))
                for k in range(int(cell(polygon[:, axis].min(), axis)), reach + 1):
                    part = across(polygon, axis, ends[axis][k], False)
                    part = across(part, axis, ends[axis][k + 1], True) if len(part) else part
                    if len(part) >= 3:
                        cut.append(((*index, k), part))
            polygons = cut
        if sectors > 1:
            cut = []
            for index, polygon in polygons:
                for k in range(sectors):
                    part = before(polygon, 2 * np.pi * k / sectors, False)
                    part = before(part, 2 * np.pi * (k + 1) / sectors, True) if len(part) else part
                    if len(part) >= 3:
                        cut.append(((*index, k), part))
            polygons = cut
        for index, polygon in polygons:
            shares.setdefault(tuple(int(k) for k in index), []).append(polygon)
    hulls = []
    for index in sorted(shares):
        points = np.unique(np.concatenate(shares[index]), axis=0)
        try:
            if len(points) >= 4 and ConvexHull(points).volume > 1e-9:
                hulls.append(points)
        except QhullError:
            pass
    if not hulls:
        raise ValueError("A drawn mesh that collides by cells has no cell with a volume")
    return hulls


def read_catalog(directory=None, only=None):
    """Validate the object catalog: one object per JSON file (including subdirectories), named by its stem, in name
    order. When `only` is given, validate and return only the named stems after checking stem uniqueness."""

    def pinned(file):
        """A file by its https URL, or by a member path inside the zip archive at that URL, with the SHA-256 of the
        file itself and its license."""
        return (
            isinstance(file, dict)
            and {"url", "sha256", "license"} <= set(file) <= {"url", "sha256", "license", "member"}
            and ("member" not in file or isinstance(file["member"], str) and MEMBER.fullmatch(file["member"]))
            and isinstance(file["url"], str)
            and file["url"].startswith("https://")
            and isinstance(file["sha256"], str)
            and re.fullmatch(r"[0-9a-f]{64}", file["sha256"]) is not None
            and isinstance(file["license"], str)
            and bool(file["license"])
        )

    def valid_geom(geom):
        if not isinstance(geom, dict) or (
            "posM" in geom and not numbers(geom["posM"], 3)
        ):
            return False
        if "quat" in geom and not (numbers(geom["quat"], 4) and any(geom["quat"])):
            return False
        # A colliding primitive may declare an affordance. A box that declares one stands square in the object.
        if "affordance" in geom and not (
            geom["affordance"] in AFFORDANCES
            and geom.get("type") in ("box", "cylinder", "sphere")
            and geom.get("collides") is not False
            and (geom.get("type") != "box" or "quat" not in geom or not any(geom["quat"][1:]))
        ):
            return False
        # A primitive may draw in its own color, and with "collides": false it is drawn only,
        # such as a marking on a face.
        if "color" in geom and not color(geom["color"]):
            return False
        if "collides" in geom and geom["collides"] is not False:
            return False
        # A colliding primitive with "drawn": false is a collision shape only, for a body that a mesh draws.
        if "drawn" in geom and (geom["drawn"] is not False or geom.get("collides") is False or "color" in geom):
            return False
        frame = {"type", "posM", "quat", "color", "collides", "drawn", "massKg", "affordance", "friction"}
        # A mesh without a texture may draw in its own color, as each material of a model drawn in several does.
        if geom.get("type") == "mesh" and set(geom) & {"drawn", "massKg"}:
            return False
        # A colliding primitive may carry its own share of the object's mass, as the steel head of a hammer on a
        # wooden handle does. The other colliding geoms share the rest in proportion to their volumes.
        if "massKg" in geom and (geom.get("collides") is False or not numbers([geom["massKg"]], 1, True)):
            return False
        # A colliding primitive may rub with its own friction, as the rim of a bowl whose bottom slides.
        if "friction" in geom and (
            geom.get("type") not in ("box", "cylinder", "sphere")
            or geom.get("collides") is False
            or not numbers(geom["friction"], 3, True)
        ):
            return False
        if geom.get("type") == "box":
            # A drawn-only box may be drawn in a pinned base colour texture, as a board's wood grain.
            return (
                set(geom) <= frame | {"halfSizeM", "texture"}
                and numbers(geom.get("halfSizeM"), 3, True)
                and (
                    "texture" not in geom
                    or geom.get("collides") is False and "color" not in geom and pinned(geom["texture"])
                )
            )
        if geom.get("type") == "cylinder":
            return set(geom) <= frame | {"radiusM", "halfHeightM"} and all(
                numbers([geom.get(k)], 1, True) for k in ("radiusM", "halfHeightM")
            )
        if geom.get("type") == "sphere":
            return set(geom) <= frame | {"radiusM"} and numbers(
                [geom.get("radiusM")], 1, True
            )
        # An ellipsoid is drawn only.
        if geom.get("type") == "ellipsoid":
            return (
                geom.get("collides") is False
                and set(geom) <= frame | {"radiiM"}
                and numbers(geom.get("radiiM"), 3, True)
            )
        def cells(value):
            """A grid over a drawn mesh's bounds, in its frame: the mesh collides as the convex hull of what it has
            in each cell. Each axis has a count of equal cells or the positions of its cuts, rising. Sectors about
            the line along the axis "about", z unless given, through the point throughM, or through the middle of
            the bounds, cut each cell further."""
            return (
                isinstance(value, dict)
                and {"cells"} <= set(value) <= {"cells", "sectors", "about", "throughM"}
                and ("sectors" not in value or type(value["sectors"]) is int and 3 <= value["sectors"] <= 24)
                and ("about" not in value or "sectors" in value and value["about"] in ("x", "y", "z"))
                and ("throughM" not in value or "sectors" in value and numbers(value["throughM"], 3))
                and isinstance(value["cells"], list)
                and len(value["cells"]) == 3
                and all(
                    1 <= n <= 12
                    if type(n) is int
                    else isinstance(n, list) and 1 <= len(n) <= 11 and numbers(n, len(n)) and sorted(set(n)) == n
                    for n in value["cells"]
                )
            )

        # A USD visual is drawn only, or collides by cells, at a uniform scale, from its root layer, the other layers its stage uses and the
        # albedo textures it draws, all below the root layer's directory, or only the meshes at and below one prim.
        visual = geom.get("visual")
        if geom.get("type") == "mesh" and "color" not in geom and isinstance(visual, dict) and USD_LAYER.search(str(visual.get("url"))):
            base = visual["url"].rsplit("/", 1)[0] + "/"
            files = [visual] + [f for k in ("layers", "textures") for f in (geom[k] if isinstance(geom.get(k), list) else [None])]
            names = [str(f.get("url"))[len(base) :] if isinstance(f, dict) else "" for f in files]
            return (
                set(geom) <= frame | {"visual", "layers", "textures", "scale", "prim", "triangles", "collision"}
                and ("triangles" not in geom or type(geom["triangles"]) is int and geom["triangles"] >= 100)
                and ("collision" not in geom if geom.get("collides") is False else cells(geom.get("collision")))
                and all(isinstance(geom.get(k), list) for k in ("layers", "textures"))
                and all(pinned(f) and "member" not in f and f["url"].startswith(base) for f in files)
                and all(MEMBER.fullmatch(n) for n in names)
                and len(set(names)) == len(names)
                and all(USD_LAYER.search(f["url"]) for f in geom["layers"])
                and all(f["url"].endswith(".png") for f in geom["textures"])
                and ("prim" not in geom or isinstance(geom["prim"], str) and USD_PRIM.fullmatch(geom["prim"]))
                and ("scale" not in geom or numbers([geom["scale"]], 1, True))
            )
        # A mesh draws its visual, a binary glTF, a glTF with its buffer or an OBJ, in its base colour texture if it
        # has one, at a uniform scale, or only the named node of a glTF scene that holds several objects. With
        # "collides": false it is drawn only; otherwise its collision files give its convex parts, or its cells do.
        collision = geom.get("collision")
        return (
            geom.get("type") == "mesh"
            and set(geom) <= frame | {"visual", "buffer", "texture", "scale", "collision", "node"}
            and ("node" not in geom or (isinstance(geom["node"], str) and geom["node"] != ""))
            and pinned(geom.get("visual"))
            and not ("color" in geom and "texture" in geom)
            and all(pinned(geom[k]) for k in ("buffer", "texture") if k in geom)
            and ("scale" not in geom or numbers([geom["scale"]], 1, True))
            and (
                "collision" not in geom
                if geom.get("collides") is False
                else cells(collision) or isinstance(collision, list) and len(collision) > 0 and all(map(pinned, collision))
            )
        )

    def valid_interior(value):
        return (
            isinstance(value, list)
            and len(value) == 2
            and all(numbers(corner, 3) for corner in value)
            and all(lo < hi for lo, hi in zip(*value, strict=True))
        )

    # A round interior is the upright cylinder of this radius about the interior box's vertical axis, within the box.
    def valid_radius(value, interior):
        return (
            valid_interior(interior)
            and numbers([value], 1, True)
            and all(2 * value <= hi - lo for lo, hi in zip(interior[0][:2], interior[1][:2], strict=True))
        )

    def color(value):
        return isinstance(value, str) and re.fullmatch(r"#[0-9a-f]{6}", value) is not None

    def valid_geoms(value):
        return isinstance(value, list) and len(value) > 0 and all(map(valid_geom, value))

    def has_mesh(value):
        """Whether geoms draw a pinned file, a mesh or a texture, whose source needs a credit."""
        return isinstance(value, list) and any(
            isinstance(g, dict) and (g.get("type") == "mesh" or "texture" in g) for g in value
        )

    def valid_joint(joint):
        """A hinge or slide joint in the part frame. Its range, in radians for a hinge and meters for a slide,
        holds the catalog pose at zero. Damping, friction loss and spring stiffness are non-negative, in those
        units per second, per joint unit and absolute. Armature, inertia the joint adds to the part in kg or
        kg m^2, is non-negative."""
        return (
            isinstance(joint, dict)
            and set(joint)
            <= {"type", "axis", "posM", "range", "damping", "frictionLoss", "stiffness", "springRef", "armature"}
            and joint.get("type") in ("hinge", "slide")
            and numbers(joint.get("axis"), 3)
            and any(joint["axis"])
            and ("posM" not in joint or numbers(joint["posM"], 3))
            and numbers(joint.get("range"), 2)
            and joint["range"][0] <= 0 <= joint["range"][1]
            and joint["range"][0] < joint["range"][1]
            and all(
                numbers([joint[k]], 1) and joint[k] >= 0
                for k in ("damping", "frictionLoss", "stiffness", "armature")
                if k in joint
            )
            and ("springRef" not in joint or numbers([joint["springRef"]], 1))
        )

    def valid_inertial(value):
        """A body's own center of mass and its inertia about it, as xx yy zz xy xz yz in the body's frame."""
        if not (
            isinstance(value, dict)
            and set(value) == {"comM", "inertiaKgM2"}
            and numbers(value["comM"], 3)
            and numbers(value["inertiaKgM2"], 6)
        ):
            return False
        xx, yy, zz, xy, xz, yz = value["inertiaKgM2"]
        moments = np.linalg.eigvalsh([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        # Positive principal moments none of which exceeds the sum of the other two, as any body's are.
        return moments[0] > 0 and moments[2] <= (moments[0] + moments[1]) * (1 + 1e-6)

    def own_mass(geoms, mass):
        """Geoms that carry their own mass leave some of the body's mass to at least one colliding geom that does not."""
        given = [g["massKg"] for g in geoms if isinstance(g, dict) and "massKg" in g]
        return not given or (
            sum(given) < mass
            and any(isinstance(g, dict) and g.get("collides") is not False and "massKg" not in g for g in geoms)
        )

    def collides(geoms):
        """Whether a body keeps at least one colliding geom to carry its mass."""
        return any(isinstance(g, dict) and g.get("collides") is not False for g in geoms)

    def valid_parts(value):
        """Moving parts, uniquely named, each a body of geoms on one joint: to the object's base, or to the part
        before it in the list that it names as its parent, as a lever on a door's leaf."""
        names = [p.get("name") for p in value if isinstance(p, dict)] if isinstance(value, list) else []
        return (
            len(names) == len(value) > 0
            and len(set(names)) == len(names)
            and all(
                set(p) <= {"name", "parent", "massKg", "inertial", "color", "friction", "posM", "quat", "geoms", "joint"}
                and ("parent" not in p or p["parent"] in names[: names.index(p["name"])])
                and ("inertial" not in p or valid_inertial(p["inertial"]))
                and isinstance(p["name"], str)
                and OBJECT_NAME.fullmatch(p["name"])
                and p["name"] != "base"
                and numbers([p.get("massKg")], 1, True)
                and ("color" not in p or color(p["color"]))
                and ("friction" not in p or numbers(p["friction"], 3, True))
                and numbers(p.get("posM"), 3)
                and ("quat" not in p or (numbers(p["quat"], 4) and any(p["quat"])))
                and valid_geoms(p.get("geoms"))
                and not any("affordance" in g for g in p["geoms"])
                and collides(p["geoms"])
                and own_mass(p["geoms"], p["massKg"])
                and valid_joint(p.get("joint"))
                for p in value
            )
        )

    def valid_sites(value, parts):
        """Named points of the object that a rule reads, as a spout's outlet or a spoon's bowl: each in the frame of
        the base, or of the part it names, with an axis where a direction belongs to it."""
        names = [s.get("name") for s in value if isinstance(s, dict)] if isinstance(value, list) else []
        return (
            len(names) == len(value) > 0
            and len(set(names)) == len(names)
            and all(
                set(s) <= {"name", "part", "posM", "axis"}
                and isinstance(s["name"], str)
                and OBJECT_NAME.fullmatch(s["name"])
                and numbers(s.get("posM"), 3)
                and ("axis" not in s or numbers(s["axis"], 3) and any(s["axis"]))
                and ("part" not in s or s["part"] in parts)
                for s in value
            )
        )

    def valid_seam(value, sites, parts):
        """A seam holds two of the object's bodies, its parts or its base, closed along the line between two sites of
        the first, in equal cells that a blade severs one by one."""
        if not (
            isinstance(value, dict)
            and set(value) == {"parts", "line", "cells", "reachM", "minLoadN", "toughnessJPerM"}
            and all(
                isinstance(value[k], list) and len(value[k]) == 2 and all(isinstance(n, str) for n in value[k])
                for k in ("parts", "line")
            )
        ):
            return False
        first, second = value["parts"]
        ends = [next((s for s in sites if s["name"] == name), None) for name in value["line"]]
        return (
            first != second
            and {first, second} <= {"base", *parts}
            and all(end is not None and end.get("part", "base") == first for end in ends)
            and any(a != b for a, b in zip(ends[0]["posM"], ends[1]["posM"], strict=True))
            and type(value["cells"]) is int
            and 1 <= value["cells"] <= SEAM_CELLS
            and numbers([value["reachM"], value["toughnessJPerM"]], 2, True)
            and numbers([value["minLoadN"]], 1)
            and value["minLoadN"] >= 0
        )

    def valid_blade(value, sites):
        """What cuts a seam: the object's collision shape within a radius of one of its sites."""
        return (
            isinstance(value, dict)
            and set(value) == {"site", "radiusM"}
            and value["site"] in [s["name"] for s in sites]
            and numbers([value["radiusM"]], 1, True)
        )

    catalog = []
    root = directory or CATALOG
    paths = {}
    for path in sorted(root.rglob("*.json")):
        if not path.is_file():
            continue
        if path.stem in paths:
            raise ValueError(
                f"Duplicate catalog object {path.stem}: "
                f"{paths[path.stem].relative_to(root)} and {path.relative_to(root)}"
            )
        paths[path.stem] = path
    if only is not None:
        wanted = set(only)
        unknown = sorted(wanted - set(paths))
        if unknown:
            raise ValueError(f"Unknown catalog object {unknown[0]} in {root}")
        selected = [(name, paths[name]) for name in sorted(wanted)]
    else:
        selected = sorted(paths.items())
    for name, path in selected:
        entry = json.loads(path.read_text())
        meshes = isinstance(entry, dict) and (
            has_mesh(entry.get("geoms"))
            or isinstance(entry.get("parts"), list)
            and any(isinstance(p, dict) and has_mesh(p.get("geoms")) for p in entry["parts"])
        )
        # A fixed marker is a weightless primitive shape that a task places and that touches nothing.
        marker = isinstance(entry, dict) and entry.get("marker") is True
        if not (
            OBJECT_NAME.fullmatch(name)
            and isinstance(entry, dict)
            and (
                set(entry) <= {"marker", "color", "geoms", "sites"}
                and not meshes
                and not any(
                    isinstance(g, dict) and ("drawn" in g or "massKg" in g or "affordance" in g)
                    for g in entry.get("geoms", [])
                )
                if marker
                else set(entry)
                <= {"massKg", "friction", "color", "geoms", "credit", "interiorM", "interiorRadiusM", "fixed", "parts"}
                | {"sites", "finish", "seam", "blade"}
                | {"angularDampingPerS", "linearDampingPerS", "angularSpeedLimitRadS", "inertial"}
                and (
                    "finish" not in entry
                    or isinstance(entry["finish"], dict)
                    and set(entry["finish"]) == {"roughness", "metallic"}
                    and numbers(list(entry["finish"].values()), 2)
                    and all(0 <= v <= 1 for v in entry["finish"].values())
                )
                and ("inertial" not in entry or valid_inertial(entry["inertial"]) and "fixed" not in entry)
                and all(
                    rate not in entry or numbers([entry[rate]], 1, True) and "fixed" not in entry
                    for rate in ("angularDampingPerS", "linearDampingPerS", "angularSpeedLimitRadS")
                )
                and ("interiorM" not in entry or valid_interior(entry["interiorM"]))
                and ("interiorRadiusM" not in entry or valid_radius(entry["interiorRadiusM"], entry.get("interiorM")))
                and ("fixed" not in entry or entry["fixed"] is True)
                and ("parts" not in entry or valid_parts(entry["parts"]))
                and numbers([entry.get("massKg")], 1, True)
                and numbers(entry.get("friction"), 3, True)
                and isinstance(entry.get("geoms"), list)
                and collides(entry["geoms"])
                and own_mass(entry["geoms"], entry["massKg"])
            )
            and color(entry.get("color"))
            and (
                "sites" not in entry
                or valid_sites(
                    entry["sites"],
                    [p.get("name") for p in entry["parts"] if isinstance(p, dict)]
                    if isinstance(entry.get("parts"), list)
                    else [],
                )
            )
            and ("seam" not in entry or valid_seam(entry["seam"], entry.get("sites", []), [p["name"] for p in entry.get("parts", [])]))
            and ("blade" not in entry or valid_blade(entry["blade"], entry.get("sites", [])))
            and isinstance(entry.get("geoms"), list)
            and len(entry["geoms"]) > 0
            and all(map(valid_geom, entry["geoms"]))
            and (not meshes or isinstance(entry.get("credit"), str) and entry["credit"])
        ):
            raise ValueError(
                f"Invalid catalog object {path.name}: expected a lowercase name, massKg, "
                "friction, a #rrggbb color, primitive or pinned mesh geoms of which at least "
                "one collides, credit for meshes, an optional finish of a roughness and a metallic from 0 to 1, "
                "an optional interiorM box with an optional positive "
                "interiorRadiusM that fits in it, \"fixed\": true and "
                "moving parts, a positive angularDampingPerS, linearDampingPerS and angularSpeedLimitRadS for an object that is not fixed, "
                'or "marker": true with a color and primitive geoms only. A '
                "primitive may have its own color and be drawn only with \"collides\": false, or "
                "collide only with \"drawn\": false, and a colliding primitive may carry its own massKg as long as "
                "another colliding geom shares the rest, and its own friction. An object that is not fixed, or a part, may "
                "give an inertial of its own: comM and inertiaKgM2 as xx yy zz xy xz yz about it, a body's. A colliding primitive of the base may declare an affordance, "
                f"one of {', '.join(AFFORDANCES)}, and a box that does stands square. A mesh has a pinned visual, an optional pinned "
                "buffer and texture, a positive scale, an optional glTF node name, and pinned collision files or "
                "\"collision\": {\"cells\": [x, y, z]}, each a count of 1 to 12 cells or a rising list of cut positions, with optional sectors, 3 to 24, about the line along the axis about, z unless given, through the point throughM, unless it has "
                "\"collides\": false. A USD visual is drawn only or collides by cells, with its pinned layers and textures below the root "
                "layer's directory and an optional prim path. A drawn-only box may have a pinned texture, which needs a "
                "credit as a mesh does. A part has a name other than base, massKg, posM, geoms of which at "
                "least one collides and a hinge or slide joint whose range holds zero, with optional "
                "non-negative damping, frictionLoss, stiffness and armature and a springRef. A seam names two different "
                "parts, or base, that it holds closed, as its line two sites of the first of them at different points, "
                f"from 1 to {SEAM_CELLS} cells, a positive reachM and toughnessJPerM and a non-negative minLoadN. A blade names a site and "
                "a positive radiusM"
            )
        catalog.append({"name": name, **entry})
    if not catalog:
        raise ValueError(f"No catalog objects in {root}")
    return catalog


def check_digest(content, file, origin):
    """Refuse a source file whose content differs from the digest the catalog pins."""
    actual = sha256(content).hexdigest()
    if actual != file["sha256"]:
        raise ValueError(
            f"Checksum mismatch for {file['url']} in {origin}: "
            f"expected {file['sha256']}, found {actual}"
        )


def task_object_names(task_paths):
    """Catalog objects referenced by one or more task (or scene) JSON files, following local `scene.extends` files.
    A scene object is the catalog object of its name, or an instance of the one it names as its asset."""
    names = set()

    def walk_scene(scene, base_dir):
        if not isinstance(scene, dict):
            return
        extends = scene.get("extends")
        if isinstance(extends, str) and extends.endswith(".json"):
            parent = (base_dir / extends).resolve()
            if parent.is_file():
                walk_scene(json.loads(parent.read_text()), parent.parent)
        for obj in scene.get("objects") or ():
            if isinstance(obj, dict) and isinstance(obj.get("asset", obj.get("name")), str):
                names.add(obj.get("asset", obj["name"]))

    for raw in task_paths:
        path = Path(raw).resolve()
        doc = json.loads(path.read_text())
        if isinstance(doc, dict) and "scene" in doc:
            walk_scene(doc["scene"], path.parent)
        elif isinstance(doc, dict):
            walk_scene(doc, path.parent)
    return sorted(names)


OSS_HOST_RE = re.compile(r"^([a-z0-9][a-z0-9-]{1,61}[a-z0-9])\.oss-([a-z0-9-]+?)(-internal)?\.aliyuncs\.com$")


def oss_endpoint_info(url):
    """Parse an Aliyun OSS virtual-hosted URL into (request_url, bucket, region_id, host), applying optional
    intranet endpoint rewriting when `YMIR_OSS_USE_INTERNAL=1` or `YMIR_OSS_INTERNAL_REGION` matches."""
    parsed = urllib.parse.urlsplit(url)
    match = OSS_HOST_RE.fullmatch((parsed.hostname or "").lower())
    if not match:
        return None
    bucket, region_id, internal = match.groups()
    host = parsed.netloc
    internal_region = os.environ.get("YMIR_OSS_INTERNAL_REGION", "").strip().lower()
    use_internal = os.environ.get("YMIR_OSS_USE_INTERNAL") == "1" or (
        internal_region and internal_region == region_id
    )
    if use_internal and not internal:
        new_host = f"{bucket}.oss-{region_id}-internal.aliyuncs.com"
        host = f"{new_host}:{parsed.port}" if parsed.port else new_host
        url = urllib.parse.urlunsplit((parsed.scheme, host, parsed.path, parsed.query, parsed.fragment))
    return url, bucket, region_id, host


def oss_credentials():
    """Aliyun OSS credentials from environment variables (`YMIR_OSS_*` or `OSS_*`), falling back to the active
    `aliyun` CLI profile (`~/.aliyun/config.json`) unless `YMIR_OSS_NO_CLI_CONFIG=1`."""
    for ak_key, sk_key, token_key in (
        ("YMIR_OSS_ACCESS_KEY_ID", "YMIR_OSS_ACCESS_KEY_SECRET", "YMIR_OSS_SECURITY_TOKEN"),
        ("OSS_ACCESS_KEY_ID", "OSS_ACCESS_KEY_SECRET", "OSS_SECURITY_TOKEN"),
    ):
        ak = os.environ.get(ak_key, "").strip()
        sk = os.environ.get(sk_key, "").strip()
        if ak and sk:
            token = os.environ.get(token_key, "").strip() or None
            return ak, sk, token
    if os.environ.get("YMIR_OSS_NO_CLI_CONFIG") == "1":
        return None
    config_path = Path.home() / ".aliyun" / "config.json"
    if not config_path.is_file():
        return None
    try:
        cfg = json.loads(config_path.read_text())
        current = cfg.get("current")
        profile = next((p for p in cfg.get("profiles", []) if p.get("name") == current), None)
        if profile and profile.get("mode") == "AK":
            ak = (profile.get("access_key_id") or "").strip()
            sk = (profile.get("access_key_secret") or "").strip()
            token = (profile.get("sts_token") or "").strip() or None
            if ak and sk:
                return ak, sk, token
    except (OSError, ValueError):
        return None
    return None


def sign_oss_v4(url, bucket, region_id, host, method="GET", headers=None, credentials=None, now=None):
    """Build Aliyun OSS V4 (`OSS4-HMAC-SHA256`) signed headers for `GET`/`HEAD` requests."""
    ak, sk, token = credentials
    moment = now or datetime.now(timezone.utc)
    date_stamp = moment.strftime("%Y%m%d")
    amz_date = moment.strftime("%Y%m%dT%H%M%SZ")
    payload_hash = "UNSIGNED-PAYLOAD"

    parsed = urllib.parse.urlsplit(url)
    # CanonicalURI includes `/{bucket}` before the object path, with each segment percent-encoded.
    raw_path = urllib.parse.unquote(parsed.path or "/")
    canonical_uri = f"/{bucket}" + urllib.parse.quote(raw_path if raw_path.startswith("/") else "/" + raw_path, safe="/")
    query_pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    canonical_query = "&".join(
        f"{urllib.parse.quote(k, safe='')}={urllib.parse.quote(v, safe='')}"
        for k, v in sorted(query_pairs)
    )

    out_headers = dict(headers or {})
    out_headers["x-oss-content-sha256"] = payload_hash
    out_headers["x-oss-date"] = amz_date
    if token:
        out_headers["x-oss-security-token"] = token

    signed_map = {"host": host}
    for k, v in out_headers.items():
        lk = k.lower()
        if lk in ("content-type", "content-md5") or lk.startswith("x-oss-"):
            signed_map[lk] = str(v).strip()
    canonical_headers = "".join(f"{k}:{signed_map[k]}\n" for k in sorted(signed_map))
    additional_headers = "host"
    canonical_request = "\n".join(
        [method.upper(), canonical_uri, canonical_query, canonical_headers, additional_headers, payload_hash]
    )

    scope = f"{date_stamp}/{region_id}/oss/aliyun_v4_request"
    string_to_sign = "\n".join(
        ["OSS4-HMAC-SHA256", amz_date, scope, sha256(canonical_request.encode("utf-8")).hexdigest()]
    )

    def _hmac(key, msg):
        return hmac.new(key, msg.encode("utf-8"), sha256).digest()

    k_date = _hmac(("aliyun_v4" + sk).encode("utf-8"), date_stamp)
    k_region = _hmac(k_date, region_id)
    k_service = _hmac(k_region, "oss")
    k_signing = _hmac(k_service, "aliyun_v4_request")
    signature = hmac.new(k_signing, string_to_sign.encode("utf-8"), sha256).hexdigest()

    out_headers["Authorization"] = (
        f"OSS4-HMAC-SHA256 Credential={ak}/{scope},AdditionalHeaders={additional_headers},Signature={signature}"
    )
    return out_headers


def urlopen_asset(url, method="GET", headers=None, timeout=300):
    """Open a pinned asset URL. For Aliyun OSS hosts, try anonymous access first (supporting public buckets and
    cross-account public objects); on HTTP 403 retry with Aliyun OSS V4 signing when credentials are available."""
    oss = oss_endpoint_info(url)
    target_url = oss[0] if oss else url
    req_headers = dict(headers or {})
    try:
        return urllib.request.urlopen(
            urllib.request.Request(target_url, headers=req_headers, method=method), timeout=timeout
        )
    except urllib.error.HTTPError as err:
        if err.code != 403 or not oss:
            raise
        creds = oss_credentials()
        if not creds:
            raise RuntimeError(
                f"HTTP 403 downloading private OSS asset {url}: set YMIR_OSS_ACCESS_KEY_ID and "
                "YMIR_OSS_ACCESS_KEY_SECRET (or configure aliyun CLI)."
            ) from err
        _, bucket, region_id, host = oss
        signed_headers = sign_oss_v4(target_url, bucket, region_id, host, method=method, headers=req_headers, credentials=creds)
        return urllib.request.urlopen(
            urllib.request.Request(target_url, headers=signed_headers, method=method), timeout=timeout
        )


class RemoteFile(io.RawIOBase):
    """A file at a URL, read by HTTP range requests, so that one member of a zip archive downloads alone."""

    def __init__(self, url):
        super().__init__()
        with urlopen_asset(url, method="HEAD", timeout=60) as response:
            self.url, self.size = response.geturl(), int(response.headers["Content-Length"])
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = (offset, self.position + offset, self.size + offset)[whence]
        return self.position

    def readinto(self, buffer):
        count = min(len(buffer), self.size - self.position)
        if count <= 0:
            return 0
        span = f"bytes={self.position}-{self.position + count - 1}"
        for attempt in range(3):
            try:
                with urlopen_asset(self.url, headers={"Range": span}, timeout=300) as response:
                    if response.status != 206:
                        raise ValueError(f"{self.url} does not serve byte ranges")
                    data = response.read()
                break
            except OSError:
                if attempt == 2:
                    raise
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


def mirror_url_for(file):
    """When `YMIR_ASSET_MIRROR` is set to a content-addressed base URL (such as
    `https://example-bucket.oss-cn-beijing.aliyuncs.com/ymir/cache`), return `<mirror>/<sha256>` unless the pinned
    URL already sits on the same host."""
    mirror = os.environ.get("YMIR_ASSET_MIRROR", "").strip().rstrip("/")
    if not mirror:
        return None
    mirror_host = urllib.parse.urlsplit(mirror).hostname
    file_host = urllib.parse.urlsplit(file["url"]).hostname
    if mirror_host and file_host and mirror_host.lower() == file_host.lower():
        return None
    return f"{mirror}/{file['sha256']}"


def fetch(file, cache):
    """A pinned source file, downloaded into the content-addressed cache on first use. When `YMIR_ASSET_MIRROR` is
    set, tries `<mirror>/<sha256>` first (falling back to the upstream URL on 404). Otherwise a zip member is read
    from the remote archive by byte ranges, and its own digest is checked."""
    path = cache / file["sha256"]
    if not path.is_file():
        content = None
        mirrored = mirror_url_for(file)
        if mirrored:
            try:
                print(f"Downloading {mirrored} (mirror for {file['url']})", file=sys.stderr)
                with urlopen_asset(mirrored, timeout=300) as response:
                    content = response.read()
                check_digest(content, file, "the mirror")
            except urllib.error.HTTPError as err:
                if err.code != 404:
                    raise
                content = None
        if content is None:
            member = file.get("member")
            print(f"Downloading {file['url']}" + (f" member {member}" if member else ""), file=sys.stderr)
            if member:
                with zipfile.ZipFile(io.BufferedReader(RemoteFile(file["url"]), 1 << 20)) as archive:
                    content = archive.read(member)
            else:
                with urlopen_asset(file["url"], timeout=300) as response:
                    content = response.read()
            check_digest(content, file, "the download")
        cache.mkdir(parents=True, exist_ok=True)
        staged = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        staged.write_bytes(content)
        os.replace(staged, path)
    content = path.read_bytes()
    check_digest(content, file, str(path))
    return content


def read_gltf(doc, data, label, node=None):
    """Each triangle primitive of a glTF 2.0 document whose one buffer holds data, in its scene frame: its points,
    faces, texture coordinates with the origin at the image's top left or None, and its base colour image when the
    file embeds it as a PNG, or None. With node, only the primitives of the scene node of that name and its
    children."""
    if doc.get("extensionsRequired"):
        raise ValueError(
            f"{label}: unsupported glTF extensions {doc['extensionsRequired']}"
        )
    if len(doc.get("buffers", [])) != 1:
        raise ValueError(f"{label}: expected one buffer")

    def view_bytes(index):
        view = doc["bufferViews"][index]
        start = view.get("byteOffset", 0)
        if view.get("buffer", 0) != 0 or start + view["byteLength"] > len(data):
            raise ValueError(f"{label}: unsupported buffer view {index}")
        return data[start : start + view["byteLength"]]

    def accessor(index, kind, width):
        a = doc["accessors"][index]
        view = doc["bufferViews"][a["bufferView"]]
        dtype = np.dtype(GLB_COMPONENTS[a["componentType"]])
        stride = view.get("byteStride", dtype.itemsize * width)
        start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        end = start + stride * (a["count"] - 1) + dtype.itemsize * width
        if (
            "sparse" in a
            or a["type"] != kind
            or a.get("normalized")
            or view.get("buffer", 0) != 0
            or a["count"] < 1
            or end > min(len(data), view.get("byteOffset", 0) + view["byteLength"])
        ):
            raise ValueError(f"{label}: unsupported accessor {index}")
        return np.ndarray(
            (a["count"], width), dtype, data, start, (stride, dtype.itemsize)
        )

    def base_color(primitive):
        """The embedded PNG that colours a primitive, if any. A Basis Universal image has no source here."""
        if "material" not in primitive:
            return None
        info = doc["materials"][primitive["material"]].get("pbrMetallicRoughness", {}).get("baseColorTexture")
        source = doc["textures"][info["index"]].get("source") if info else None
        image = doc["images"][source] if source is not None else {}
        if image.get("mimeType") != "image/png" or "bufferView" not in image:
            return None
        return bytes(view_bytes(image["bufferView"]))

    meshes = []

    found = node is None

    def visit(index, parent, chosen):
        nonlocal found
        node = doc["nodes"][index]
        if not chosen and node.get("name") == wanted:
            chosen = found = True
        local = np.eye(4)
        if "matrix" in node:
            local = np.array(node["matrix"], dtype=float).reshape(4, 4).T
        else:
            rotation = Rotation.from_quat(
                node.get("rotation", [0, 0, 0, 1])
            ).as_matrix()
            local[:3, :3] = rotation * np.array(
                node.get("scale", [1, 1, 1]), dtype=float
            )
            local[:3, 3] = node.get("translation", [0, 0, 0])
        frame = parent @ local
        for primitive in (
            doc["meshes"][node["mesh"]]["primitives"] if "mesh" in node and chosen else ()
        ):
            if primitive.get("mode", 4) != 4:
                raise ValueError(f"{label}: expected triangle primitives")
            attributes = primitive["attributes"]
            points = accessor(attributes["POSITION"], "VEC3", 3).astype(float)
            points = points @ frame[:3, :3].T + frame[:3, 3]
            if "indices" in primitive:
                faces = accessor(primitive["indices"], "SCALAR", 1).reshape(-1, 3)
            else:
                faces = np.arange(len(points)).reshape(-1, 3)
            if faces.max() >= len(points):
                raise ValueError(f"{label}: vertex index out of range")
            uv = None
            if "TEXCOORD_0" in attributes:
                uv = accessor(attributes["TEXCOORD_0"], "VEC2", 2)
                if uv.dtype != np.float32 or len(uv) != len(points):
                    raise ValueError(f"{label}: expected float texture coordinates")
                uv = uv.astype(float)
            meshes.append((points, faces.astype(np.int32), uv, base_color(primitive)))
        for child in node.get("children", ()):
            visit(child, frame, chosen)

    wanted = node
    for index in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        visit(index, np.eye(4), node is None)
    if not found:
        raise ValueError(f"{label}: no scene node named {node}")
    if not meshes:
        raise ValueError(f"{label}: no triangles")
    return meshes


def read_glb(content, label):
    """The JSON document and binary chunk of a binary glTF 2.0 file."""
    magic, version, length = struct.unpack_from("<4sII", content)
    if magic != b"glTF" or version != 2 or length != len(content):
        raise ValueError(f"{label}: expected a binary glTF 2.0 file")
    chunks, offset = {}, 12
    while offset + 8 <= length:
        size, kind = struct.unpack_from("<II", content, offset)
        chunks.setdefault(kind, content[offset + 8 : offset + 8 + size])
        offset += 8 + size
    return json.loads(chunks[0x4E4F534A]), chunks.get(0x004E4942, b"")


def read_obj(content, label):
    """The triangles of a Wavefront OBJ file, with texture coordinates moved to an origin at the image's top left
    when every corner has one. Polygons are split into fans."""
    points, coords, corners, counts = [], [], [], []
    for line in content.decode("utf-8", "replace").splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "v":
            points.append(fields[1:4])
        elif fields[0] == "vt":
            coords.append(fields[1:3])
        elif fields[0] == "f":
            counts.append(len(fields) - 1)
            for field in fields[1:]:
                refs = field.split("/")
                corners.append((int(refs[0]), int(refs[1]) if len(refs) > 1 and refs[1] else 0))
    if not counts or min(counts) < 3:
        raise ValueError(f"{label}: expected an OBJ file of polygons")
    points, coords = np.array(points, dtype=float), np.array(coords, dtype=float).reshape(-1, 2)
    refs = np.array(corners)
    # OBJ counts from one, and a negative reference from the end of the list read so far.
    for column, total in ((0, len(points)), (1, len(coords))):
        refs[:, column] = np.where(refs[:, column] < 0, total + refs[:, column], refs[:, column] - 1)
    textured = len(coords) > 0 and (refs[:, 1] >= 0).all()
    if refs[:, 0].min() < 0 or refs[:, 0].max() >= len(points) or (textured and refs[:, 1].max() >= len(coords)):
        raise ValueError(f"{label}: vertex index out of range")
    # One vertex per distinct pair of point and texture coordinate.
    pairs, corner = np.unique(refs if textured else refs[:, :1], axis=0, return_inverse=True)
    corner = corner.reshape(-1)
    starts = np.cumsum([0] + counts[:-1])
    faces = np.array(
        [[corner[a], corner[a + k], corner[a + k + 1]] for a, n in zip(starts, counts, strict=True) for k in range(1, n - 1)],
        dtype=np.int32,
    )
    uv = None
    if textured:
        uv = coords[pairs[:, 1]] * [1, -1] + [0, 1]
    return [(points[pairs[:, 0]], faces, uv, None)]


def read_mesh(content, label, buffer=None, node=None):
    """The primitives of a mesh file: a binary glTF, a glTF document with its one buffer, or an OBJ. A glTF may be
    narrowed to one named scene node."""
    if content[:4] == b"glTF":
        return read_gltf(*read_glb(content, label), label, node)
    if content.lstrip()[:1] == b"{":
        if buffer is None:
            raise ValueError(f"{label}: a glTF document needs its pinned buffer")
        return read_gltf(json.loads(content), buffer, label, node)
    if node is not None:
        raise ValueError(f"{label}: only a glTF scene has named nodes")
    return read_obj(content, label)


def read_usd(files, root, label, prim=None):
    """The drawn meshes of the OpenUSD stage whose root layer is root, composed from files alone, a map of relative
    paths to contents. With prim, only the meshes at and below that prim path. Points are in meters with z up, in
    the stage's world frame. Faces are grouped by their bound material's UsdPreviewSurface diffuse colour: one group
    per albedo texture, with texture coordinates moved to an origin at the image's top left, and one per constant
    colour, in sRGB. Returns the groups as (points, faces, uv, texture) with texture a relative path or an sRGB
    colour, and the relative paths of the other layers and of the textures the stage used."""
    from pxr import Usd, UsdGeom, UsdShade  # usd-core is needed only by USD sources.

    def connected(value):
        sources = value.GetConnectedSources()[0] if value else []
        return UsdShade.Shader(sources[0].source.GetPrim()) if sources else None

    def appearance(material):
        """The relative path of a material's albedo texture and the transform of its texture coordinates, or its
        constant linear colour."""
        shader = material.ComputeSurfaceSource()[0] if material else None
        if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
            raise ValueError(f"{label}: {material.GetPath() if material else 'a mesh'} has no UsdPreviewSurface")
        diffuse = shader.GetInput("diffuseColor")
        texture = connected(diffuse)
        if texture is None:
            return (diffuse.Get() if diffuse and diffuse.Get() is not None else (0.18, 0.18, 0.18)), None, None
        if texture.GetIdAttr().Get() != "UsdUVTexture":
            raise ValueError(f"{label}: the diffuse colour of {material.GetPath()} is not a UsdUVTexture")
        for name, plain in (("scale", (1, 1, 1, 1)), ("bias", (0, 0, 0, 0))):
            value = texture.GetInput(name)
            if value and value.Get() is not None and tuple(value.Get()) != plain:
                raise ValueError(f"{label}: the albedo of {material.GetPath()} has a {name}")
        # The file, anchored to the layer that gives it, whether or not it is among the files.
        source = texture.GetInput("file")
        attribute = (source.GetValueProducingAttributes() or [source.GetAttr()])[0]
        asset, stack = attribute.Get(), attribute.GetPropertyStack(Usd.TimeCode.Default())
        path = Path(stack[0].layer.ComputeAbsolutePath(asset.path)).resolve() if asset and asset.path and stack else None
        if path is None or not path.is_relative_to(top):
            raise ValueError(f"{label}: the albedo {asset.path if asset else None} of {material.GetPath()} is not pinned")
        reader, transform = connected(texture.GetInput("st")), (1, 1, 0, 0, 0)
        if reader is not None and reader.GetIdAttr().Get() == "UsdTransform2d":
            values = [reader.GetInput(k).Get() if reader.GetInput(k) else None for k in ("scale", "rotation", "translation")]
            scale, rotation, translation = (d if v is None else v for v, d in zip(values, ((1, 1), 0, (0, 0))))
            transform = (*scale, float(rotation), *translation)
            reader = connected(reader.GetInput("in"))
        if reader is None or reader.GetIdAttr().Get() != "UsdPrimvarReader_float2":
            raise ValueError(f"{label}: the albedo of {material.GetPath()} does not read a texture coordinate primvar")
        return path.relative_to(top).as_posix(), str(reader.GetInput("varname").Get()), transform

    with tempfile.TemporaryDirectory() as directory:
        top = Path(directory).resolve()
        for name, content in files.items():
            (top / name).parent.mkdir(parents=True, exist_ok=True)
            (top / name).write_bytes(content)
        stage = Usd.Stage.Open(str(top / root), Usd.Stage.LoadAll)
        if stage.GetCompositionErrors():
            raise ValueError(f"{label}: {stage.GetCompositionErrors()[0]}")
        layers = set()
        for layer in stage.GetUsedLayers():
            if layer.anonymous:
                continue
            path = Path(layer.realPath).resolve()
            if not path.is_relative_to(top):
                raise ValueError(f"{label}: the stage uses the unpinned layer {layer.identifier}")
            layers.add(path.relative_to(top).as_posix())
        up, unit = UsdGeom.GetStageUpAxis(stage), UsdGeom.GetStageMetersPerUnit(stage)
        if up not in ("Y", "Z"):
            raise ValueError(f"{label}: unsupported up axis {up}")
        # A y-up stage turns a quarter turn about x, so that its y axis points up as z.
        turn = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]) if up == "Y" else np.eye(3)
        start = stage.GetPrimAtPath(prim) if prim else stage.GetPseudoRoot()
        if not start:
            raise ValueError(f"{label}: no prim {prim}")
        groups = {}
        for item in Usd.PrimRange(start, Usd.TraverseInstanceProxies()):
            image = UsdGeom.Imageable(item)
            if not item.IsA(UsdGeom.Mesh) or image.ComputeVisibility() == UsdGeom.Tokens.invisible:
                continue
            if image.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
                continue
            mesh = UsdGeom.Mesh(item)
            counts = np.array(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
            indices = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
            world = np.array(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            points = np.array(mesh.GetPointsAttr().Get(), dtype=float)
            points = (points @ world[:3, :3] + world[3, :3]) * unit @ turn.T
            # Each polygon splits into a fan of triangles, given as positions in the face-vertex list.
            starts = np.cumsum(np.r_[0, counts[:-1]])
            face_of = np.repeat(np.arange(len(counts)), np.maximum(counts - 2, 0))
            step = np.arange(len(face_of)) - np.repeat(np.cumsum(np.r_[0, np.maximum(counts - 2, 0)[:-1]]), np.maximum(counts - 2, 0))
            fan = np.stack([starts[face_of], starts[face_of] + step + 1, starts[face_of] + step + 2], axis=1)
            if (mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded) != (np.linalg.det(world[:3, :3]) < 0):
                fan = fan[:, ::-1]
            binding = UsdShade.MaterialBindingAPI(item)
            material = np.full(len(counts), -1)
            materials = [binding.ComputeBoundMaterial()[0]]
            for subset in binding.GetMaterialBindSubsets():
                materials.append(UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()[0])
                material[np.array(subset.GetIndicesAttr().Get(), dtype=np.int64)] = len(materials) - 2
            for k, bound in enumerate(materials):
                corners = fan[material[face_of] == k - 1].reshape(-1)
                if len(corners) == 0:
                    continue
                texture, varname, transform = appearance(bound)
                uv = None
                if varname is not None:
                    primvar = UsdGeom.PrimvarsAPI(item).GetPrimvar(varname)
                    values = np.array(primvar.ComputeFlattened(), dtype=float) if primvar and primvar.HasValue() else None
                    kind = primvar.GetInterpolation() if values is not None else None
                    if kind not in (UsdGeom.Tokens.faceVarying, UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying):
                        raise ValueError(f"{label}: {item.GetPath()} has no per-vertex texture coordinates {varname}")
                    uv = values[corners if kind == UsdGeom.Tokens.faceVarying else indices[corners]]
                    sx, sy, degrees, tx, ty = transform
                    turned = np.radians(degrees)
                    uv = uv * [sx, sy] @ np.array([[np.cos(turned), np.sin(turned)], [-np.sin(turned), np.cos(turned)]])
                    uv = (uv + [tx, ty]) * [1, -1] + [0, 1]
                else:
                    # sRGB, as catalog colours are, from the linear colour the shader gives.
                    linear = np.clip(np.array(texture, dtype=float)[:3], 0, 1)
                    texture = tuple(
                        float(v) for v in np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
                    )
                groups.setdefault(texture, []).append((points[indices[corners]], uv))
    if not groups:
        raise ValueError(f"{label}: no drawn meshes" + (f" at {prim}" if prim else ""))
    drawn = []
    for texture, pieces in groups.items():
        # One vertex per distinct pair of position and texture coordinate.
        corners = np.concatenate([np.c_[p, uv] if uv is not None else p for p, uv in pieces])
        rows, faces = np.unique(corners, axis=0, return_inverse=True)
        uv = rows[:, 3:] if isinstance(texture, str) else None
        drawn.append((rows[:, :3], faces.reshape(-1, 3).astype(np.int32), uv, texture))
    textures = {t for *_, t in drawn if isinstance(t, str)}
    return drawn, layers - {root}, textures


def encode_png(image):
    """An 8-bit RGB PNG of an image given as rows of pixels, each row with the PNG filter that leaves the smallest
    residuals."""
    height, width, _ = image.shape
    rows = image.reshape(height, width * 3).astype(np.int16)
    left, up, corner = np.zeros_like(rows), np.zeros_like(rows), np.zeros_like(rows)
    left[:, 3:], up[1:], corner[1:, 3:] = rows[:, :-3], rows[:-1], rows[:-1, :-3]
    guess = left + up - corner
    near = np.where(
        (abs(guess - left) <= abs(guess - up)) & (abs(guess - left) <= abs(guess - corner)),
        left,
        np.where(abs(guess - up) <= abs(guess - corner), up, corner),
    )
    filtered = np.stack([rows, rows - left, rows - up, rows - (left + up) // 2, rows - near]) % 256
    cost = np.abs(filtered.astype(np.uint8).astype(np.int8).astype(np.int32)).sum(axis=2)
    kind = cost.argmin(axis=0)
    scan = np.concatenate([kind[:, None], filtered[kind, np.arange(height)]], axis=1).astype(np.uint8)

    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    return (
        PNG_SIGNATURE
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(scan.tobytes(), 9))
        + chunk(b"IEND", b"")
    )


def texture_png(content, label, extent):
    """A base colour PNG as MuJoCo decodes it, halved while a side exceeds TEXTURE_PIXELS or TEXTURE_PIXELS_PER_M
    times the extent in meters and both sides are even, and encoded again."""
    if content[:8] != PNG_SIGNATURE:
        raise ValueError(f"{label}: expected a PNG base colour texture")
    decoded = mujoco.MjModel.from_xml_string(
        '<mujoco><asset><texture name="t" type="2d" file="t.png"/></asset></mujoco>', {"t.png": content}
    )
    height, width = int(decoded.tex_height[0]), int(decoded.tex_width[0])
    image = decoded.tex_data.reshape(height, width, int(decoded.tex_nchannel[0]))[:, :, :3].astype(float)
    limit = min(TEXTURE_PIXELS, TEXTURE_PIXELS_PER_M * extent)
    while max(height, width) > limit and height % 2 == 0 and width % 2 == 0:
        height, width = height // 2, width // 2
        image = image.reshape(height, 2, width, 2, 3).mean(axis=(1, 3))
    return encode_png(np.round(image).astype(np.uint8))


def encode_obj(points, faces, uv):
    """An OBJ file of triangles with one texture coordinate per vertex, in OBJ's origin at the image's bottom left."""
    corners = points[faces]
    faces = faces[np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) > 0]
    lines = [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in points]
    lines += [f"vt {u:.9g} {1 - v:.9g}" for u, v in uv]
    lines += [f"f {a}/{a} {b}/{b} {c}/{c}" for a, b, c in faces + 1]
    return ("\n".join(lines) + "\n").encode()


def usd_files(geom):
    """The pinned files of a USD visual by their paths relative to its root layer's directory."""
    base = geom["visual"]["url"].rsplit("/", 1)[0] + "/"
    return {f["url"][len(base) :]: f for f in (geom["visual"], *geom["layers"], *geom["textures"])}


def box_mesh(half):
    """The six faces of a box as triangles with texture coordinates. Each face takes the part of the texture that its
    size takes of the box's longest side, so the texture keeps one scale over the whole box."""
    half = np.asarray(half, dtype=float)
    side = 2 * half.max()
    points, faces, uv = [], [], []
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        for sign in (1, -1):
            corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
            if sign < 0:
                corners.reverse()
            n = len(points)
            for i, j in corners:
                point = np.zeros(3)
                point[a], point[b], point[c] = sign * half[a], i * half[b], j * half[c]
                points.append(point)
                uv.append([(1 + i) * half[b] / side, (1 + j) * half[c] / side])
            faces += [[n, n + 1, n + 2], [n, n + 2, n + 3]]
    return np.array(points), np.array(faces), np.array(uv)


def simplify_drawn(points, faces, uv, budget):
    """A drawn mesh piece with at most about budget triangles, by quadric edge collapses that leave its open borders
    in place: its texture seams, where vertices are split by texture coordinates, and its edges against other
    materials' pieces. A vertex that moves takes the texture coordinates of the nearest point on the original
    triangles around the vertices it gathered, all in one texture island. A piece within budget stays as it is."""
    if len(faces) <= budget:
        return points, faces, uv
    # Aggressiveness 3 rather than the default 7 keeps the surface within about half a millimetre at the budgets
    # the catalog sets; lower values stall above the budget.
    moved, kept, collapses = fast_simplification.simplify(
        points, faces, target_count=budget, agg=3, preserve_border=True, return_collapses=True
    )
    if uv is None:
        return moved, kept.astype(np.int32), None
    mapping = fast_simplification.replay_simplification(points, faces, collapses)[2]
    # Each original triangle is a candidate for every vertex one of its corners went to.
    pairs = np.unique(np.c_[mapping[faces].reshape(-1), np.repeat(np.arange(len(faces)), 3)], axis=0)
    vertex, triangle = pairs[:, 0], pairs[:, 1]
    a, b, c = (points[faces[triangle, k]] for k in range(3))
    weights = closest_barycentric(moved[vertex], a, b, c)
    gap = np.linalg.norm(moved[vertex] - (weights[:, :1] * a + weights[:, 1:2] * b + weights[:, 2:] * c), axis=1)
    order = np.lexsort((gap, vertex))
    first = order[np.r_[True, vertex[order][1:] != vertex[order][:-1]]]
    coords = np.zeros((len(moved), 2))
    corners = uv[faces[triangle[first]]]
    coords[vertex[first]] = (weights[first, :, None] * corners).sum(axis=1)
    return moved, kept.astype(np.int32), coords


def closest_barycentric(p, a, b, c):
    """Barycentric weights of the point of each triangle (a, b, c) closest to p, row by row (Ericson, Real-Time
    Collision Detection, 5.1.5)."""
    ab, ac = b - a, c - a
    d1, d2 = ((ab * (p - a)).sum(1), (ac * (p - a)).sum(1))
    d3, d4 = ((ab * (p - b)).sum(1), (ac * (p - b)).sum(1))
    d5, d6 = ((ab * (p - c)).sum(1), (ac * (p - c)).sum(1))
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    total = va + vb + vc
    v, w = vb / np.where(total == 0, 1, total), vc / np.where(total == 0, 1, total)
    weights = np.c_[1 - v - w, v, w]

    # Later regions take precedence, in the reverse of Ericson's order of tests.
    def ratio(x, y):
        return x / np.where(x - y == 0, 1, x - y)

    edge_bc = ratio(d4 - d3, -(d5 - d6))
    for region, value in (
        ((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), np.c_[0 * v, 1 - edge_bc, edge_bc]),
        ((vb <= 0) & (d2 >= 0) & (d6 <= 0), np.c_[1 - ratio(d2, d6), 0 * v, ratio(d2, d6)]),
        ((d6 >= 0) & (d5 <= d6), np.c_[0 * v, 0 * v, 1 + 0 * v]),
        ((vc <= 0) & (d1 >= 0) & (d3 <= 0), np.c_[1 - ratio(d1, d3), ratio(d1, d3), 0 * v]),
        ((d3 >= 0) & (d4 <= d3), np.c_[0 * v, 1 + 0 * v, 0 * v]),
        ((d1 <= 0) & (d2 <= 0), np.c_[1 + 0 * v, 0 * v, 0 * v]),
    ):
        weights = np.where(region[:, None], value, weights)
    return weights


def visual_mesh(geom, cache):
    """The drawn triangles of a mesh geom at its scale, as (points, faces, uv, texture, rgb) pieces: one piece with
    texture coordinates and the PNG of its base colour when it has one, the pinned texture or the one PNG its glTF
    embeds for every primitive, or else neither. A USD visual gives one piece per albedo texture and one per constant
    colour, with that sRGB colour."""
    file = geom["visual"]
    label = file["url"] + (f" member {file['member']}" if "member" in file else "")
    if "layers" in geom:
        pinned = usd_files(geom)
        root = next(iter(pinned))
        drawn, layers, textures = read_usd({k: fetch(f, cache) for k, f in pinned.items()}, root, label, geom.get("prim"))
        # The stage must compose from exactly the pinned layers and draw exactly the pinned albedo textures.
        for kind, used, listed in (("layer", layers, geom["layers"]), ("texture", textures, geom["textures"])):
            names = {k for k, f in pinned.items() if f in listed}
            if used != names:
                raise ValueError(
                    f"{label}: pin the {kind}s the stage uses: missing {sorted(used - names)}, unused {sorted(names - used)}"
                )
        if "triangles" in geom:
            # The budget is shared among the pieces in proportion to their triangles.
            total = sum(len(f) for _, f, *_ in drawn)
            drawn = [
                (*simplify_drawn(p, f, uv, max(4, geom["triangles"] * len(f) // total)), t) for p, f, uv, t in drawn
            ]
        scale = geom.get("scale", 1)
        points = np.concatenate([p for p, *_ in drawn]) * scale
        extent = float((points.max(axis=0) - points.min(axis=0)).max())
        return [
            (p * scale, f, uv, texture_png(fetch(pinned[t], cache), label, extent), None)
            if isinstance(t, str)
            else (p * scale, f, None, None, t)
            for p, f, uv, t in drawn
        ]
    buffer = fetch(geom["buffer"], cache) if "buffer" in geom else None
    primitives = read_mesh(fetch(file, cache), label, buffer, geom.get("node"))
    counts = np.cumsum([0] + [len(p) for p, *_ in primitives[:-1]])
    points = np.concatenate([p for p, *_ in primitives]) * geom.get("scale", 1)
    faces = np.concatenate([f + n for (_, f, *_), n in zip(primitives, counts, strict=True)])
    images = {image for *_, image in primitives} - {None}
    if len(images) > 1 and "texture" not in geom:
        raise ValueError(f"{label}: name the base colour texture of a mesh that embeds several")
    image = fetch(geom["texture"], cache) if "texture" in geom else images.pop() if images else None
    if image is None:
        return [(points, faces, None, None, None)]
    if any(uv is None for _, _, uv, _ in primitives):
        raise ValueError(f"{label}: a textured mesh needs texture coordinates on every primitive")
    uv = np.concatenate([uv for _, _, uv, _ in primitives])
    extent = float((points.max(axis=0) - points.min(axis=0)).max())
    return [(points, faces, uv, texture_png(image, label, extent), None)]


CONVERTED = {}


def once(key, convert):
    """convert(), once per build: every package of a build draws the same catalog meshes and textures."""
    if key not in CONVERTED:
        CONVERTED[key] = convert()
    return CONVERTED[key]


def add_objects(world, asset, catalog, cache):
    """Compile each catalog object as a free body, or a fixed marker or fixed object as a mocap body, and return
    the mesh files they need. Each moving part is a body on its own joint, both named object_part, a child of the
    object's body or of the part it names as its parent, in whose frame it then lies."""

    def text(values):
        return " ".join(repr(float(v)) for v in values)

    def rgba(color):
        return " ".join(f"{int(color[i : i + 2], 16) / 255:.6g}" for i in (1, 3, 5)) + " 1"

    def shapes(prefix, geoms, color, meshes):
        """The geoms of one body, as (name, attributes, volume), with a volume of None for a drawn-only geom, and
        the files they need in meshes. A primitive draws in its own color if it has one and in the body's otherwise,
        and with "drawn": false it is a collision shape only. A textured mesh draws in its texture."""
        parts = []
        for index, geom in enumerate(geoms):
            frame = {
                a: text(geom[k])
                for a, k in (("pos", "posM"), ("quat", "quat"))
                if k in geom
            }
            kind = geom["type"]
            if kind != "mesh":
                size = (
                    geom["halfSizeM"]
                    if kind == "box"
                    else [geom["radiusM"], geom["halfHeightM"]]
                    if kind == "cylinder"
                    else geom["radiiM"]
                    if kind == "ellipsoid"
                    else [geom["radiusM"]]
                )
                attributes = {
                    "type": kind,
                    "size": text(size),
                    "rgba": rgba(geom["color"]) if "color" in geom else color,
                    **frame,
                }
                if geom.get("drawn") is False:
                    attributes |= {"group": "3", "rgba": "0 0 0 0"}
                if "texture" in geom:
                    # A textured box draws as a mesh of its faces in a material of its texture.
                    stem = f"object_{prefix}_{index}_visual"
                    points, faces, uv = box_mesh(size)
                    meshes[stem + ".obj"] = encode_obj(points, faces, uv)
                    meshes[stem + ".png"] = once(
                        ("box texture", geom["texture"]["sha256"], 2 * max(size), str(cache)),
                        lambda: texture_png(fetch(geom["texture"], cache), geom["texture"]["url"], 2 * max(size)),
                    )
                    drawn = {"type": "mesh", "mesh": stem, "material": stem, "rgba": "1 1 1 1", "contype": "0", "conaffinity": "0", "group": "1", "mass": "0"}
                    parts.append((drawn_shape(prefix, index, geom), {**drawn, **frame}, None))
                    continue
                if geom.get("collides") is False:
                    # A drawn-only primitive, such as a marking on a face: weightless and touching nothing.
                    drawn = {"contype": "0", "conaffinity": "0", "group": "1", "mass": "0"}
                    parts.append((drawn_shape(prefix, index, geom), {**attributes, **drawn}, None))
                    continue
                volume = (
                    8 * size[0] * size[1] * size[2]
                    if kind == "box"
                    else 2 * pi * size[0] ** 2 * size[1]
                    if kind == "cylinder"
                    else 4 / 3 * pi * size[0] ** 3
                )
                if "massKg" in geom:
                    attributes["mass"] = repr(float(geom["massKg"]))
                if "friction" in geom:
                    attributes["friction"] = text(geom["friction"])
                parts.append((f"{prefix}_{index}", attributes, volume))
                continue
            name = f"{prefix}_{index}"
            pieces = once(("mesh", json.dumps(geom, sort_keys=True), str(cache)), lambda: visual_mesh(geom, cache))
            for k, (points, faces, uv, texture, rgb) in enumerate(pieces):
                # A USD visual draws one mesh per material.
                visual = drawn_shape(prefix, index, geom) + (f"_{k}" if len(pieces) > 1 else "")
                stem = f"object_{visual}"
                drawn = {"type": "mesh", "mesh": stem, "contype": "0", "conaffinity": "0", "group": "1"}
                if texture is None:
                    meshes[stem + ".stl"] = encode_stl(points, faces)
                    own = rgba(geom["color"]) if "color" in geom else color
                    drawn["rgba"] = own if rgb is None else " ".join(f"{v:.6g}" for v in rgb) + " 1"
                else:
                    meshes[stem + ".obj"] = encode_obj(points, faces, uv)
                    meshes[stem + ".png"] = texture
                    drawn |= {"material": stem, "rgba": "1 1 1 1"}
                parts.append((visual, {**drawn, "mass": "0", **frame}, None))
            collision = geom.get("collision", ())
            hulls = (
                once(
                    ("cells", json.dumps(geom, sort_keys=True), str(cache)),
                    lambda: cell_hulls(
                        [(p, f) for p, f, *_ in pieces],
                        collision["cells"],
                        collision.get("sectors", 1),
                        collision.get("throughM"),
                        "xyz".index(collision.get("about", "z")),
                    ),
                )
                if isinstance(collision, dict)
                else [
                    points * geom.get("scale", 1)
                    for file in collision
                    for points, *_ in read_mesh(fetch(file, cache), file["url"])
                ]
            )
            for k, points in enumerate(hulls):
                hull, faces = convex_hull(points)
                mesh = f"object_{name}_collision_{k}"
                meshes[mesh + ".stl"] = encode_stl(points, faces)
                attributes = {
                    "type": "mesh",
                    "mesh": mesh,
                    "group": "3",
                    "rgba": "0 0 0 0",
                    **frame,
                }
                parts.append((f"{name}_collision_{k}", attributes, hull.volume))
        return parts

    def place(body, parts, mass, friction, inertial=None):
        """Drawn meshes come first and weigh nothing. Collision geoms that carry their own mass keep it, and the others
        share the rest of the body's mass in proportion to their volumes. A body with an inertial of its own has that
        center of mass and inertia instead of its geoms'."""
        if inertial:
            ET.SubElement(
                body,
                "inertial",
                pos=text(inertial["comM"]),
                mass=repr(float(mass)),
                fullinertia=text(inertial["inertiaKgM2"]),
            )
        for geom_name, attributes, volume in parts:
            if volume is None:
                ET.SubElement(body, "geom", name=geom_name, **attributes)
        own = sum(float(a["mass"]) for _, a, volume in parts if volume is not None and "mass" in a)
        total = sum(volume for _, a, volume in parts if volume is not None and "mass" not in a)
        for geom_name, attributes, volume in parts:
            if volume is None:
                continue
            ET.SubElement(
                body,
                "geom",
                name=geom_name,
                mass=attributes.get("mass", repr((mass - own) * (volume / total))),
                contype="1",
                conaffinity="3",
                friction=attributes.get("friction", text(friction)),
                **{k: v for k, v in attributes.items() if k not in ("mass", "friction")},
            )

    files = {}
    for item in catalog:
        name = item["name"]
        # Episode reset places or parks every object, and nothing reads a model at this pose. It is the same for every
        # object, so an object's file does not depend on what else its library holds.
        if item.get("marker") or item.get("fixed"):
            body = ET.SubElement(world, "body", name=name, pos="0 0 1000", mocap="true")
        else:
            body = ET.SubElement(world, "body", name=name, pos="0 0 1000")
            ET.SubElement(body, "freejoint", name=name + "_free")
        meshes = {}
        parts = shapes(name, item["geoms"], rgba(item["color"]), meshes)
        moving = [
            shapes(f"{name}_{part['name']}", part["geoms"], rgba(part.get("color", item["color"])), meshes)
            for part in item.get("parts", ())
        ]
        # An object that states how its surface is finished draws every geom in a material of that roughness and
        # metallic, which each renderer reads from the model. Without one a renderer draws its own default.
        finish = {k: repr(float(v)) for k, v in item.get("finish", {}).items()}
        if finish:
            ET.SubElement(asset, "material", name=f"object_{name}_finish", **finish)
            for _, attributes, _ in [*parts, *(geom for part in moving for geom in part)]:
                if attributes.get("group") != "3" and "material" not in attributes:
                    attributes["material"] = f"object_{name}_finish"
        for file in sorted(meshes):
            if file.endswith(".png"):
                # A drawn mesh's base colour texture, in a material of the same name.
                ET.SubElement(asset, "texture", name=Path(file).stem, type="2d", file=file)
                ET.SubElement(asset, "material", name=Path(file).stem, texture=Path(file).stem, **finish)
            else:
                ET.SubElement(asset, "mesh", name=Path(file).stem, file=file)
        files.update(meshes)
        if item.get("marker"):
            for geom_name, attributes, _ in parts:
                ET.SubElement(
                    body,
                    "geom",
                    name=geom_name,
                    **{**attributes, "mass": "0", "contype": "0", "conaffinity": "0"},
                )
            continue
        place(body, parts, item["massKg"], item["friction"], item.get("inertial"))
        bodies = {}
        for part, drawn in zip(item.get("parts", ()), moving, strict=True):
            label = f"{name}_{part['name']}"
            frame = {"pos": text(part["posM"]), **({"quat": text(part["quat"])} if "quat" in part else {})}
            child = ET.SubElement(bodies[part["parent"]] if "parent" in part else body, "body", name=label, **frame)
            bodies[part["name"]] = child
            joint = part["joint"]
            options = {
                a: repr(float(joint[k]))
                for a, k in (
                    ("damping", "damping"),
                    ("frictionloss", "frictionLoss"),
                    ("stiffness", "stiffness"),
                    ("springref", "springRef"),
                    ("armature", "armature"),
                )
                if k in joint
            }
            if joint.get("frictionLoss", 0) > 0:
                # MuJoCo makes friction loss a soft constraint whose resistance at a given slip speed scales with the
                # part's effective mass, so a 10 g nail held by 20 N slides under its own weight. A hard, fast friction
                # constraint holds it: 0.06 mm in 30 s, where the default lets it slide its whole travel.
                options |= {"solimpfriction": "0.9999 0.9999 0.001", "solreffriction": "0.004 1"}
            ET.SubElement(
                child,
                "joint",
                name=label,
                type=joint["type"],
                axis=text(joint["axis"]),
                pos=text(joint.get("posM", [0, 0, 0])),
                range=text(joint["range"]),
                limited="true",
                # A part may weigh grams. Under MuJoCo's default 20 ms limit time constant, such a part pressed against
                # its stop sinks millimeters past it; at 5 ms, three ticks, a 5 N press on a 10 g button goes 0.5 mm.
                solreflimit="0.005 1",
                **options,
            )
            place(
                child,
                drawn,
                part["massKg"],
                part.get("friction", item["friction"]),
                part.get("inertial"),
            )
    return files


def add_seams(tree, catalog):
    """Hold each object's seam closed: per cell, a constraint object_seam_index that keeps the cell's middle, a point
    of the seam's first part, on the second part where the two meet at joint zero. A physics host turns it off when
    the cell is severed. A tree without seams stays as it is."""
    sealed = [item for item in catalog if "seam" in item]
    if not sealed:
        return
    held = ET.SubElement(tree, "equality")
    for item in sealed:
        seam = item["seam"]
        first, second = (item["name"] if part == "base" else f"{item['name']}_{part}" for part in seam["parts"])
        start, end = (next(s["posM"] for s in item["sites"] if s["name"] == name) for name in seam["line"])
        for cell in range(seam["cells"]):
            along = (cell + 0.5) / seam["cells"]
            ET.SubElement(
                held,
                "connect",
                name=f"{item['name']}_seam_{cell}",
                body1=first,
                body2=second,
                anchor=" ".join(repr(float(a + (b - a) * along)) for a, b in zip(start, end, strict=True)),
                # As a joint's limit: three ticks, so that a sheet of a few grams does not gape under a pull.
                solref="0.005 1",
            )


def drawn_shape(prefix, index, geom):
    """The name of the shape that draws a catalog geom of the body `prefix`, or None for a geom that is not drawn."""
    if geom["type"] == "mesh" or "texture" in geom or geom.get("collides") is False:
        return f"{prefix}_{index}_visual"
    return None if geom.get("drawn") is False else f"{prefix}_{index}"


def damp_objects(robot, catalog, mesh_assets):
    """Give each object with angularDampingPerS a free joint whose damping makes its turning die away at that rate:
    the rate times the mean of the body's principal moments of inertia, which the compiled model gives. MuJoCo
    applies one coefficient to all six freedoms of a free joint. As a drag on the object's travel it is the rate
    times the square of the object's radius of gyration, per second, which is thousands of times smaller. The drag an
    object declares as linearDampingPerS goes to the manifest, and each physics host sets it on the compiled model.
    So does its angularSpeedLimitRadS, which a host enforces after each step."""
    damped = [item for item in catalog if "angularDampingPerS" in item]
    if not damped:
        return
    model = mujoco.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"), assets=mesh_assets)
    for item in damped:
        joint = robot.find(f'.//freejoint[@name="{item["name"]}_free"]')
        joint.tag = "joint"
        joint.set("type", "free")
        joint.set("damping", repr(float(item["angularDampingPerS"] * model.body(item["name"]).inertia.mean())))


def object_affordances(item):
    """The manifest field that names, for each affordance the object's base declares, its geoms in the model, which
    add_objects names after the object and the geom's place in the catalog entry."""
    named = {}
    for index, geom in enumerate(item["geoms"]):
        if "affordance" in geom:
            named.setdefault(geom["affordance"], []).append(f"{item['name']}_{index}")
    return {"affordances": dict(sorted(named.items()))} if named else {}


def object_mass(item):
    """The mass of an object with its moving parts. A marker weighs nothing."""
    return item.get("massKg", 0) + sum(part["massKg"] for part in item.get("parts", ()))


def object_bounds(model, name, turn=np.eye(3)):
    """Axis-aligned bounds of an object's collision geometry in its body frame, or in one the body is turned in by
    the rotation matrix turn, with its moving parts at joint zero. A fixed marker collides with nothing, so its
    bounds enclose all of its geoms."""
    body = model.body(name).id
    marker = model.body_mocapid[body] >= 0 and all(model.geom_contype[g] == 0 for g in range(model.ngeom) if model.geom_bodyid[g] == body)
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for g in range(model.ngeom):
        # A part is a body below the object's, at its model pose when the joints are at zero.
        owner = model.geom_bodyid[g]
        if model.body_rootid[owner] != body or (model.geom_contype[g] == 0 and not marker):
            continue
        frame, offset = np.eye(3), np.zeros(3)
        while owner != body:
            above = np.eye(3)
            mujoco.mju_quat2Mat(above.reshape(9), model.body_quat[owner])
            frame, offset = above @ frame, above @ offset + model.body_pos[owner]
            owner = model.body_parentid[owner]
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, model.geom_quat[g])
        rotation = turn @ frame @ rotation.reshape(3, 3)
        size, kind = model.geom_size[g], model.geom_type[g]
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[g]
            start = model.mesh_vertadr[mesh]
            points = (
                model.mesh_vert[start : start + model.mesh_vertnum[mesh]] @ rotation.T
            )
            lo, hi = points.min(axis=0), points.max(axis=0)
        else:
            if kind == mujoco.mjtGeom.mjGEOM_BOX:
                reach = np.abs(rotation) @ size
            elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                reach = np.full(3, size[0])
            elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                axis = rotation[:, 2]
                reach = np.abs(axis) * size[1] + size[0] * np.sqrt(
                    np.maximum(0, 1 - axis**2)
                )
            elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                # A capsule, which a catalog gives as a cylinder and its end spheres.
                reach = np.abs(rotation[:, 2]) * size[1] + size[0]
            else:
                raise ValueError(f"Unexpected geom type in {name}")
            lo, hi = -reach, reach
        center = turn @ (offset + frame @ model.geom_pos[g])
        low = np.minimum(low, center + lo)
        high = np.maximum(high, center + hi)
    return [low.tolist(), high.tolist()]


def read_hulls(path):
    """Precomputed convex pieces of collision meshes: for the mesh file of each SHA-256 digest, the points of each
    piece in the mesh's frame, in order. The file is an .npz that states its format, with one array `hull/<digest>/<k>`
    of points per piece. The build reads the pieces and never computes them, so a package is the same on every
    machine."""
    pieces = {}
    with np.load(path, allow_pickle=False) as file:
        found = str(file["format"]) if "format" in file.files else "a file that states no format"
        if not HULLS_FORMAT.fullmatch(found):
            raise ValueError(f"Invalid convex pieces in {path.name}: expected a ymir hull format, not {found}")
        for key in file.files:
            if key in ("format", "metadata", "archiveSha256"):
                continue
            kind, _, rest = key.partition("/")
            digest, _, index = rest.partition("/")
            points = file[key]
            if (
                kind != "hull"
                or not re.fullmatch("[0-9a-f]{64}", digest)
                or not index.isdigit()
                or points.ndim != 2
                or points.shape[1] != 3
                or len(points) < 4
                or not np.isfinite(points).all()
            ):
                raise ValueError(f"Invalid convex pieces in {path.name}: unexpected {key}")
            pieces.setdefault(digest, {})[int(index)] = points.astype(np.float64)
    for digest, found in pieces.items():
        if sorted(found) != list(range(len(found))):
            raise ValueError(f"Invalid convex pieces in {path.name}: the pieces of {digest} are not numbered from 0")
    return {digest: [found[k] for k in range(len(found))] for digest, found in pieces.items()}


def prepare_stl(content, reference):
    """One binary STL as a drawn mesh of fewer triangles and as the convex hull that collides."""
    (count,) = struct.unpack_from("<I", content, 80)
    if len(content) != 84 + count * STL_FACE.itemsize:
        raise ValueError(f"Expected binary STL: {reference}")
    records = np.frombuffer(content, dtype=STL_FACE, offset=84)
    vertices, indices = np.unique(
        records["vertices"].reshape(-1, 3), axis=0, return_inverse=True
    )
    faces = indices.reshape(-1, 3).astype(np.int32)
    points = vertices.astype(np.float64)
    target = min(6500, max(450, int(len(faces) * 0.16)))
    if len(faces) > target:
        visual_points, visual_faces = fast_simplification.simplify(
            points, faces, target_count=target
        )
    else:
        visual_points, visual_faces = points, faces
    _, hull_faces = convex_hull(points)
    return encode_stl(visual_points, visual_faces), encode_stl(points, hull_faces)


def collision_vertices(content, suffix, reference):
    """Vertex coordinates of a binary STL or Wavefront OBJ collision mesh."""
    if suffix == ".obj":
        points = [
            [float(x) for x in line.split()[1:4]]
            for line in content.decode("utf-8").splitlines()
            if line.startswith("v ")
        ]
        if not points:
            raise ValueError(f"Expected OBJ vertices: {reference}")
        return np.unique(np.asarray(points, dtype=np.float64), axis=0)
    (count,) = struct.unpack_from("<I", content, 80)
    if len(content) != 84 + count * STL_FACE.itemsize:
        raise ValueError(f"Expected binary STL: {reference}")
    records = np.frombuffer(content, dtype=STL_FACE, offset=84)
    return np.unique(records["vertices"].reshape(-1, 3), axis=0).astype(np.float64)


def prepare_collision_mesh(content, suffix, reference):
    """Any collision mesh compressed to the binary STL of its convex hull."""
    vertices = collision_vertices(content, suffix, reference)
    hull, hull_faces = convex_hull(vertices)
    remap = np.full(len(vertices), -1, dtype=np.int32)
    remap[hull.vertices] = np.arange(len(hull.vertices), dtype=np.int32)
    return encode_stl(vertices[hull.vertices], remap[hull_faces])


def prepare_meshes(source, assembly, urdf, hulls=None):
    """The meshes the description names, each as the mesh that is drawn and the convex hull that collides. A mesh
    that `hulls` holds convex pieces of collides as those pieces instead, one collision per piece. Returns the files,
    the digests of their sources, and for each file of a piece the file of the whole mesh's hull, its cover."""
    assets, originals = {}, {}
    vis_names, col_names, split, covers = {}, {}, {}, {}
    allowed_roots = (assembly / "assets", assembly / "meshes")
    for role in ("collision", "visual"):
        for reference in sorted({m.attrib["filename"] for m in source.findall(f".//{role}/geometry/mesh")}):
            path = (urdf.parent / reference).resolve()
            if not any(path.is_relative_to(r) for r in allowed_roots):
                raise ValueError(f"External mesh {reference}")
            relative = path.relative_to(assembly).as_posix()
            content = path.read_bytes()
            digest = sha256(content).hexdigest()
            originals[relative] = digest
            prefix = sha256(relative.encode()).hexdigest()[:16]
            in_assets_stl = path.is_relative_to(assembly / "assets") and path.suffix.lower() == ".stl"
            if in_assets_stl:
                base = prefix + "_" + path.name
                vis_key, col_key = "visual_" + base, "collision_" + base
                if vis_key not in assets:
                    assets[vis_key], assets[col_key] = prepare_stl(content, reference)
                vis_names[reference] = vis_key
                col_names[reference] = col_key
            elif role == "collision":
                col_key = f"collision_{prefix}_{path.stem}.stl"
                assets[col_key] = prepare_collision_mesh(content, path.suffix.lower(), reference)
                col_names[reference] = col_key
            else:
                vis_key = f"visual_{prefix}_{path.name}"
                assets[vis_key] = content
                vis_names[reference] = vis_key
            if role == "collision" and reference not in split:
                pieces_pts = (hulls or {}).get(digest, ())
                if len(pieces_pts) > 1 or (in_assets_stl and len(pieces_pts) >= 1):
                    for k, points in enumerate(pieces_pts):
                        hull, hull_faces = convex_hull(points)
                        remap = np.full(len(points), -1, dtype=np.int32)
                        remap[hull.vertices] = np.arange(len(hull.vertices), dtype=np.int32)
                        piece = f"collision_{k:02d}_{prefix}_{path.stem}.stl"
                        assets[piece] = encode_stl(points[hull.vertices], remap[hull_faces])
                        split.setdefault(reference, []).append(piece)
                        covers[piece] = col_names[reference]
    for link in source.findall("link"):
        children = list(link)
        visuals = [el for el in children if el.tag == "visual"]
        for collision in link.findall("collision"):
            mesh = collision.find("geometry/mesh")
            pieces = split.get(mesh.attrib["filename"]) if mesh is not None else None
            if not pieces:
                continue
            # Preserve visual geom slot order so prebuilt drawn-part bindings remain aligned.
            col_pos = list(link).index(collision)
            vis_pos = list(link).index(visuals[0]) if visuals else len(link)
            clones = []
            for k, piece in enumerate(pieces):
                part = copy.deepcopy(collision)
                part.find("geometry/mesh").set("filename", piece)
                if k and part.get("name"):
                    part.set("name", f"{part.get('name')}_{k}")
                clones.append(part)
            link.remove(collision)
            if vis_pos < col_pos:
                for offset, part in enumerate(clones):
                    link.insert(col_pos + offset, part)
            else:
                link.insert(col_pos, clones[0])
                for part in clones[1:]:
                    link.append(part)
    for role, table in (("collision", col_names), ("visual", vis_names)):
        for mesh in source.findall(f".//{role}/geometry/mesh"):
            if mesh.attrib["filename"] not in covers:
                mesh.set("filename", table[mesh.attrib["filename"]])
    return assets, originals, covers


def check_frames(source, model, joints):
    """Compose URDF transforms independently of MuJoCo's importer and FK."""
    edges = {}
    for joint in source.findall("joint"):
        parent = joint.find("parent").attrib["link"]
        edges.setdefault(parent, []).append(joint)
    names = [
        b.attrib["name"]
        for b in source.findall("link")
        if b.attrib["name"].endswith(("_tip", "_link7", "_wrist"))
        or b.attrib["name"] == OPTICAL
    ]
    poses = [
        [0] * len(joints),
        [j["home"] for j in joints],
        [(j["lower"] if i % 2 else j["upper"]) * 0.25 for i, j in enumerate(joints)],
    ]
    max_m = max_rad = 0.0
    for pose in poses:
        data = mujoco.MjData(model)
        angles = dict(zip((j["name"] for j in joints), pose, strict=True))
        for name, angle in angles.items():
            data.qpos[model.joint(name).qposadr] = angle
        mujoco.mj_forward(model, data)
        frames = {"base_footprint": np.eye(4)}
        pending = list(frames)
        while pending:
            parent = pending.pop()
            for edge in edges.get(parent, []):
                origin = edge.find("origin")
                attrs = {} if origin is None else origin.attrib
                local = np.eye(4)
                local[:3, 3] = np.fromstring(attrs.get("xyz", "0 0 0"), sep=" ")
                rotation = Rotation.from_euler(
                    "xyz", np.fromstring(attrs.get("rpy", "0 0 0"), sep=" ")
                )
                if edge.attrib["name"] in angles:
                    axis = np.fromstring(edge.find("axis").attrib["xyz"], sep=" ")
                    rotation *= Rotation.from_rotvec(axis * angles[edge.attrib["name"]])
                local[:3, :3] = rotation.as_matrix()
                child = edge.find("child").attrib["link"]
                frames[child] = frames[parent] @ local
                pending.append(child)
        for name in names:
            body = data.body(name)
            max_m = max(max_m, float(np.linalg.norm(frames[name][:3, 3] - body.xpos)))
            diff = frames[name][:3, :3].T @ body.xmat.reshape(3, 3)
            max_rad = max(max_rad, float(Rotation.from_matrix(diff).magnitude()))
    if max(max_m, max_rad) > 1e-5:
        raise ValueError(f"URDF frame transfer failed: {max_m} m, {max_rad} rad")
    return {
        "poses": len(poses),
        "frames": names,
        "maxPositionErrorM": max_m,
        "maxRotationErrorRad": max_rad,
    }


def set_arm_damping(model, actuators, joints, ratio):
    """Damp each arm servo at a damping ratio for its stiffness and joint-space inertia at Home."""
    data = mujoco.MjData(model)
    for joint in joints:
        data.qpos[model.joint(joint["name"]).qposadr] = joint["home"]
    mujoco.mj_forward(model, data)
    inertia = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, inertia)
    for element in actuators:
        name = element.attrib["name"]
        if next(j for j in joints if j["name"] == name)["kind"] != "arm":
            continue
        dof = model.joint(name).dofadr[0]
        stiffness = float(element.attrib["kp"])
        damping = 2 * ratio * sqrt(stiffness * inertia[dof, dof])
        element.set("kv", f"{damping:.6g}")


# The contact type of the robot's collision geoms, which meet objects and the table and not each other, and the
# types that the geoms of each hand add so that the two hands meet: a hand is what the last joint of its arm moves.
ROBOT_CONTACT = 2
HAND_CONTACT = {"left": 1 << 12, "right": 1 << 13}


def hands_meet(robot):
    """Lets the collision geoms of the two hands collide with each other, as no other parts of the robot do: hands
    that pass an object between them otherwise pass through each other."""
    found = set()
    for body in robot.find("worldbody").iter("body"):
        for joint in body.findall("joint"):
            side = re.fullmatch(r"(left|right)_joint7", joint.get("name", ""))
            if not side:
                continue
            own = side.group(1)
            other = "right" if own == "left" else "left"
            found.add(own)
            for below in body.iter("body"):
                for geom in below.findall("geom"):
                    if geom.get("contype") == str(ROBOT_CONTACT):
                        geom.set("contype", str(ROBOT_CONTACT | HAND_CONTACT[own]))
                        geom.set("conaffinity", str(1 | HAND_CONTACT[other]))
    if found != set(HAND_CONTACT):
        raise ValueError(f"Expected the last joint of both arms, found {sorted(found)}")


# The contact type of the torso and the head camera's mount, which the profile may let the moving links of the arms
# and the hands meet.
TORSO_CONTACT = 1 << 14
TORSO_BODIES = ("torso_link", "head_camera_bracket_link", "head_camera_link")


def torso_meets_arms(robot):
    """Lets the links each arm moves, its hand included, collide with the torso and the head camera's mount. The
    links of an arm still pass through each other, and so do the torso's own parts."""
    world = robot.find("worldbody")
    fixed = [body for body in world.iter("body") if body.get("name") in TORSO_BODIES]
    if not fixed:
        raise ValueError(f"Expected a torso among {', '.join(TORSO_BODIES)}")
    for body in fixed:
        for geom in body.findall("geom"):
            if int(geom.get("contype", "0")) & ROBOT_CONTACT:
                geom.set("contype", str(int(geom.get("contype")) | TORSO_CONTACT))
    moved = set()
    for body in world.iter("body"):
        sides = [re.fullmatch(r"(left|right)_joint1", joint.get("name", "")) for joint in body.findall("joint")]
        for side in filter(None, sides):
            moved.add(side.group(1))
            for below in body.iter("body"):
                for geom in below.findall("geom"):
                    if int(geom.get("contype", "0")) & ROBOT_CONTACT:
                        geom.set("conaffinity", str(int(geom.get("conaffinity", "1")) | TORSO_CONTACT))
    if moved != {"left", "right"}:
        raise ValueError(f"Expected the first joint of both arms, found {sorted(moved)}")


def fingertip_contact(robot, contact):
    """Sets how the collision geoms of the fingertips close a contact: those below the last joint of each finger, as
    hand_geoms names the tips. The covers that keep the digits of one hand apart stay as they are."""
    solref = " ".join(repr(float(v)) for v in contact["solref"])
    solimp = " ".join(repr(float(v)) for v in contact["solimp"])
    found = 0
    for body in robot.find("worldbody").iter("body"):
        if not any(re.fullmatch(r"(left|right)_joint7", joint.get("name", "")) for joint in body.findall("joint")):
            continue
        for last in body.iter("body"):
            hinged = [below for below in last.iter("body") if below.find("joint") is not None]
            # The body the last joint of a finger moves: it has a joint, and nothing below it has one.
            if last is body or hinged != [last]:
                continue
            for tip in last.iter("body"):
                for geom in tip.findall("geom"):
                    if int(geom.get("contype", "0")) & ROBOT_CONTACT:
                        geom.set("solref", solref)
                        geom.set("solimp", solimp)
                        found += 1
    if not found:
        raise ValueError("Expected fingertips below the last joint of each arm")


def finger_contact(body, geom, self_mesh=None):
    """Use the existing cover for compliant contact between different digits on this hand. Where the geom is one
    convex piece of a mesh, `self_mesh` names the hull of the whole mesh, which is the cover."""
    name = body.attrib["name"]
    for digit, finger in enumerate(FINGER_NAMES):
        if not name.startswith(("l_" + finger + "_", "r_" + finger + "_")):
            continue
        shift = 2 if name.startswith("l_") else 7
        bit = 1 << (shift + digit)
        ET.SubElement(body, "geom", {
            **geom.attrib,
            **({"mesh": self_mesh} if self_mesh else {}),
            "name": geom.attrib["name"] + "_self",
            "mass": "0",
            "contype": str(bit),
            "conaffinity": str((31 << shift) ^ bit),
            "condim": "1",
            "solref": "0.025 1",
            "solimp": "0.4 0.8 0.006",
        })
        break


def arm_tracker(arm, joints):
    """The arms' stream profile and the driver admission envelope of their control limits. Workspace limits, where
    the description states them, narrow the envelope joint by joint, and the angles soft avoidance starts at come
    out beside it."""
    limits = arm["controlLimits"]
    inset = limits["forceMotionInsetDeg"]
    lower = [radians(lo + inset) for lo, _ in limits["positionJointLimitsDeg"]]
    upper = [radians(hi - inset) for _, hi in limits["positionJointLimitsDeg"]]
    for i, pair in enumerate(limits.get("workspaceJointLimitsDeg", ())):
        if pair is not None:
            lower[i], upper[i] = max(lower[i], radians(pair[0])), min(upper[i], radians(pair[1]))
            if not lower[i] < upper[i]:
                raise ValueError(f"The workspace limits of arm joint {i + 1} leave it no travel")
    soft = {}
    if "softAvoidanceStartDeg" in limits:
        starts = limits["softAvoidanceStartDeg"]
        soft = {
            "softLowerRad": [None if pair is None else radians(pair[0]) for pair in starts],
            "softUpperRad": [None if pair is None else radians(pair[1]) for pair in starts],
        }
        for i, pair in enumerate(starts):
            if pair is not None and not lower[i] <= radians(pair[0]) < radians(pair[1]) <= upper[i]:
                raise ValueError(f"Soft avoidance of arm joint {i + 1} starts outside its admitted travel")
    for joint in joints:
        if joint["kind"] == "arm":
            i = int(joint["name"][-1]) - 1
            if not joint["lower"] <= lower[i] < upper[i] <= joint["upper"]:
                raise ValueError(f"Admission exceeds the travel of {joint['name']}")
    return {
        **arm["tracker"]["profile"],
        "admission": {
            "lowerRad": lower,
            "upperRad": upper,
            "coupled": [
                {
                    "coefficients": list(c["coefficients"]),
                    "upperBoundRad": radians(
                        c["upperBoundDeg"]
                        - inset * sum(abs(v) for v in c["coefficients"])
                    ),
                }
                for c in limits["coupledConstraintsDeg"]
            ],
            **soft,
        },
    }


def robot_mjcf(assembly, mount_height, *, urdf=DEFAULT_URDF, hulls=None, fingertips=None, torso=False):
    """Convert an assembly's URDF to the robot's MJCF tree with named geoms, its prepared meshes and
    the digests of their source files. `hulls` are convex pieces of collision meshes, as read_hulls gives them,
    `fingertips` the contact of the fingertips' collision geoms, and `torso` lets the arms meet the torso."""
    urdf = assembly / urdf
    source = ET.parse(urdf).getroot()
    mount = source.find("joint[@name='floor_to_world']")
    if (
        mount is None
        or mount.find("parent").get("link") != "base_footprint"
        or mount.find("child").get("link") not in ("world", "stand_world")
    ):
        raise ValueError("Missing floor-to-platform installation joint")
    mount.find("origin").set("xyz", f"0 0 {mount_height}")
    arm_joint_map = {
        **{f"armL_j{i}": f"left_joint{i}" for i in range(1, 8)},
        **{f"armR_j{i}": f"right_joint{i}" for i in range(1, 8)},
    }
    for joint in source.findall("joint"):
        if joint.get("name") in arm_joint_map:
            joint.set("name", arm_joint_map[joint.get("name")])
    # Visuals and collisions can share a CAD part name in URDF. MuJoCo uses a single namespace.
    for link in source.findall("link"):
        for role in ("visual", "collision"):
            for i, geom in enumerate(link.findall(role)):
                geom.set("name", f"{link.get('name')}_{role}_{i}")
    for element in source.iter():
        for key in ("link", "name"):
            if element.get(key) in ("world", "stand_world"):
                element.set(key, "platform_world")
    compiler_attrs = {"fusestatic": "false", "discardvisual": "false"}
    if torso:
        compiler_attrs["inertiafromgeom"] = "false"
    ET.SubElement(
        ET.SubElement(source, "mujoco"),
        "compiler",
        **compiler_attrs,
    )
    assets, meshes, covers = prepare_meshes(source, assembly, urdf, hulls)
    spec = mujoco.MjSpec.from_string(
        ET.tostring(source, encoding="unicode"), assets=assets
    )
    robot = ET.fromstring(spec.to_xml())
    robot.set("model", "ymir_rokae_wuji_5")
    if torso:
        robot.find("compiler").attrib.pop("inertiafromgeom", None)
    robot.find("compiler").set("meshdir", "meshes")
    robot.find("compiler").set("texturedir", "meshes")
    if torso:
        size_el = robot.find("size")
        if size_el is None:
            size_el = ET.Element("size")
            robot.insert(1, size_el)
        size_el.set("memory", "32M")
    files = {}
    for mesh in robot.findall("asset/mesh"):
        mesh.set("file", Path(mesh.attrib["file"]).name)
        files[mesh.attrib["file"]] = mesh.attrib["name"]
    # The cover of a mesh that collides as its pieces: the description no longer names the whole mesh's hull.
    cover_of = {}
    for piece, cover in covers.items():
        if piece not in files:
            continue
        if cover not in files:
            files[cover] = Path(cover).stem
            ET.SubElement(robot.find("asset"), "mesh", name=files[cover], file=cover)
        cover_of[files[piece]] = files[cover]
    for body in robot.find("worldbody").iter("body"):
        body.set("gravcomp", "1")
        # A geom is named by its place among the body's geoms. The pieces of one mesh take one place together, the
        # first under the name the whole mesh would have and each further one numbered after it, so that the names
        # of the other geoms do not depend on how many pieces a mesh collides as.
        place = 0
        seen_covers = {}
        bname = body.attrib["name"]
        for geom in body.findall("geom"):
            collision = geom.get("contype") != "0"
            cover = cover_of.get(geom.get("mesh")) if collision else None
            if cover is not None and cover in seen_covers:
                base_place, piece = seen_covers[cover]
                seen_covers[cover] = (base_place, piece + 1)
                geom.set("name", f"{bname}_collision_{base_place}_{piece}")
            else:
                gname = f"{bname}_{'collision' if collision else 'visual'}_{place}"
                if torso and not collision and bname in ("torso_link", "head_camera_link") and geom.get("mesh"):
                    stem = re.sub(r"^visual_[0-9a-f]{16}_", "", geom.attrib["mesh"])
                    gname = f"{gname}_{stem}"
                geom.set("name", gname)
                if cover is not None:
                    seen_covers[cover] = (place, 1)
                place += 1
            if collision:
                # Torsional friction, as a soft pad has: two pads then hold an object against turning about the
                # line between them.
                geom.attrib.update(
                    contype=str(ROBOT_CONTACT), conaffinity="1", condim="4", group="3", rgba="0 0 0 0"
                )
                # The pieces of one mesh share its cover, which the first of them stands for.
                if cover is None or seen_covers[cover][1] == 1:
                    finger_contact(body, geom, cover)
    hands_meet(robot)
    if torso:
        torso_meets_arms(robot)
    if fingertips is not None:
        fingertip_contact(robot, fingertips)
    return source, robot, assets, meshes, urdf


VISUALS_FORMAT = "ymir-visuals@1"
PARTS_FORMAT = "ymir-parts@1"
# The model name of every scene, so the robot in its installation's scene is workcell.mjb exactly.
SCENE_MODEL = "workcell"
# Model arrays that describe shapes only. Every other array of the physics model matches the drawn one.
# Texture file paths follow the mesh file paths in one buffer.
SHAPE_ARRAYS = re.compile(r"^(bvh_|mesh_|name_|names)|^geom_(aabb|dataid|rbound|size|type)$|^tex_pathadr$")


def drawn_geoms(model):
    """The mesh geoms that never collide, in compiled order."""
    return [
        i
        for i in range(model.ngeom)
        if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH
        and model.geom_contype[i] == 0
        and model.geom_conaffinity[i] == 0
    ]


def part_finishes(model, finishes, scene, placed=None):
    """How each drawn part of the robot is finished: the finishes in use, for each drawn geom its position among
    them, and the same by name for each skin and added part of `placed`, as place_drawn gives them.
    The first pattern of the robot description that is found in a name gives its finish. Every drawn part has one, and
    every pattern finishes a part, so no renderer chooses a finish of its own. `scene` names the geoms of the
    installation's scene, which the robot description does not finish. A geom under a skin is not drawn."""
    rules = [(re.compile(pattern), kind) for pattern, kind in finishes["parts"]]
    covered = set(placed["covered"]) if placed else set()
    maps = list(placed["maps"]) if placed else []
    used, kinds, finished, named = set(), [], [], {}

    def finish(name):
        found = next((k for k, (pattern, _) in enumerate(rules) if pattern.search(name)), None)
        if found is None:
            raise ValueError(f"The robot description gives {name} no finish")
        used.add(found)
        kind = rules[found][1]
        if kind not in kinds:
            kinds.append(kind)
        return kinds.index(kind)

    for i in range(model.ngeom):
        name = model.geom(i).name
        if name in scene or i in covered or model.geom_group[i] == 3 or model.geom_rgba[i][3] == 0:
            continue
        finished.append([i, finish(name)])
    for name in [*placed["skins"], *placed["parts"]] if placed else []:
        named[name] = finish(name)
    idle = [pattern.pattern for k, (pattern, _) in enumerate(rules) if k not in used]
    if idle:
        raise ValueError(f"These finish patterns of the robot description match no drawn geom: {idle}")

    def stated(kind):
        color = kind.get("color")
        return {
            **({"color": [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]} if color else {}),
            "roughness": kind["roughness"],
            "metallic": kind["metallic"],
            # The image a surface's small relief is drawn from, by its position among the package's maps, and the
            # image its base colour is drawn from, where the finish has one.
            **({"normalMap": maps.index(kind["normalMap"])} if "normalMap" in kind else {}),
            **({"map": maps.index(kind["map"])} if "map" in kind else {}),
        }

    return [stated(finishes["kinds"][kind]) for kind in kinds], finished, named


def place_drawn(model, drawn):
    """The skins and added parts of read_drawn on the model: every geom they name by its id, and the geoms under a
    skin. Fails unless each skin is bound to this model: at the pose the file states, the body of every bone must place
    the skin's bind vertices at one place. The file gives bodies' frames and a renderer has the poses of geoms, so the
    bind matrices and the parts' meshes come out in the frames the drawn geoms have in this model."""
    ids = {model.geom(i).name: i for i in range(model.ngeom)}

    def geom(name, owner):
        if name not in ids:
            raise ValueError(f"The drawn part {owner} names a geom the robot does not have: {name}")
        return ids[name]

    data = mujoco.MjData(model)
    for joint, degrees in drawn["pose"].items():
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint) < 0:
            raise ValueError(f"The drawn parts are posed at a joint the robot does not have: {joint}")
        data.qpos[model.joint(joint).qposadr[0]] = radians(degrees)
    mujoco.mj_kinematics(model, data)

    def body_pose(geom):
        body, pose = model.geom_bodyid[geom], np.eye(4)
        pose[:3, :3], pose[:3, 3] = data.xmat[body].reshape(3, 3), data.xpos[body]
        return pose

    def body_in_geom(geom):
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = data.geom_xmat[geom].reshape(3, 3), data.geom_xpos[geom]
        return np.linalg.inv(pose) @ body_pose(geom)

    covered, skins, parts = [], {}, {}
    for name, skin in drawn["skins"].items():
        bones = [geom(str(bone), name) for bone in skin["bones"]]
        spaces = np.array([body_pose(bone) @ bind for bone, bind in zip(bones, skin["bind"])])
        if np.abs(spaces - spaces[0]).max() > 1e-6:
            raise ValueError(f"The skin {name} is not bound to this robot. Run scripts/build_drawn_parts.py")
        covered += [geom(str(under), name) for under in skin["covers"]]
        # A position and a row-major rotation per bone, as a frame states a pose.
        binds = [body_in_geom(bone) @ bind for bone, bind in zip(bones, skin["bind"])]
        skins[name] = {**skin, "bones": bones, "bind": [[*b[:3, 3].tolist(), *b[:3, :3].reshape(-1).tolist()] for b in binds]}
    for name, part in drawn["parts"].items():
        on = geom(str(part["on"]), name)
        into = body_in_geom(on)
        parts[name] = {
            **part,
            "on": on,
            "vertices": part["vertices"] @ into[:3, :3].T + into[:3, 3],
            "normals": part["normals"] @ into[:3, :3].T,
        }
    if len(set(covered)) != len(covered):
        raise ValueError("Two skins cover one geom")
    for under in covered:
        if model.geom_group[under] == 3 or model.geom_rgba[under][3] == 0:
            raise ValueError(f"A skin covers a geom that is not drawn: {model.geom(under).name}")
    return {"covered": sorted(covered), "skins": skins, "parts": parts, "maps": drawn["maps"]}


def check_physics(model, physics, drawn, change):
    """Fail unless physics matches the model compiled with every mesh: each array outside the shape arrays,
    the shape of each geom outside drawn, each collision mesh and the forward pass. MuJoCo derives the
    angular length scale dof_length from the extent of all geoms, drawn or not. Only sleeping reads it, and
    the workcell leaves sleeping off."""
    if model.opt.enableflags & mujoco.mjtEnableBit.mjENBL_SLEEP:
        raise ValueError("Sleeping reads dof_length, which the drawn meshes set")
    rest = sorted(set(range(model.ngeom)) - set(drawn))
    for name in dir(model):
        full = getattr(model, name, None)
        if name.startswith("_") or name == "dof_length" or not isinstance(full, np.ndarray):
            continue
        same = getattr(physics, name)
        if SHAPE_ARRAYS.match(name):
            if name.startswith("geom_") and name != "geom_dataid" and not np.array_equal(full[rest], same[rest]):
                raise ValueError(f"{change} changed colliding geoms in {name}")
        elif full.shape != same.shape or not np.array_equal(full, same, equal_nan=True):
            raise ValueError(f"{change} changed {name}")
    # Removing meshes renumbers the rest. Each colliding mesh keeps its name and compiled data.
    def mesh_data(m, i):
        k = int(m.geom_dataid[i])
        v, n = m.mesh_vertadr[k], m.mesh_vertnum[k]
        f, faces = m.mesh_faceadr[k], m.mesh_facenum[k]
        return m.mesh(k).name, m.mesh_vert[v : v + n], m.mesh_face[f : f + faces], m.mesh_pos[k], m.mesh_quat[k]

    for i in rest:
        if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
            a, b = mesh_data(model, i), mesh_data(physics, i)
            if a[0] != b[0] or not all(np.array_equal(x, y) for x, y in zip(a[1:], b[1:])):
                raise ValueError(f"{change} changed collision mesh {a[0]}")
    # Only colliding meshes carry a convex hull graph.
    if not np.array_equal(model.mesh_graph, physics.mesh_graph):
        raise ValueError(f"{change} changed the collision hulls")
    one, two = mujoco.MjData(model), mujoco.MjData(physics)
    mujoco.mj_forward(model, one)
    mujoco.mj_forward(physics, two)
    if not (
        np.array_equal(one.geom_xpos, two.geom_xpos)
        and np.array_equal(one.geom_xmat, two.geom_xmat)
        and np.array_equal(one.qacc, two.qacc)
    ):
        raise ValueError(f"{change} changed the forward pass")


def split_visuals(model, robot, assets, objects, finishes, placed=None):
    """Move the meshes of robot geoms that never collide out of the physics model, into a render asset that also
    states how the robot's drawn geoms are finished: `finishes`, as part_finishes gives them, and what else is drawn
    of the robot: `placed`, as place_drawn gives it. The physics model is the same with and without `placed`.

    Each such geom stays, at its compiled pose, as a small sphere, so geom ids, names and world poses
    are unchanged. Its compiled vertices, normals and faces go to a render asset. MuJoCo builds a face
    BVH for every mesh, so the drawn meshes were most of the model's bytes. The bodies named in objects
    and the parts below them keep their drawn meshes, which are small, because a task's scene holds only
    its own objects. Returns the physics model, its MJCF tree at full precision
    and the render asset."""
    def root(geom):
        body = model.geom_bodyid[geom]
        while model.body_parentid[body]:
            body = model.body_parentid[body]
        return model.body(body).name

    drawn = [i for i in drawn_geoms(model) if root(i) not in objects]
    # A geom under a skin keeps its place in the model and has no mesh in the render asset.
    covered = set(placed["covered"]) if placed else set()
    shown = [i for i in drawn if i not in covered]
    meshes = sorted({int(model.geom_dataid[i]) for i in shown})
    slot = {mesh: k for k, mesh in enumerate(meshes)}
    tree = copy.deepcopy(robot)
    tree.set("model", SCENE_MODEL)
    geoms = {}
    # The model's geoms, not the defaults a description may give them.
    for geom in tree.find("worldbody").iter("geom"):
        if not geom.get("name") or geoms.setdefault(geom.get("name"), geom) is not geom:
            raise ValueError("Expected a distinct name on every geom")
    for i in drawn:
        geom = geoms[model.geom(i).name]
        for key in ("mesh", "euler", "axisangle", "xyaxes", "zaxis"):
            geom.attrib.pop(key, None)
        geom.attrib.update(
            type="sphere",
            size="0.001",
            pos=" ".join(repr(float(v)) for v in model.geom_pos[i]),
            quat=" ".join(repr(float(v)) for v in model.geom_quat[i]),
        )
    kept = {g.get("mesh") for g in tree.iter("geom")}
    asset = tree.find("asset")
    for mesh in asset.findall("mesh"):
        if mesh.get("name") not in kept:
            asset.remove(mesh)
    physics = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"), assets)
    check_physics(model, physics, drawn, "Moving the drawn meshes")
    parts, entries = [], []
    for mesh in meshes:
        vert, normal = model.mesh_vertadr[mesh], model.mesh_normaladr[mesh]
        face, faces = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
        vertices = model.mesh_vert[vert : vert + model.mesh_vertnum[mesh]]
        normals = model.mesh_normal[normal : normal + model.mesh_normalnum[mesh]]
        parts += [
            vertices.astype("<f4"),
            normals.astype("<f4"),
            model.mesh_face[face : face + faces].astype("<u4"),
            model.mesh_facenormal[face : face + faces].astype("<u4"),
        ]
        entry = {"vertices": len(vertices), "normals": len(normals), "faces": int(faces)}
        tex = int(model.mesh_texcoordadr[mesh])
        if tex >= 0:
            texcoords = model.mesh_texcoord[tex : tex + model.mesh_texcoordnum[mesh]]
            parts += [
                texcoords.astype("<f4"),
                model.mesh_facetexcoord[face : face + faces].astype("<u4"),
            ]
            entry["texcoords"] = len(texcoords)
        entries.append(entry)
    added, skins = [], []
    for name, part in placed["parts"].items() if placed else ():
        # One normal per vertex.
        faces = part["faces"].astype("<u4")
        parts += [part["vertices"].astype("<f4"), part["normals"].astype("<f4"), faces, faces]
        added.append({"name": name, "geom": part["on"], "mesh": len(entries), "finish": finishes[2][name]})
        entries.append({"vertices": len(part["vertices"]), "normals": len(part["vertices"]), "faces": len(part["faces"])})
    for name, skin in placed["skins"].items() if placed else ():
        parts += [
            skin["vertices"].astype("<f4"),
            skin["normals"].astype("<f4"),
            skin["uvs"].astype("<f4"),
            skin["faces"].astype("<u4"),
            skin["influences"].astype("<u4"),
            skin["weights"].astype("<f4"),
        ]
        skins.append(
            {
                "name": name,
                "bones": skin["bones"],
                "bind": skin["bind"],
                "vertices": len(skin["vertices"]),
                "faces": len(skin["faces"]),
                "finish": finishes[2][name],
            }
        )
    maps = list(placed["maps"].values()) if placed else []
    parts += maps
    header = json.dumps(
        {
            "format": VISUALS_FORMAT,
            "geoms": [[i, slot[int(model.geom_dataid[i])]] for i in shown],
            "meshes": entries,
            # Each finish is a roughness, a metallic and, where it replaces the geom's own, an sRGB color. A finish
            # with a relief names its normal map by position. Each finished geom names its finish by position.
            "finishes": finishes[0],
            "finished": finishes[1],
            # The robot's geoms that lie under a skin: nothing is drawn of them.
            "covered": sorted(covered),
            # Rigid parts beyond the model's geoms. Each rides on a geom, with its mesh in that geom's frame.
            "added": added,
            # Meshes that bend with the geoms named as bones. After the meshes, each skin holds its vertices, normals
            # and texture coordinates at the bind pose, its faces, and four bones and four weights per vertex.
            "skins": skins,
            # RGBA rows, first row first, after the skins.
            "maps": [{"width": m.shape[1], "height": m.shape[0]} for m in maps],
        },
        separators=(",", ":"),
    ).encode()
    header += b" " * (-len(header) % 4)
    body = b"".join(np.ascontiguousarray(part).tobytes() for part in parts)
    return physics, tree, struct.pack("<I", len(header)) + header + body


def scene_document(environment, objects=()):
    """The MJCF of a scene as a host composes it: the robot, the contact default and bodies of the scene's fixed part,
    then each named object, in order."""
    ground = ET.Element("mujoco")
    contact = contact_default(environment)
    if contact is not None:
        ET.SubElement(ground, "default").append(contact)
    ET.SubElement(ground, "worldbody").extend(environment_bodies(environment))
    stated = "".join(ET.tostring(section, encoding="unicode") for section in ground)
    includes = "".join(f'<include file="objects/{name}.xml"/>' for name in objects)
    return f'<mujoco model="{SCENE_MODEL}"><include file="robot.xml"/>{stated}{includes}</mujoco>'


def part_files(documents, assets):
    """The documents as files, each followed in the result by the meshes and textures they name, in path order."""
    files = {}
    for path, document in documents.items():
        ET.indent(document)
        files[path] = ET.tostring(document, encoding="utf-8", xml_declaration=True)
    for path in sorted(
        {"meshes/" + m.get("file") for d in documents.values() for tag in ("mesh", "texture") for m in d.iter(tag)}
    ):
        files[path] = assets[path]
    return files


def robot_part(physics, environment, assets):
    """Cut the robot out of the physics tree of a package, which also holds the installation's scene, for a host to
    compose a scene with, and return it with the meshes it names."""
    robot = copy.deepcopy(physics)
    world = robot.find("worldbody")
    # The scene's body.
    for body in world.findall("body"):
        if body.get("name") == "environment":
            world.remove(body)
    contact = contact_default(environment)
    if contact is not None:
        # The scene states the contact default, so the robot leaves it to the scene it is compiled with: each of
        # its geoms that took the default says so itself, and keeps it in a scene that states another or none.
        default = robot.find("default")
        default.remove(default.find("geom"))
        if not len(default):
            robot.remove(default)
        for geom in world.iter("geom"):
            geom.attrib.setdefault("solref", contact.get("solref"))
    return part_files({"robot.xml": robot}, assets)


def object_parts(tree, catalog, assets):
    """Cut one MJCF per catalog object out of the tree that holds them, for a host to compose a scene from, and
    return them with the meshes they name."""
    world, asset, held = tree.find("worldbody"), tree.find("asset"), tree.find("equality")
    documents = {}
    for item in catalog:
        body = world.find(f"body[@name='{item['name']}']")
        used = {g.get(key) for g in body.iter("geom") for key in ("mesh", "material")} - {None}
        document = ET.Element("mujoco", model=item["name"])
        if used:
            # The object's meshes, and the textures of its materials, which share their names.
            meshes = ET.SubElement(document, "asset")
            for element in list(asset):
                if element.tag in ("mesh", "texture", "material") and element.get("name") in used:
                    asset.remove(element)
                    meshes.append(element)
        world.remove(body)
        ET.SubElement(document, "worldbody").append(body)
        if "seam" in item:
            cells = [f"{item['name']}_seam_{cell}" for cell in range(item["seam"]["cells"])]
            ET.SubElement(document, "equality").extend([c for c in held if c.get("name") in cells])
        documents[f"objects/{item['name']}.xml"] = document
    return part_files(documents, assets)


def object_entry(model, item):
    """An object as a library's manifest lists it. Bounds enclose its collision geometry in the body frame, so the
    body origin rests -boundsM[0][2] above a flat support when upright. A fixed marker is a weightless mocap body
    that collides with nothing; its bounds enclose its shape. A container also gives its open interior in the same
    frame, a box, and a round one its radius about the box's vertical axis. A fixed object is a mocap body that
    collides. linearDampingPerS is the rate at which an object's travel dies away, and angularSpeedLimitRadS the
    fastest its base may turn. Joints list the moving parts, each by its name, joint kind and range in radians or
    meters; massKg includes them and bounds hold them at joint zero. Affordances name the base's geoms in the model
    that declare each affordance, in catalog order."""
    bounds = object_bounds(model, item["name"])
    if "interiorM" in item and not all(
        bounds[0][i] <= item["interiorM"][0][i] and item["interiorM"][1][i] <= bounds[1][i] for i in range(3)
    ):
        raise ValueError(
            f"Object {item['name']}: interiorM {item['interiorM']} must lie within its collision bounds "
            f"{[[round(float(v), 6) for v in side] for side in bounds]}"
        )
    return {
        "name": item["name"],
        **({"marker": True} if item.get("marker") else {}),
        **({"fixed": True} if item.get("fixed") else {}),
        "massKg": object_mass(item),
        **({k: item[k] for k in ("linearDampingPerS", "angularSpeedLimitRadS") if k in item}),
        "color": item["color"],
        "boundsM": bounds,
        **({"interiorM": item["interiorM"]} if "interiorM" in item else {}),
        **({"interiorRadiusM": item["interiorRadiusM"]} if "interiorRadiusM" in item else {}),
        **(
            {
                "joints": [
                    {
                        "name": part["name"],
                        **({"parent": part["parent"]} if "parent" in part else {}),
                        "kind": part["joint"]["type"],
                        "range": [float(v) for v in part["joint"]["range"]],
                    }
                    for part in item["parts"]
                ]
            }
            if "parts" in item
            else {}
        ),
        **object_affordances(item),
        # The object's named points, each in the frame of the base or of the part it names, with its unit axis.
        **(
            {
                "sites": [
                    {
                        "name": site["name"],
                        **({"part": site["part"]} if "part" in site else {}),
                        "posM": [float(v) for v in site["posM"]],
                        **(
                            {"axis": [float(v) / sqrt(sum(a * a for a in site["axis"])) for v in site["axis"]]}
                            if "axis" in site
                            else {}
                        ),
                    }
                    for site in item["sites"]
                ]
            }
            if "sites" in item
            else {}
        ),
        # What holds two of its parts together until a blade severs it, and what of the object is one.
        **({k: item[k] for k in ("seam", "blade") if k in item}),
    }


def hand_geoms(model, joints):
    """The robot geoms that touch objects, by hand, as measurements name them. A hand is what the last arm joint of
    its side moves. Its geoms belong to the palm where no hand joint lies between them and that joint, and to the
    fingers otherwise. The tips are the fingers' geoms below the last joint of each finger."""

    def chain(body):
        """The body and its ancestors up to the world, nearest first."""
        bodies = [int(body)]
        while bodies[-1]:
            bodies.append(int(model.body_parentid[bodies[-1]]))
        return bodies

    hinged = {int(model.joint(j["name"]).bodyid[0]) for j in joints if j["kind"] == "hand"}
    # A finger's last joint moves a body with no hand joint below it.
    last = {b for b in hinged if not any(b in chain(other)[1:] for other in hinged)}
    hands = {}
    for side in ("left", "right"):
        arm = [
            int(model.joint(j["name"]).bodyid[0])
            for j in joints
            if j["kind"] == "arm" and j["name"].startswith(side)
        ]
        wrist = max(arm, key=lambda body: len(chain(body)))
        groups = {"palm": [], "fingers": [], "tips": []}
        for geom in range(model.ngeom):
            above = chain(model.geom_bodyid[geom])
            if not model.geom_contype[geom] & ROBOT_CONTACT or wrist not in above:
                continue
            name = model.geom(geom).name
            joints_above = [b for b in above[: above.index(wrist)] if b in hinged]
            if not joints_above:
                groups["palm"].append(name)
                continue
            groups["fingers"].append(name)
            if joints_above[0] in last:
                groups["tips"].append(name)
        if not groups["palm"] or not groups["tips"]:
            raise ValueError(f"Expected a palm and fingertips on the {side} hand")
        hands[side] = {key: sorted(names) for key, names in groups.items()}
    return hands


def package_digest(pack):
    """The digest a package is addressed by: of each file's path and content, in path order."""
    package = sha256()
    for file in sorted(p for p in pack.rglob("*") if p.is_file()):
        package.update(file.relative_to(pack).as_posix().encode() + b"\0" + sha256(file.read_bytes()).digest())
    return package.hexdigest()


def compile_one_object(item, cache):
    """Compile one catalog object apart from its library, and return its manifest entry and its files as
    object_parts gives them: its MJCF, then the meshes and textures that names. Nothing else of the library reaches
    either, so a worker process may compile it and a later build may reuse it."""
    tree = ET.Element("mujoco", model="objects")
    ET.SubElement(tree, "compiler", angle="radian", meshdir="meshes", texturedir="meshes")
    asset, world = ET.SubElement(tree, "asset"), ET.SubElement(tree, "worldbody")
    mesh_assets = {f"meshes/{n}": v for n, v in add_objects(world, asset, [item], cache).items()}
    damp_objects(tree, [item], mesh_assets)
    add_seams(tree, [item])
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"), assets=mesh_assets)
    mocap = 1 if item.get("marker") or item.get("fixed") else 0
    if model.nq != 7 * (1 - mocap) + len(item.get("parts", ())) or model.nmocap != mocap:
        raise ValueError(
            f"Expected {item['name']} to be one free body, or one mocap body if it is a marker or fixed, with one joint per part"
        )
    body = model.body(item["name"])
    if abs(body.mass[0] - item.get("massKg", 0)) > 1e-9 or abs(body.subtreemass[0] - object_mass(item)) > 1e-9:
        raise ValueError(f"Mass mismatch for {item['name']}")
    return object_entry(model, item), object_parts(tree, [item], mesh_assets)


def compiler_version():
    """What a compiled object depends on besides its catalog entry and MuJoCo: this file, the libraries it computes
    and encodes with, and the machine, whose arithmetic may round otherwise."""
    return "\0".join(
        (
            sha256(Path(__file__).read_bytes()).hexdigest(),
            *(f"{name} {distribution(name).version}" for name in ("fast-simplification", "numpy", "scipy", "usd-core")),
            f"zlib {zlib.ZLIB_RUNTIME_VERSION}",
            f"python {platform.python_version()}",
            f"{platform.system()} {platform.machine()}",
        )
    )


def compiled_key(item, version):
    """The key of a compiled object. Its catalog entry pins every file it reads by digest, so the entry stands for
    their contents. The entry's fields keep their order, which the object's files and manifest entry repeat."""
    return sha256(f"{version}\0{mujoco.__version__}\0{json.dumps(item, separators=(',', ':'))}".encode()).hexdigest()


def read_compiled(path):
    """The compiled object kept at path, or None if there is none or it is damaged."""
    try:
        with zipfile.ZipFile(path) as archive:
            files = {name: archive.read(name) for name in archive.namelist()}
    except (FileNotFoundError, zipfile.BadZipFile):
        return None
    return json.loads(files.pop("entry.json")), files


def write_compiled(path, entry, files):
    """Keep a compiled object at path. The file appears there whole, whatever other builds write or read it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        staged = Path(staging) / path.name
        with zipfile.ZipFile(staged, "w") as archive:
            for name, content in {"entry.json": json.dumps(entry), **files}.items():
                archive.writestr(name, content)
        os.replace(staged, path)


def compile_objects(catalog, cache):
    """compile_one_object of each catalog object, in catalog order. Those compiled before come from cache/.compiled,
    unless YMIR_OBJECT_CACHE_DISABLE is 1, and the others compile in parallel."""
    kept = os.environ.get("YMIR_OBJECT_CACHE_DISABLE") != "1"
    version = compiler_version()
    paths = [cache / ".compiled" / compiled_key(item, version) for item in catalog]
    compiled = [read_compiled(path) if kept else None for path in paths]
    misses = [index for index, found in enumerate(compiled) if found is None]

    def collect(results):
        for index, result in zip(misses, results, strict=True):
            if kept:
                write_compiled(paths[index], *result)
            compiled[index] = result

    items = [catalog[index] for index in misses]
    if len(items) > 1:
        # Workers start fresh: a fork would copy the state of this process's math and USD threads without them.
        workers = min(len(items), os.cpu_count() or 1, COMPILE_WORKERS)
        with ProcessPoolExecutor(workers, multiprocessing.get_context("spawn")) as pool:
            collect(pool.map(compile_one_object, items, [cache] * len(items)))
    else:
        collect(compile_one_object(item, cache) for item in items)
    return compiled


def check_names(documents):
    """Refuse a library two of whose objects name the same body, joint, geom, mesh, texture, material or constraint,
    as the part lid of pot and the object pot_lid do: no scene could hold both."""
    owners = {}
    for path, document in documents.items():
        for element in ET.fromstring(document).iter():
            # MuJoCo keeps free joints with the joints.
            kind = {"freejoint": "joint"}.get(element.tag, element.tag)
            if "name" in element.attrib and owners.setdefault((kind, element.get("name")), path) != path:
                raise ValueError(f"{owners[kind, element.get('name')]} and {path} both name a {kind} {element.get('name')}")


def compile_library(pack, library, catalog, cache):
    """Compile an object catalog apart from any robot into the directory pack, and return the library's manifest:
    each object packed as its own MJCF and meshes under objects/<name>.bin so hosts load only what a scene places,
    each object's entry, and the sources of the files. The objects compile under the settings every package's robot
    document states."""
    compiled = compile_objects(catalog, cache)
    entries = [entry for entry, _ in compiled]
    documents = {
        path: content
        for _, files in compiled
        for path, content in files.items()
        if path.startswith("objects/")
    }
    # Files are named after the model elements that hold them, so distinct names also keep two objects' files apart.
    check_names(documents)
    objects_dir = pack / "objects"
    objects_dir.mkdir()
    object_parts = {}
    for entry, files in compiled:
        name = entry["name"]
        doc_path = f"objects/{name}.xml"
        ordered = {doc_path: files[doc_path], **{p: files[p] for p in sorted(files) if p != doc_path}}
        blob = pack_files(ordered)
        (objects_dir / f"{name}.bin").write_bytes(blob)
        object_parts[name] = sha256(blob).hexdigest()
    sources = [
        {"object": item["name"], "credit": item["credit"], "files": files}
        for item in catalog
        if (
            files := [
                file
                for geoms in (item["geoms"], *(part["geoms"] for part in item.get("parts", ())))
                for geom in geoms
                # A mesh's files, and a drawn-only box's texture.
                for file in (
                    *(geom[key] for key in ("visual", "buffer", "texture") if key in geom),
                    *geom.get("layers", ()),
                    *geom.get("textures", ()),
                    *geom.get("collision", ()),
                )
            ]
        )
    ]
    (pack / "licenses").mkdir()
    (pack / "licenses/objects.json").write_text(
        json.dumps(
            {
                "changes": "Ymir keeps triangle positions and, where a mesh has a base colour "
                "texture, its texture coordinates and that texture, halved to at most 1024 pixels "
                "a side. It scales the meshes, recomputes each collision part's convex hull, "
                "offsets the meshes into the object frame and draws an untextured mesh in one "
                "flat color. From a USD stage it keeps the meshes' triangles in meters with z up, "
                "one mesh per albedo texture or constant diffuse colour of their materials, and no "
                "other material, physics or metadata.",
                "sources": sources,
            },
            indent=2,
        )
        + "\n"
    )
    # What a physics host sets on the compiled model from the manifest is part of the library, so that its digest
    # tells two libraries apart that differ in it. So is every other field of an object's entry.
    (pack / "objects.json").write_text(json.dumps(entries, indent=2) + "\n")
    digest = package_digest(pack)
    return {
        "schemaVersion": 1,
        "id": library,
        "engine": mujoco.__version__,
        "packageSha256": digest,
        "objectParts": object_parts,
        # Each catalog object, in name order.
        "objects": entries,
    }


def publish_library(output, library, catalog, cache):
    """Build a library into the directory of prepared packages: its package under its digest, its manifest under
    that digest in libraries/, where a recording's replay finds it, and as the current build of its id in
    libraries.json."""
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as staging:
        temp = Path(staging)
        pack = temp / "pack"
        pack.mkdir()
        manifest = compile_library(pack, library, catalog, cache)
        address = output / manifest["packageSha256"]
        if not address.exists():
            pack.rename(address)
        else:
            # Restore missing payloads in a partially removed package without replacing files in use.
            for source in pack.rglob("*"):
                target = address / source.relative_to(pack)
                if source.is_file() and not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    source.rename(target)

        def publish_json(path, value):
            path.parent.mkdir(parents=True, exist_ok=True)
            staged = temp / "publish.json"
            staged.write_text(json.dumps(value, indent=2) + "\n")
            os.replace(staged, path)

        publish_json(output / "libraries" / f"{manifest['packageSha256']}.json", manifest)
        index = output / "libraries.json"
        libraries = json.loads(index.read_text()) if index.is_file() else {}
        publish_json(index, {**libraries, library: manifest})
    return manifest


def pack_files(files):
    """One file holding several: a little-endian header length, the JSON header naming each file and its
    length, padding to four bytes, then the contents in order."""
    header = json.dumps(
        {"format": PARTS_FORMAT, "files": [[path, len(content)] for path, content in files.items()]},
        separators=(",", ":"),
    ).encode()
    header += b" " * (-len(header) % 4)
    return struct.pack("<I", len(header)) + header + b"".join(files.values())


# Native cameras use the scene extent for clipping. Parked catalog objects are outside the workcell.
SCENE_CENTER = "0.45 0 0.65"
VERTICAL_FOV_DEG = 56


def actuate(source, world, actuators, robot_config):
    """Add one position servo per joint, left arm and hand, then right, and return the joints in that order."""
    limits = {
        j.attrib["name"]: j.find("limit").attrib
        for j in source.findall("joint")
        if j.get("type") == "revolute"
    }
    home_angles = robot_config["arm"]["home"]["positionsDeg"]
    joints = []
    for side in ("left", "right"):
        arms = [f"{side}_joint{i}" for i in range(1, 8)]
        fingers = [n for n in limits if n.startswith(side[0] + "_")]
        if len(fingers) != 20:
            raise ValueError(f"Expected twenty finger joints for {side}")
        for i, name in enumerate(arms + fingers):
            lower, upper, effort, speed = (
                float(limits[name][k]) for k in ("lower", "upper", "effort", "velocity")
            )
            arm = i < len(arms)
            servo = robot_config["arm" if arm else "hand"]["servo"]
            stiffness = servo["stiffnessNmPerRad"]
            hinge = world.find(f'.//joint[@name="{name}"]')
            if arm:
                hinge.set("armature", str(servo["armatureKgM2"]))
                # The settings file states what damps an arm joint: its servo. The losses the assembly's URDF gives
                # it would add to that unstated.
                if "losses" in robot_config["hand"]:
                    for passive in ("damping", "frictionloss"):
                        hinge.attrib.pop(passive, None)
            elif "losses" in robot_config["hand"]:
                loss = robot_config["hand"]["losses"]["joints"].get(name)
                if loss is None:
                    raise ValueError(f"Missing hand joint loss parameters for {name}")
                hinge.set("armature", str(loss["armatureKgM2"]))
                hinge.set("damping", str(loss["dampingNmSPerRad"]))
                hinge.set("frictionloss", str(loss["frictionlossNm"]))
                hinge.set("actuatorfrcrange", f"{-effort} {effort}")
            else:
                hinge.set("armature", str(servo["armatureKgM2"]))
                hinge.set("actuatorfrcrange", f"{-effort} {effort}")
            # Arm damping follows from the compiled inertia below.
            ET.SubElement(
                actuators,
                "position",
                name=name,
                joint=name,
                kp=str(stiffness[i] if arm else stiffness),
                kv="0",
                ctrlrange=f"{lower} {upper}",
                **({"forcerange": f"{-effort} {effort}"} if arm else {}),
            )
            home = radians(home_angles[side][i]) if arm else max(lower, min(upper, 0))
            joints.append(
                {
                    "name": name,
                    "kind": "arm" if arm else "hand",
                    "lower": lower,
                    "upper": upper,
                    "effort": effort,
                    "speed": speed,
                    "home": home,
                }
            )
    return joints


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


if __name__ == "__main__":
    main()
