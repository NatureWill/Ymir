"""Workcell profiles, scenes, robot descriptions and the drawn parts and hulls they name, read and checked."""

import json
import os
import re
from math import isfinite
from pathlib import Path

import mujoco
import numpy as np

from .common import MEMBER, OBJECT_NAME, ROOT, check_fields, numbers

# The repository's files that a profile or a robot description may name without a directory of its own.
ASSETS = ROOT / "assets"
# The repository's workcell profiles, one directory each with a profile.json, and the file that names the default.
WORKCELLS = ROOT / "workcells"
STATION_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,31}")
LOOK_NAME = re.compile(r"[a-z][a-z0-9_-]{0,31}")
HOUSING_MODES = ("always", "toggle", "off")
# The robot description inside a hardware archive, unless its profile names another.
DEFAULT_URDF = "urdf/dex_rokae_wuji_v2_head.urdf"
# Precomputed convex pieces of collision meshes: a file of this family holds them.
HULLS_FORMAT = re.compile(r"ymir-[a-z0-9-]+@1")
# The places a task can set its objects, one file each, and the one a task that names none uses.
SCENES = ROOT / "assets/scenes"
SCENE_NAME = re.compile(r"[a-z][a-z0-9-]{0,31}")
DEFAULT_ENVIRONMENT = "workstation"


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


def read_environments(scene):
    """The environments a package holds: the default one, which is the fixed part of the installation's scene."""
    if not isinstance(scene, str) or not SCENE_NAME.fullmatch(scene):
        raise ValueError("Name the installation's scene, a file of assets/scenes without its extension")
    if not (SCENES / f"{scene}.json").is_file():
        raise ValueError(f"Missing the scene {scene}")
    return {DEFAULT_ENVIRONMENT: read_ground(SCENES / f"{scene}.json")}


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
