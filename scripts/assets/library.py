"""Object libraries: catalog objects compiled apart from any robot, kept in a cache and published."""

import json
import multiprocessing
import os
import platform
import tempfile
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib.metadata import distribution
from math import pi, sqrt
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from .mesh import box_mesh, cell_hulls, convex_hull, encode_obj, encode_stl, read_mesh, texture_png, visual_mesh
from .oss import fetch
from .package import pack_files, package_digest, part_files

# The most processes that compile a library's objects at once.
COMPILE_WORKERS = 32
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
    """What a compiled object depends on besides its catalog entry and MuJoCo: the modules of this package, the
    libraries it computes and encodes with, and the machine, whose arithmetic may round otherwise."""
    package_sources = sha256()
    for source in sorted(Path(__file__).parent.glob("*.py")):
        package_sources.update(source.name.encode() + b"\0" + sha256(source.read_bytes()).digest())
    return "\0".join(
        (
            package_sources.hexdigest(),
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
