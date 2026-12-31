"""The files of a prepared package: visuals, finishes, MJCF parts and the package's digest."""

import copy
import json
import re
import struct
from hashlib import sha256
from math import radians
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from .mjcf import ROBOT_CONTACT, contact_default, environment_bodies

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


def pack_files(files):
    """One file holding several: a little-endian header length, the JSON header naming each file and its
    length, padding to four bytes, then the contents in order."""
    header = json.dumps(
        {"format": PARTS_FORMAT, "files": [[path, len(content)] for path, content in files.items()]},
        separators=(",", ":"),
    ).encode()
    header += b" " * (-len(header) % 4)
    return struct.pack("<I", len(header)) + header + b"".join(files.values())
