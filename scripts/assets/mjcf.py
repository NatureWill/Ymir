"""The MJCF of a robot in its installation: assembly from the URDF, contacts, actuators and ground."""

import copy
import re
from hashlib import sha256
from math import radians, sqrt
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .config import DEFAULT_URDF
from .mesh import convex_hull, encode_stl, prepare_collision_mesh, prepare_stl

OPTICAL = "head_camera_color_optical_frame"
FINGER_NAMES = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")


def contact_default(environment):
    """The geom default a scene's contact states, or None: how a contact closes where a geom states no time constant
    of its own. It holds for the whole document the scene is compiled in."""
    contact = environment.get("contact")
    if contact is None:
        return None
    return ET.Element("geom", solref=f"{float(contact['timeConstS'])!r} {contact['dampingRatio']!r}")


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
