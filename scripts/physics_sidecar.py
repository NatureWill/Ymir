"""A physics engine beside the episode host.

The host opens a pair of named pipes and sends one request at a time: a little-endian length, then JSON. The reply
has the same framing and holds either the result or `error`. The engine compiles each task's scene from the
package's parts, as the host's own MuJoCo world does, and reports the state in the host's terms: the workcell's
joints in manifest order, and each declared object's pose, velocities and contacts. Arithmetic on the state, such
as a speed, is left to the host, so every engine's measurement goes through the same code.
"""

import argparse
import json
import math
import platform
import re
import shutil
import struct
import sys
from hashlib import sha256
from pathlib import Path

import mujoco
import numpy as np

PARKED = (0.0, 0.0, 1000.0)
MESH_PATH = r"meshes/[A-Za-z0-9_][A-Za-z0-9_.-]*"
PART_PATHS = {
    "robot": re.compile(rf"^(robot\.xml|{MESH_PATH})$"),
    "library": re.compile(rf"^(objects/[a-z][a-z0-9_]{{0,31}}\.xml|{MESH_PATH})$"),
}


def read_parts(data, of):
    """The files of a robot package's parts or of an object library's, in the container scripts/prepare_workcell.py
    writes: a package's are its robot and the robot's meshes, a library's its objects and theirs."""
    if len(data) < 4:
        raise ValueError("Invalid workcell parts")
    (length,) = struct.unpack_from("<I", data)
    if length % 4 or 4 + length > len(data):
        raise ValueError("Invalid workcell parts")
    header = json.loads(data[4 : 4 + length])
    if header.get("format") != "ymir-parts@1" or not isinstance(header.get("files"), list):
        raise ValueError("Invalid workcell parts")
    parts, offset = {}, 4 + length
    for path, size in header["files"]:
        if not PART_PATHS[of].match(path) or path in parts or offset + size > len(data):
            raise ValueError("Invalid workcell parts")
        parts[path] = data[offset : offset + size]
        offset += size
    if offset != len(data) or (of == "robot" and "robot.xml" not in parts):
        raise ValueError("Invalid workcell parts")
    return parts


def scene_files(robot, libraries):
    """The files a scene is composed from: the robot's parts and each object library's, which are built apart and
    share one folder of meshes."""
    files = read_parts(robot, "robot")
    for library in libraries:
        objects = read_parts(library, "library")
        shared = sorted(set(files) & set(objects))
        if shared:
            raise ValueError(f"The robot and the object libraries hold {shared[0]} more than once")
        files.update(objects)
    return files


# Where an engine keeps the fixed part of the scene the host sent, beside the package's parts.
GROUND = "ground.xml"


def scene_document(objects):
    """The MJCF of a scene: the robot, the scene's fixed part, then each object's document, in order. A catalog
    object's document has the object's name, an instance's the name `instance_file` gives it."""
    return (
        '<mujoco model="workcell"><include file="robot.xml"/>'
        + f'<include file="{GROUND}"/>'
        + "".join(f'<include file="objects/{name}.xml"/>' for name in objects)
        + "</mujoco>"
    )


OBJECT_NAME = re.compile(r"[a-z][a-z0-9_]{0,31}")
OBJECT_COLOR = re.compile(r"#[0-9a-fA-F]{6}")
ASSET_SECTION = re.compile(r"<asset(?:\s[^<>]*)?(?:/>|>[\s\S]*?</asset>)")
BODY_SECTION = re.compile(r"<(worldbody|equality)(?:\s[^<>]*)?>[\s\S]*?</\1>")
ELEMENT = re.compile(r"<[A-Za-z][^<>]*>")
NAMED = re.compile(r'(\s)(name|body1|body2)="([^"]*)"')


def instance_file(name):
    """The document of an instance beside the catalog's, under a name no catalog object can have."""
    return f"__inst_{name}"


def attribute(tag, key):
    found = re.search(rf'\s{key}="([^"]*)"', tag)
    return found.group(1) if found else None


def instance_document(xml, asset, name, include_assets, color=None):
    """The MJCF of one instance of a catalog object, from the object's own document as scripts/prepare_workcell.py
    writes it, as src/physics/mujoco.ts writes it for the host's own world.

    The first instance of an object in a scene keeps the document's meshes, textures and materials, and the others
    leave them out and share them. The bodies, joints, geoms and constraints take the instance's name where they have
    the object's: an element named after the object, or after the object and an underscore. The meshes and materials a
    geom draws keep their names. With a color, the untextured primitive geoms draw in it and keep their opacity.
    """
    textured = {
        attribute(tag, "name") or ""
        for section in ASSET_SECTION.findall(xml)
        for tag in re.findall(r"<material\b[^<>]*>", section)
        if attribute(tag, "texture") is not None
    }
    rgb = [f"{int(color[i : i + 2], 16) / 255:.6g}" for i in (1, 3, 5)] if color else None

    def renamed(value):
        return name + value[len(asset) :] if value == asset or value.startswith(asset + "_") else value

    def element(match):
        tag = match.group(0)
        if name != asset:
            tag = NAMED.sub(lambda m: f'{m.group(1)}{m.group(2)}="{renamed(m.group(3))}"', tag)
        if rgb is None or not re.match(r"<geom\b", tag):
            return tag
        kind, material = attribute(tag, "type") or "sphere", attribute(tag, "material")
        if kind == "mesh" or attribute(tag, "mesh") is not None or material in textured:
            return tag
        stated = (attribute(tag, "rgba") or "").split()
        rgba = f' rgba="{" ".join(rgb)} {stated[3] if len(stated) > 3 else "1"}"'
        tag = re.sub(r'\srgba="[^"]*"', "", tag, count=1)
        return re.sub(r"\s*(/?)>$", lambda m: f"{rgba}{' /' if m.group(1) else ''}>", tag)

    kept = ASSET_SECTION.sub(lambda m: m.group(0) if include_assets else "", xml)
    return BODY_SECTION.sub(lambda m: ELEMENT.sub(element, m.group(0)), kept)


def scene_refs(objects):
    """The objects of a scene as the host names them: a catalog object by its name, or an instance with its own name,
    the catalog object as its asset, and its color where it has one."""
    refs = []
    for item in objects:
        ref = {"name": item} if isinstance(item, str) else item
        if not isinstance(ref, dict) or not isinstance(ref.get("name"), str):
            raise ValueError("Unknown or repeated workcell object")
        name, color = ref["name"], ref.get("color")
        asset = ref.get("asset") or name
        if (
            not OBJECT_NAME.fullmatch(name)
            or not isinstance(asset, str)
            or name in [r["name"] for r in refs]
            or (color is not None and not (isinstance(color, str) and OBJECT_COLOR.fullmatch(color)))
        ):
            raise ValueError("Unknown or repeated workcell object")
        refs.append({"name": name, "asset": asset, "color": color})
    return refs


def instance_entry(entry, ref):
    """A catalog entry as one instance of it stands in a scene: under the instance's name, in the instance's color
    where it states one, with the affordance geoms named after the instance, as the scene's model names them."""
    asset, name = entry["name"], ref["name"]
    if name == asset and ref.get("color") is None:
        return entry

    def renamed(geom):
        return name + geom[len(asset) :] if geom == asset or geom.startswith(asset + "_") else geom

    instance = {**entry, "name": name, "color": ref.get("color") or entry["color"]}
    if "affordances" in entry:
        instance["affordances"] = {k: [renamed(g) for g in geoms] for k, geoms in entry["affordances"].items()}
    return instance


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def norm(v):
    return math.sqrt(dot(v, v))


class Engine:
    """The scenes, starts and measurements of an episode, in the workcell's terms.

    An engine that integrates a MuJoCo model shares this bookkeeping: which coordinates are the workcell's joints
    and the objects' poses, and which geoms are the table, the robot, an object or one of its parts. A subclass
    compiles the model, names its elements and holds its state.
    """

    def __init__(self, spec, parts, root, object_sources=None):
        self.spec = spec
        self.root = Path(root)
        self.written_paths = set()
        self.object_sources = object_sources or {}
        for path, content in parts.items():
            target = self.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            self.written_paths.add(path)
        self.model = None
        self.signature = None
        self.entries = []
        self.refs = []
        self.declared = []
        self.placed = []

    def ensure_objects(self, names):
        """Unpack only the per-object `.bin` files the requested scene needs, checking each digest."""
        for name in names:
            doc_path = f"objects/{name}.xml"
            if doc_path in self.written_paths:
                continue
            source = self.object_sources.get(name)
            if source is None:
                raise ValueError(f"Missing object parts for {name}")
            path, expected = source
            data = path.read_bytes()
            if sha256(data).hexdigest() != expected:
                raise ValueError("Object library checksum mismatch")
            files = read_parts(data, "library")
            if doc_path not in files:
                raise ValueError(f"Object parts for {name} do not contain {doc_path}")
            shared = sorted(self.written_paths & set(files))
            if shared:
                raise ValueError(f"The robot and the object libraries hold {shared[0]} more than once")
            for rel, content in files.items():
                target = self.root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
                self.written_paths.add(rel)

    def scene(self, ground, objects):
        """Holds the scene's fixed part, the bodies the host wrote for it, and the given objects for the next reset:
        catalog objects by name, or instances of them, each with its own name, its asset and its color."""
        refs = scene_refs(objects)
        entries = []
        for ref in refs:
            entry = next((o for o in self.spec["objects"] if o["name"] == ref["asset"]), None)
            if entry is None:
                raise ValueError("Unknown or repeated workcell object")
            entries.append(instance_entry(entry, ref))
        if not isinstance(ground, str):
            raise ValueError("Expected the scene's ground as text")
        signature = (ground, tuple((ref["name"], ref["asset"], ref["color"]) for ref in refs))
        if signature == self.signature:
            return
        # Each catalog object is unpacked once, however many instances the scene places.
        self.ensure_objects(list(dict.fromkeys(ref["asset"] for ref in refs)))
        self.signature = self.model = None
        self.entries, self.refs = entries, refs
        (self.root / GROUND).write_text(f'<mujoco model="ground">{ground}</mujoco>')
        self.compose()
        self.signature = signature

    def scene_file(self):
        """The MJCF of the scene the host named, beside the package's parts. A catalog object under its own name and
        in its own color is included as its library wrote it. Any other instance gets a document of its own beside
        it, and only the first instance of a catalog object brings the object's meshes, textures and materials."""
        path = self.root / "scene.xml"
        files, seen = [], set()
        for ref in self.refs:
            name, asset, color = ref["name"], ref["asset"], ref["color"]
            include_assets = asset not in seen
            seen.add(asset)
            if name == asset and include_assets and color is None:
                files.append(asset)
                continue
            source = (self.root / f"objects/{asset}.xml").read_text()
            target = self.root / f"objects/{instance_file(name)}.xml"
            target.write_text(instance_document(source, asset, name, include_assets, color))
            files.append(instance_file(name))
        path.write_text(scene_document(files))
        return path

    def bind(self, model, lookup, geoms):
        """Takes over a compiled model after checking it against the manifest.

        `lookup(kind, name)` is the index of a named joint, actuator or body, or -1. `geoms` lists, per geom, its
        name, the catalog object it belongs to and that object's part, or None for each.
        """
        spec, obj = self.spec, mujoco.mjtObj

        def ident(kind, name):
            index = lookup(kind, name)
            if index < 0:
                raise ValueError(f"Missing model element {name}")
            return index

        entries = self.entries
        coordinates = len(spec["joints"]) + sum(
            (0 if o.get("marker") or o.get("fixed") else 7) + len(o.get("joints", [])) for o in entries
        )
        if (
            model.nq != coordinates
            or abs(model.opt.timestep * spec["physicsHz"] - 1) > 1e-12
            or abs(model.opt.impratio - spec["solver"]["impratio"]) > 1e-6
        ):
            raise ValueError("Incompatible MuJoCo model or clock")
        addresses = []
        for i, j in enumerate(spec["joints"]):
            joint = ident(obj.mjOBJ_JOINT, j["name"])
            if (
                ident(obj.mjOBJ_ACTUATOR, j["name"]) != i
                or model.actuator_trnid[i, 0] != joint
                or abs(model.actuator_ctrlrange[i, 0] - j["lower"]) > 1e-6
                or abs(model.actuator_ctrlrange[i, 1] - j["upper"]) > 1e-6
            ):
                raise ValueError(f"Actuator mismatch: {j['name']}")
            addresses.append(int(model.jnt_qposadr[joint]))
        names = [e["name"] for e in entries]
        owner_of = np.full(model.ngeom, -1, dtype=np.int64)
        part_of = np.full(model.ngeom, -1, dtype=np.int64)
        objects = []
        for index, entry in enumerate(entries):
            name = entry["name"]
            parts = []
            for declared in entry.get("joints", []):
                joint = ident(obj.mjOBJ_JOINT, f"{name}_{declared['name']}")
                parts.append(
                    {
                        "name": declared["name"],
                        "position": int(model.jnt_qposadr[joint]),
                        "velocity": int(model.jnt_dofadr[joint]),
                    }
                )
            item = {"name": name, "parts": parts}
            if entry.get("marker") or entry.get("fixed"):
                item.update(fixed=True, marker=bool(entry.get("marker")))
            else:
                body = ident(obj.mjOBJ_BODY, name)
                free = model.body_jntadr[body]
                if model.body_jntnum[body] != 1 or model.jnt_type[free] != mujoco.mjtJoint.mjJNT_FREE:
                    raise ValueError(f"Expected a free body: {name}")
                # As the host's own MuJoCo world sets it: the drag on the object's travel.
                if "linearDampingPerS" in entry:
                    dof = int(model.jnt_dofadr[free])
                    model.dof_damping[dof : dof + 3] = entry["linearDampingPerS"] * entry["massKg"]
                item.update(body=body, position=int(model.jnt_qposadr[free]), velocity=int(model.jnt_dofadr[free]))
                if "angularSpeedLimitRadS" in entry:
                    item["turnLimit"] = entry["angularSpeedLimitRadS"]
            points = {
                s["name"]: (ident(obj.mjOBJ_BODY, f"{name}_{s['part']}" if "part" in s else name), s["posM"])
                for s in (entry.get("sites", []) if "seam" in entry or "blade" in entry else [])
            }
            if "seam" in entry:
                seam = entry["seam"]
                first, second = (ident(obj.mjOBJ_BODY, name if p == "base" else f"{name}_{p}") for p in seam["parts"])
                held = [ident(obj.mjOBJ_EQUALITY, f"{name}_seam_{cell}") for cell in range(seam["cells"])]
                for cell, eq in enumerate(held):
                    if (
                        model.eq_type[eq] != mujoco.mjtEq.mjEQ_CONNECT
                        or model.eq_obj1id[eq] != first
                        or model.eq_obj2id[eq] != second
                    ):
                        raise ValueError(f"Expected cell {cell} of the seam of {name} between {' and '.join(seam['parts'])}")
                (_, start), (_, end) = (points[site] for site in seam["line"])
                item["seam"] = {
                    **{k: seam[k] for k in ("reachM", "minLoadN", "toughnessJPerM")},
                    "bodies": (first, second),
                    "start": start,
                    "span": [b - a for a, b in zip(start, end)],
                    "held": held,
                    "rupture": [0.0] * len(held),
                }
            if "blade" in entry:
                item["blade"] = (*points[entry["blade"]["site"]], entry["blade"]["radiusM"])
            objects.append(item)
        for g, (_, owner, part) in enumerate(geoms):
            if owner not in names:
                continue
            owner_of[g] = names.index(owner)
            if part is not None:
                declared = [p["name"] for p in objects[owner_of[g]]["parts"]]
                if part not in declared:
                    raise ValueError(f"Unknown part {part} of {owner}")
                part_of[g] = declared.index(part)
        tables = [g for g, (name, _, _) in enumerate(geoms) if name == "table_top"]
        if len(tables) != 1:
            raise ValueError("Missing model element table_top")
        self.model = model
        self.addresses, self.objects = addresses, objects
        self.owner_of, self.part_of, self.table = owner_of, part_of, tables[0]
        self.owner = np.full(model.ngeom, -1, dtype=np.int64)
        self.declared, self.placed, self.sealed = [], [], []
        self.geom_names = [name for name, _, _ in geoms]
        # The robot's colliding geoms carry this contact type, the hands' beside the one that lets them meet.
        self.robot = (model.geom_contype & 2) != 0

    def reset(self, placements, joints, controls=None):
        """Places the declared objects at the poses the host resolved and parks the others."""
        model = self.model
        count = len(self.addresses)
        if len(joints) != count:
            raise ValueError("Invalid joint reset")
        if controls is not None and len(controls) != model.nu:
            raise ValueError("Expected one command per actuator")
        names = [o["name"] for o in self.objects]
        declared = [names.index(p["name"]) if p["name"] in names else -1 for p in placements]
        if -1 in declared or len(set(declared)) != len(declared):
            raise ValueError("Unknown or repeated workcell object")
        poses = []
        for i in range(len(self.objects)):
            slot = declared.index(i) if i in declared else -1
            poses.append(
                [float(v) for v in placements[slot]["pose"]]
                if slot >= 0
                else [PARKED[0], PARKED[1] + i, PARKED[2], 1.0, 0.0, 0.0, 0.0]
            )
        qpos, qvel, ctrl = self.clear(declared, poses)
        for i, value in enumerate(joints):
            qpos[self.addresses[i]] = ctrl[i] = value
        if controls is not None:
            ctrl[:] = controls
        self.declared, self.placed = declared, poses
        # The engine closed every seam again.
        self.sealed = [self.objects[i]["seam"] for i in declared if "seam" in self.objects[i]]
        for seam in self.sealed:
            seam["rupture"] = [0.0] * len(seam["held"])
        for i, item in enumerate(self.objects):
            slot = declared.index(i) if i in declared else -1
            for part in item["parts"]:
                start = placements[slot].get("joints") or {} if slot >= 0 else {}
                qpos[part["position"]] = start.get(part["name"]) or 0
            if "fixed" not in item:
                qpos[item["position"] : item["position"] + 7] = poses[i]
        # A marker touches nothing, so its geoms belong to no declared object.
        self.owner[:] = -1
        for g in np.flatnonzero(self.owner_of >= 0):
            index = int(self.owner_of[g])
            if index in declared and not self.objects[index].get("marker"):
                self.owner[g] = declared.index(index)
        self.commit(qpos, qvel, ctrl)

    def sever(self, contacts, xpos, xmat, cvel, com):
        """Spends on each seam what the blades did to it in the step just taken, and returns the constraints of the
        cells that gave way. src/physics/mujoco.ts does the same for the host's own world, in the same order.

        `contacts` gives the step's contacts that hold a constraint, each as its two geoms, its point, its normal and
        its normal force. The others are the bodies' poses and velocities in that step, and their trees' centers of
        mass, as MuJoCo holds them.
        """
        body_of, root_of = self.model.geom_bodyid, self.model.body_rootid

        def turned(body, v):
            return [dot(row, v) for row in xmat[body].reshape(3, 3).tolist()]

        def point(body, pos):
            return [a + b for a, b in zip(xpos[body].tolist(), turned(body, pos))]

        def velocity(body, p):
            wx, wy, wz, vx, vy, vz = cvel[body].tolist()
            x, y, z = (a - b for a, b in zip(p, com[root_of[body]].tolist()))
            return vx + wy * z - wz * y, vy + wz * x - wx * z, vz + wx * y - wy * x

        cuts = [[] for _ in self.sealed]
        for geoms, p, normal, load in contacts:
            for glued, cutting in (geoms, geoms[::-1]):
                body, slot = int(body_of[glued]), self.owner[cutting]
                s = next((s for s, seam in enumerate(self.sealed) if body in seam["bodies"]), None)
                blade = self.objects[self.declared[slot]].get("blade") if slot >= 0 else None
                if s is None or blade is None or slot == self.owner[glued]:
                    continue
                seam, (carrier, pos, radius) = self.sealed[s], blade
                if norm([a - b for a, b in zip(p, point(carrier, pos))]) > radius:
                    continue
                # The contact's nearest point of the seam's line, as a share of its length.
                start, span = point(seam["bodies"][0], seam["start"]), turned(seam["bodies"][0], seam["span"])
                away = [a - b for a, b in zip(p, start)]
                share = min(1.0, max(0.0, dot(away, span) / dot(span, span)))
                if norm([a - share * b for a, b in zip(away, span)]) > seam["reachM"]:
                    continue
                v = [a - b for a, b in zip(velocity(int(body_of[cutting]), p), velocity(body, p))]
                along, cells = dot(v, normal), len(seam["held"])
                slip = norm([a - along * b for a, b in zip(v, normal)])
                cuts[s].append((min(cells - 1, math.floor(share * cells)), load, slip))
        released = []
        for seam, found in zip(self.sealed, cuts):
            if sum(load for _, load, _ in found) < seam["minLoadN"]:
                continue
            rupture, held = seam["rupture"], seam["held"]
            energy = (seam["toughnessJPerM"] * norm(seam["span"])) / len(held)
            for cell, load, slip in found:
                rupture[cell] = min(1.0, rupture[cell] + (load * slip) / self.spec["physicsHz"] / energy)
                if rupture[cell] == 1:
                    released.append(held[cell])
        return released

    def state(self):
        """The joints, the commands in effect, and each declared object's pose, velocities and contacts."""
        qpos, qvel, ctrl, pairs = self.read()
        touched = [{"table": False, "robot": set(), "objects": set(), "parts": {}} for _ in self.declared]
        for first, second in pairs:
            for geom, other in ((first, second), (second, first)):
                slot = self.owner[geom]
                if slot < 0:
                    continue
                if other == self.table:
                    touched[slot]["table"] = True
                if self.owner[other] >= 0:
                    touched[slot]["objects"].add(int(self.owner[other]))
                if self.robot[other]:
                    touched[slot]["robot"].add(self.geom_names[other])
                    # The robot geoms on each part, by the part's place among the object's parts, -1 for its base.
                    touched[slot]["parts"].setdefault(int(self.part_of[geom]), set()).add(self.geom_names[other])
        objects = []
        for slot, index in enumerate(self.declared):
            item, parts = self.objects[index], self.objects[index]["parts"]
            if "fixed" in item:
                # A marker or fixed object keeps the pose reset gave it.
                pose, velocity = self.placed[index], None
            else:
                pose = qpos[item["position"] : item["position"] + 7].tolist()
                velocity = qvel[item["velocity"] : item["velocity"] + 6].tolist()
            state = {
                "pose": pose,
                "velocity": velocity,
                "table": touched[slot]["table"],
                "robot": sorted(touched[slot]["robot"]),
                "touching": sorted(touched[slot]["objects"]),
            }
            if parts:
                state["joints"] = [float(qpos[p["position"]]) for p in parts]
                state["jointVelocities"] = [float(qvel[p["velocity"]]) for p in parts]
                on = {"base" if k < 0 else parts[k]["name"]: sorted(g) for k, g in touched[slot]["parts"].items()}
                state["robotParts"] = sorted(on)
                state["robotOn"] = {part: on[part] for part in sorted(on)}
            if "seam" in item:
                state["rupture"] = item["seam"]["rupture"]
            objects.append(state)
        return {
            "joints": [float(qpos[a]) for a in self.addresses],
            "targets": ctrl[: len(self.addresses)].tolist(),
            "objects": objects,
        }


class MujocoEngine(Engine):
    """Native MuJoCo on the package the host's world composes its scenes from."""

    @staticmethod
    def backend():
        return {
            "id": "mujoco-native",
            "engine": "mujoco",
            "version": mujoco.mj_versionString(),
            "device": "cpu",
            "platform": f"{platform.system().lower()}-{platform.machine()}",
        }

    def compose(self):
        if mujoco.mj_versionString() != self.spec["engine"]:
            raise ValueError("Incompatible MuJoCo model or clock")
        model = mujoco.MjModel.from_xml_path(str(self.scene_file()))
        obj = mujoco.mjtObj
        names = [e["name"] for e in self.entries]
        geoms = []
        for g in range(model.ngeom):
            body = int(model.geom_bodyid[g])
            label = mujoco.mj_id2name(model, obj.mjOBJ_BODY, body)
            root = mujoco.mj_id2name(model, obj.mjOBJ_BODY, int(model.body_rootid[body]))
            owner = root if root in names else None
            # A moving part is a body below its object's, named after the object and the part's joint.
            part = label[len(owner) + 1 :] if owner is not None and owner != label else None
            geoms.append((mujoco.mj_id2name(model, obj.mjOBJ_GEOM, g), owner, part))
        self.bind(model, lambda kind, name: mujoco.mj_name2id(model, kind, name), geoms)
        self.data = mujoco.MjData(model)
        self.mocap = {}
        for index, (entry, item) in enumerate(zip(self.entries, self.objects)):
            if "fixed" not in item:
                continue
            body = mujoco.mj_name2id(model, obj.mjOBJ_BODY, entry["name"])
            mocap = int(model.body_mocapid[body])
            if mocap < 0 or model.body_jntnum[body] != 0:
                raise ValueError(f"Expected a mocap body: {entry['name']}")
            self.mocap[index] = mocap

    def clear(self, declared, poses):
        mujoco.mj_resetData(self.model, self.data)
        return self.data.qpos, self.data.qvel, self.data.ctrl

    def commit(self, qpos, qvel, ctrl):
        model, data = self.model, self.data
        for index, mocap in self.mocap.items():
            data.mocap_pos[mocap] = self.placed[index][:3]
            data.mocap_quat[mocap] = self.placed[index][3:]
        for index, item in enumerate(self.objects):
            if "fixed" in item or index in self.declared:
                continue
            # mj_resetData cleared the applied forces. A parked object gets its weight back as support.
            body = item["body"]
            data.xfrc_applied[body, 2] = -model.body_subtreemass[body] * model.opt.gravity[2]
        mujoco.mj_forward(model, data)

    def step(self, controls, tick):
        model, data = self.model, self.data
        if len(controls) != model.nu:
            raise ValueError("Expected one command per actuator")
        data.ctrl[:] = controls
        mujoco.mj_step(model, data)
        if self.sealed:
            contact = data.contact
            active = np.flatnonzero(contact.efc_address >= 0)
            # An elliptic cone's first row is the contact's normal force.
            found = zip(
                contact.geom[active].tolist(),
                contact.pos[active].tolist(),
                contact.frame[active, :3].tolist(),
                data.efc_force[contact.efc_address[active]].tolist(),
            )
            for eq in self.sever(found, data.xpos, data.xmat, data.cvel, data.subtree_com):
                data.eq_active[eq] = 0
        # As the host's own MuJoCo world does: an object's turning is cut to its limit 120 times a second.
        for index in [] if tick % (self.spec["physicsHz"] // 120) else self.declared:
            item = self.objects[index]
            if "turnLimit" in item:
                turn = data.qvel[item["velocity"] + 3 : item["velocity"] + 6]
                speed = float(np.linalg.norm(turn))
                if speed > item["turnLimit"]:
                    turn *= item["turnLimit"] / speed
        # mj_step integrates qpos after evaluating its contacts. Sample the new state.
        mujoco.mj_forward(model, data)
        if abs(data.time - tick / self.spec["physicsHz"]) > 1e-8:
            raise ValueError(f"MuJoCo lost the episode clock at tick {tick}")

    def read(self):
        data, contact = self.data, self.data.contact
        active = np.flatnonzero((contact.efc_address >= 0) & (contact.dist <= 0))
        return data.qpos, data.qvel, data.ctrl, contact.geom[active]

    def warnings(self):
        return [int(n) for n in self.data.warning.number]


def handle(engine, request):
    op = request.get("op")
    if op == "scene":
        engine.scene(request["ground"], request["objects"])
        return {}
    if op == "reset":
        engine.reset(request["objects"], request["joints"], request.get("controls"))
        return engine.state()
    if op == "step":
        engine.step(request["controls"], request["tick"])
        return engine.state()
    if op == "warnings":
        return {"warnings": engine.warnings()}
    raise ValueError(f"Unknown operation {op}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, help="the workcell manifest as JSON")
    parser.add_argument("--parts", required=True, help="the package's parts")
    parser.add_argument(
        "--library", required=True, action="append", help="an object library's parts, once per library in order"
    )
    parser.add_argument("--requests", required=True, help="the pipe the host writes")
    parser.add_argument("--replies", required=True, help="the pipe the host reads")
    parser.add_argument("--scenes", required=True, help="a new directory for the engine's scene files")
    args = parser.parse_args()
    replies = open(args.replies, "wb", buffering=0)
    requests = open(args.requests, "rb", buffering=0)
    # The scene files live in the host's directory, which the host removes when it closes the engine.
    root = Path(args.scenes)
    root.mkdir()

    def send(reply):
        body = json.dumps(reply, separators=(",", ":"), allow_nan=False).encode()
        replies.write(struct.pack("<I", len(body)) + body)

    def receive(size):
        data = b""
        while len(data) < size:
            chunk = requests.read(size - len(data))
            if not chunk:
                # The host is gone without closing the engine, so nothing else removes the scene files.
                shutil.rmtree(root, ignore_errors=True)
                sys.exit(0)
            data += chunk
        return data

    try:
        spec = json.loads(Path(args.spec).read_text())
        robot = Path(args.parts).read_bytes()
        if sha256(robot).hexdigest() != spec.get("partsSha256"):
            raise ValueError("Workcell parts checksum mismatch")
        spec_libraries = spec.get("libraries", [])
        if len(args.library) != len(spec_libraries):
            raise ValueError("Expected one library path per workcell library")
        monolithic = []
        object_sources = {}
        for path_str, library in zip(args.library, spec_libraries, strict=True):
            lib_path = Path(path_str)
            if "objectParts" in library:
                if not lib_path.is_dir():
                    raise ValueError(f"Expected per-object library directory at {lib_path}")
                for name, expected in library["objectParts"].items():
                    object_sources[name] = (lib_path / f"{name}.bin", expected)
            else:
                data = lib_path.read_bytes()
                if sha256(data).hexdigest() != library.get("partsSha256"):
                    raise ValueError("Object library checksum mismatch")
                monolithic.append(data)
        parts = scene_files(robot, monolithic)
        engine = MujocoEngine(spec, parts, root)
        engine.object_sources = object_sources
        send({"backend": engine.backend()})
    except Exception as error:  # The host reports why the engine did not start.
        send({"error": f"{type(error).__name__}: {error}"})
        return 1
    while True:
        (size,) = struct.unpack("<I", receive(4))
        request = json.loads(receive(size))
        if request.get("op") == "close":
            return 0
        try:
            send(handle(engine, request))
        except Exception as error:
            send({"error": f"{type(error).__name__}: {error}"})


if __name__ == "__main__":
    sys.exit(main())
