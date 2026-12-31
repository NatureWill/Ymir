"""The object catalog: its files, read and checked, and the objects that tasks place."""

import json
import re
from pathlib import Path

import numpy as np

from .common import MEMBER, OBJECT_NAME, ROOT, numbers

# The free objects a task can place, one file each. Objects a task omits wait out of the scene.
CATALOG = ROOT / "assets/objects"
# What a colliding primitive of an object's base may declare it is for: where a hand takes the object, and the
# striking head of a tool. The teachers read these instead of guessing them from the collision shapes.
AFFORDANCES = ("handle", "head")
# The most cells of a seam. Each adds three constraint rows to the scene while it holds.
SEAM_CELLS = 64
USD_LAYER = re.compile(r"\.usd[ac]?$")
USD_PRIM = re.compile(r"(/[A-Za-z_][A-Za-z0-9_]*)+")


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
