"""Compares what each object of a library draws with what it collides with.

An object is drawn by one set of geoms and collides by another, and nothing in a build ties the two together. Where a
drawn surface stands outside the collision shape another object sinks into the picture, and where the collision shape
stands beyond what is drawn an object rests on nothing visible. This reads the built parts of object libraries and
prints one JSON document with both gaps for each object.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from physics_sidecar import read_parts

# The radius of the sphere that stands for a point when MuJoCo measures its distance to a geom.
PROBE = 0.001
# How far outside a collision geom a point of its surface is moved to learn whether it lies on the outside of the
# whole shape: the faces at which two convex pieces meet do not.
OUTWARD = 0.001
# An object is reported when more than this share of a surface stands further than the tolerance from the other.
SHARE = 0.05
# Points are spread by area, so that a share is a share of surface whatever the geoms are cut into. The drawn surface
# is sampled this closely, since a point's distance to it is the distance to its nearest sample, and the two
# comparisons take about this many points each.
SPACING = 0.0006
PROBES = 8000
KINDS = {int(value): name for name, value in mujoco.mjtGeom.__members__.items()}


def on_triangles(rng, a, b, c, count):
    """Points spread evenly over triangles, and the triangle each lies on."""
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    pick = rng.choice(len(area), count, p=area / area.sum())
    u, w = rng.random(count), rng.random(count)
    flip = u + w > 1
    u[flip], w[flip] = 1 - u[flip], 1 - w[flip]
    return a[pick] + u[:, None] * (b[pick] - a[pick]) + w[:, None] * (c[pick] - a[pick]), pick


def area(model, g, hull=False):
    """The area of a geom's surface, or of the convex hull a mesh collides as."""
    kind, size = KINDS[int(model.geom_type[g])], model.geom_size[g]
    if kind == "mjGEOM_MESH":
        mesh = model.geom_dataid[g]
        vertices = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
        if hull:
            return float(ConvexHull(vertices).area)
        faces = model.mesh_face[model.mesh_faceadr[mesh] : model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]]
        a, b, c = (vertices[faces[:, i]] for i in range(3))
        return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)
    if kind == "mjGEOM_SPHERE":
        return float(4 * np.pi * size[0] ** 2)
    if kind == "mjGEOM_ELLIPSOID":
        a, b, c = size**1.6
        return float(4 * np.pi * ((a * b + a * c + b * c) / 3) ** (1 / 1.6))
    if kind == "mjGEOM_BOX":
        return float(8 * (size[0] * size[1] + size[1] * size[2] + size[0] * size[2]))
    if kind in ("mjGEOM_CYLINDER", "mjGEOM_CAPSULE"):
        return float(4 * np.pi * size[0] * size[1] + (2 if kind == "mjGEOM_CYLINDER" else 4) * np.pi * size[0] ** 2)
    raise ValueError(f"An object geom of type {kind} is not compared")


def shares(areas, total, least):
    """How many of about total points each of some surfaces takes for its area, and no fewer than least."""
    whole = sum(areas) or 1.0
    return [max(least, round(total * a / whole)) for a in areas]


def surface(model, g, count, rng, hull=False):
    """Points spread evenly over a geom's surface, with the outward normal at each, in the geom's frame. A mesh
    collides as its convex hull, which `hull` asks for. The normals of a drawn mesh are not used and are zero."""
    kind, size = KINDS[int(model.geom_type[g])], model.geom_size[g]
    if kind == "mjGEOM_MESH":
        mesh = model.geom_dataid[g]
        vertices = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
        if not hull:
            faces = model.mesh_face[model.mesh_faceadr[mesh] : model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]]
            points, _ = on_triangles(rng, *(vertices[faces[:, i]] for i in range(3)), count)
            return points, np.zeros_like(points)
        shell = ConvexHull(vertices)
        points, pick = on_triangles(rng, *(vertices[shell.simplices[:, i]] for i in range(3)), count)
        return points, shell.equations[pick, :3]
    toward = rng.normal(size=(count, 3))
    toward /= np.linalg.norm(toward, axis=1)[:, None]
    if kind == "mjGEOM_SPHERE":
        return toward * size[0], toward
    if kind == "mjGEOM_ELLIPSOID":
        # Not even over the surface, which a comparison of shapes does not need.
        normal = toward / size
        return toward * size, normal / np.linalg.norm(normal, axis=1)[:, None]
    if kind == "mjGEOM_BOX":
        points = (rng.random((count, 3)) * 2 - 1) * size
        faces = np.array([size[1] * size[2], size[0] * size[2], size[0] * size[1]])
        axis = rng.choice(3, count, p=faces / faces.sum())
        sign = np.where(rng.random(count) < 0.5, -1.0, 1.0)
        points[np.arange(count), axis] = sign * size[axis]
        normal = np.zeros((count, 3))
        normal[np.arange(count), axis] = sign
        return points, normal
    if kind in ("mjGEOM_CYLINDER", "mjGEOM_CAPSULE"):
        radius, half = size[0], size[1]
        side = 4 * np.pi * radius * half
        ends = 2 * np.pi * radius**2 * (1 if kind == "mjGEOM_CYLINDER" else 2)
        angle = rng.random(count) * 2 * np.pi
        around = np.stack([np.cos(angle), np.sin(angle), np.zeros(count)], axis=1)
        points = radius * around + [0, 0, 1] * ((rng.random(count) * 2 - 1) * half)[:, None]
        normal = around
        end = rng.random(count) >= side / (side + ends)
        sign = np.where(rng.random(count) < 0.5, -1.0, 1.0)
        if kind == "mjGEOM_CYLINDER":
            cap = around * (radius * np.sqrt(rng.random(count)))[:, None] + [0, 0, 1] * (sign * half)[:, None]
            cap_normal = np.outer(sign, [0, 0, 1])
        else:
            sign = np.where(toward[:, 2] < 0, -1.0, 1.0)
            cap = toward * radius + [0, 0, 1] * (sign * half)[:, None]
            cap_normal = toward
        return np.where(end[:, None], cap, points), np.where(end[:, None], cap_normal, normal)
    raise ValueError(f"An object geom of type {kind} is not compared")


def compare(root, name, tolerance=0.002):
    """The gaps between what the object `name` draws and what it collides with. `root` holds the library's parts as
    files. Positions are in the object's frame, with its moving parts at joint zero."""
    rng = np.random.default_rng(0)
    document = (
        '<mujoco><compiler angle="radian" meshdir="meshes" texturedir="meshes"/>'
        f'<include file="objects/{name}.xml"/><worldbody><body name="probe__" mocap="true">'
        f'<geom name="probe__" type="sphere" size="{PROBE}" contype="0" conaffinity="0"/></body></worldbody></mujoco>'
    )
    path = Path(root) / "check_objects.xml"
    path.write_text(document)
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    probe, body = model.geom("probe__").id, model.body(name).id
    own = [g for g in range(model.ngeom) if g != probe and model.body_rootid[model.geom_bodyid[g]] == body]
    solid = [g for g in own if model.geom_contype[g] != 0]
    drawn = [g for g in own if model.geom_rgba[g][3] > 0]
    origin, frame = data.xpos[body].copy(), data.xmat[body].reshape(3, 3).copy()

    def placed(g, points, normals):
        turn = data.geom_xmat[g].reshape(3, 3)
        return data.geom_xpos[g] + points @ turn.T, normals @ turn.T

    def local(point):
        return [round(float(v), 4) for v in (point - origin) @ frame]

    def bounds(points):
        inside = (points - origin) @ frame
        return [[round(float(v), 4) for v in inside.min(0)], [round(float(v), 4) for v in inside.max(0)]]

    result = {"name": name, "findings": []}
    if not drawn:
        return {**result, "findings": ["nothing_drawn"]}
    drawn_areas = [area(model, g) for g in drawn]
    dense = min(3_000_000, sum(drawn_areas) / SPACING**2)
    sampled = {
        g: placed(g, *surface(model, g, count, rng))[0] for g, count in zip(drawn, shares(drawn_areas, dense, 2000))
    }
    cloud = np.concatenate(list(sampled.values()))
    # The catalog gives the bounds of the collision shape. These are of the drawn surface, from its sampled points.
    result["drawnBoundsM"] = bounds(cloud)
    if not solid:
        # A marker collides with nothing, so what ends on it is drawn inside whatever rises above its sheet.
        low, high = result["drawnBoundsM"]
        result.update(marker=True, heightM=round(high[2] - low[2], 4))
        if result["heightM"] > tolerance:
            result["findings"].append("marker_stands_up")
        return result
    hidden = [g for g in solid if model.geom_rgba[g][3] == 0]
    outside = {
        g: placed(g, *surface(model, g, count, rng, hull=True))
        for g, count in zip(hidden, shares([area(model, g, True) for g in hidden], PROBES, 12))
    }
    centers = np.array([data.geom_xpos[g] for g in solid])
    reach = np.array([model.geom_rbound[g] for g in solid])
    segment = np.zeros(6)

    def signed(point):
        """The distance from a point to the collision shape, negative inside one of its geoms."""
        least = np.linalg.norm(centers - point, axis=1) - reach
        nearest = 1.0
        data.geom_xpos[probe] = point
        for k in np.argsort(least):
            if least[k] > nearest:
                break
            nearest = min(nearest, mujoco.mj_geomDistance(model, data, probe, solid[k], 1.0, segment) + PROBE)
        return nearest

    def gap(distances, points):
        """The largest distance and where it is, the distance that 95% of the surface stays within, and the share of
        the surface beyond the tolerance."""
        if not len(distances):
            return {"maxM": 0, "p95M": 0, "share": 0}
        worst = int(np.argmax(distances))
        found = {
            "maxM": round(float(max(distances[worst], 0)), 4),
            "p95M": round(float(max(np.percentile(distances, 95), 0)), 4),
            "share": round(float(np.mean(distances > tolerance)), 3),
        }
        return {**found, "atM": local(points[worst])} if found["maxM"] > tolerance else found

    # Drawn outside solid: how far points of the drawn surface stand outside the collision shape. A geom that is
    # drawn and collides is its own collision shape.
    apart = [g for g in drawn if model.geom_contype[g] == 0]
    counts = shares([area(model, g) for g in apart], PROBES, 40)
    points = (
        np.concatenate([sampled[g][:: max(1, len(sampled[g]) // count)] for g, count in zip(apart, counts)])
        if apart
        else np.zeros((0, 3))
    )
    result["drawnOutsideSolid"] = gap(np.array([signed(p) for p in points]), points)
    # Solid outside drawn: points on the outside of the collision shape, and how far each is from any drawn surface.
    # Where that surface is itself outside the collision shape the gap is the one above.
    tree = cKDTree(cloud)
    kept, distances = [], []
    for g in hidden:
        points, normals = outside[g]
        far, nearest = tree.query(points)
        for point, normal, distance, at in zip(points, normals, far, nearest):
            if signed(point + OUTWARD * normal) < OUTWARD / 2:
                continue
            kept.append(point)
            distances.append(distance if distance <= tolerance or signed(cloud[at]) <= 0 else 0.0)
    result["solidOutsideDrawn"] = gap(np.array(distances), np.array(kept))
    for key, finding in (("drawnOutsideSolid", "drawn_outside_solid"), ("solidOutsideDrawn", "solid_outside_drawn")):
        if result[key]["share"] > SHARE:
            result["findings"].append(finding)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parts",
        action="append",
        required=True,
        type=Path,
        help="a library's objects directory or legacy parts.bin",
    )
    parser.add_argument("--tolerance", type=float, default=0.002)
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    if not 0 < args.tolerance < 1:
        raise SystemExit("Give a tolerance in meters between 0 and 1")
    requested = set(args.names)
    found = {}
    with tempfile.TemporaryDirectory() as directory:
        for index, source in enumerate(args.parts):
            root = Path(directory) / str(index)
            if source.is_dir():
                bins = sorted(source.glob("*.bin"))
                for bin_file in bins:
                    if requested and bin_file.stem not in requested:
                        continue
                    for path, content in read_parts(bin_file.read_bytes(), "library").items():
                        (root / path).parent.mkdir(parents=True, exist_ok=True)
                        (root / path).write_bytes(content)
                    found[bin_file.stem] = root
            else:
                for path, content in read_parts(source.read_bytes(), "library").items():
                    (root / path).parent.mkdir(parents=True, exist_ok=True)
                    (root / path).write_bytes(content)
                for document in sorted((root / "objects").glob("*.xml")):
                    found[document.stem] = root
        unknown = [name for name in args.names if name not in found]
        if unknown:
            raise SystemExit(f"Unknown object {unknown[0]}")
        objects = [compare(found[name], name, args.tolerance) for name in args.names or sorted(found)]
    json.dump({"toleranceM": args.tolerance, "share": SHARE, "objects": objects}, sys.stdout)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
