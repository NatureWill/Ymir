"""Mesh and texture files: readers and writers, simplification and convex hulls."""

import json
import struct
import tempfile
import zlib
from pathlib import Path

import fast_simplification
import mujoco
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from .oss import fetch

GLB_COMPONENTS = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# A drawn mesh's base colour texture is halved until no side exceeds this many pixels, or this many pixels per meter
# of the mesh's largest extent, whichever is fewer.
TEXTURE_PIXELS = 1024
TEXTURE_PIXELS_PER_M = 8000
STL_FACE = np.dtype(
    [("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]
)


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
