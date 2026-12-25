"""Builds what is drawn of the robot beyond the visuals of its description: `assets/hardware/rokae-wuji-drawn.npz`.

The station's hands wear a knitted glove with a metal plate and a screw on the back of each fingertip, and link 6 of
each arm ends in an anodized cap. The robot description has none of them, so this script models them on the description:

1. It puts the 21 moving links of a hand and its 21 covers into a bind pose in wrist coordinates and checks them against
   the collision geometry of the model.
2. It closes a signed distance field around them: the palm with the web between thumb and index finger and a cuff that
   stays clear of the wrist camera's bracket, the thumb, and each finger on its own, so that no two fingers join.
3. It takes the surface of that field as one watertight mesh of about 14,000 triangles, weights every vertex to at most
   four links for dual-quaternion skinning, lays knit coordinates around the palm and each finger, and fits a plate and a
   screw to the back of each fingertip.
4. It adds the disc that caps link 6.

The file states skins, parts and the pose they are bound at, as `prepare_workcell.read_drawn` reads them, all in the
frames of the links. The workcell build takes the file as it is: run this script again when the hand's description
changes. It compiles the robot from the archive as the workcell build does, so it needs no prepared workcell, and it
takes two packages beyond the build's:

    uv run --locked --with scikit-image==0.26.0 --with trimesh==5.2.2 python scripts/build_drawn_parts.py
"""
from __future__ import annotations

import argparse
import json
import posixpath
import struct
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import fast_simplification
import mujoco
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

import prepare_workcell

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_URDF_ZIP = ROOT / "assets/hardware" / prepare_workcell.read_workcell()["archive"]
DEFAULT_OUT = ROOT / "assets/hardware/rokae-wuji-drawn.npz"

PITCH = 0.001  # 1.0 mm voxel pitch
PAD = 0.020    # 20 mm voxel padding

BONE_SUFFIXES = [
    "wrist",
    "thumb_proximal", "thumb_proximal_abd", "thumb_middle", "thumb_distal",
    "index_finger_proximal", "index_finger_proximal_abd", "index_finger_middle", "index_finger_distal",
    "middle_finger_proximal", "middle_finger_proximal_abd", "middle_finger_middle", "middle_finger_distal",
    "ring_finger_proximal", "ring_finger_proximal_abd", "ring_finger_middle", "ring_finger_distal",
    "pinky_proximal", "pinky_proximal_abd", "pinky_middle", "pinky_distal",
]

BONE_COVERS = {
    "wrist": [
        "thenar_cover", "hypothenar_cover", "midpalm_cover", "adductor_pollicis_cover",
        "palm_index_cover", "palm_middle_cover", "palm_ring_cover",
    ],
    "thumb_proximal": ["thumb_palm_cover"],
    "thumb_middle": ["thumb_middle_cover"],
    "thumb_distal": ["thumb_tip_sensor_frame"],
    "index_finger_proximal": ["index_palm_cover"],
    "index_finger_proximal_abd": ["index_finger_proximal_abd_cover"],
    "index_finger_middle": ["index_finger_middle_cover"],
    "index_finger_distal": ["index_finger_tip_sensor_frame"],
    "middle_finger_proximal": ["middle_palm_cover"],
    "middle_finger_proximal_abd": ["middle_finger_proximal_abd_cover"],
    "middle_finger_middle": ["middle_finger_middle_cover"],
    "middle_finger_distal": ["middle_finger_tip_sensor_frame"],
    "ring_finger_proximal": ["ring_palm_cover"],
    "ring_finger_proximal_abd": ["ring_finger_proximal_abd_cover"],
    "ring_finger_middle": ["ring_finger_middle_cover"],
    "ring_finger_distal": ["ring_finger_tip_sensor_frame"],
    "pinky_proximal": ["pinky_proximal_cover"],
    "pinky_proximal_abd": ["pinky_proximal_abd_cover"],
    "pinky_middle": ["pinky_middle_cover"],
    "pinky_distal": ["pinky_tip_sensor_frame"],
}

FINGER_CHAINS = [
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16],
    [17, 18, 19, 20],
]
DISTAL_BONES = [4, 8, 12, 16, 20]
DISTAL_LABELS = ["thumb", "index", "middle", "ring", "pinky"]
# The axes each fingertip's plate is laid along, in the frame of the distal link: toward the tip, and out of the back of
# the finger. One row per label above. They are the principal axes of the link's simplified mesh as an x86-64 build of
# rokae-wuji@1 gave them, stated here because simplifying the mesh a little differently turns them by up to 11 degrees.
PLATE_AXES = {
    "left": [
        ((-0.011752, 0.172561, -0.984929), (-0.071993, 0.982294, 0.172959)),
        ((-0.033816, 0.213019, -0.976463), (-0.069635, 0.974145, 0.214925)),
        ((-0.033816, 0.213019, -0.976463), (-0.069635, 0.974145, 0.214925)),
        ((-0.033816, 0.213019, -0.976463), (-0.069635, 0.974145, 0.214925)),
        ((-0.033817, 0.238065, -0.970660), (-0.069635, 0.968294, 0.239910)),
    ],
    "right": [
        ((0.015761, -0.137013, -0.990444), (-0.015177, -0.990486, 0.136778)),
        ((0.113418, -0.160884, -0.980435), (0.111693, -0.978483, 0.173484)),
        ((0.113418, -0.160884, -0.980435), (0.111693, -0.978483, 0.173484)),
        ((0.113418, -0.160884, -0.980435), (0.111693, -0.978483, 0.173484)),
        ((0.113418, -0.186049, -0.975972), (0.111693, -0.973696, 0.198595)),
    ],
}
# The joint angles the gloves are modelled at [deg], for each hand's prefix. Every other joint is at zero.
BIND_POSE_DEG = {
    "thumb_cmc_flex": 16.0,
    "thumb_cmc_abd": -10.0,
    "thumb_mcp": 8.0,
    "thumb_ip": 4.0,
    "index_finger_mcp_abd": -8.5,
    "middle_finger_mcp_abd": -2.0,
    "ring_finger_mcp_abd": 4.5,
    "pinky_mcp_abd": 12.0,
}
# The cap that closes link 6 of each arm, a disc on the link's x axis in the link's frame [m].
LINK6 = {"left": "armL_l6", "right": "armR_l6"}
CAP_CENTER_X_M, CAP_RADIUS_M, CAP_HALF_THICKNESS_M = 0.0559, 0.0186, 0.0009


def _rpy_to_mat(rpy) -> np.ndarray:
    r, p, y = rpy
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=np.float64)


def _parse_origin(el) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    if el is not None:
        if "xyz" in el.attrib:
            T[:3, 3] = [float(x) for x in el.attrib["xyz"].split()]
        if "rpy" in el.attrib:
            T[:3, :3] = _rpy_to_mat([float(x) for x in el.attrib["rpy"].split()])
    return T


def _read_stl_tris(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    n = struct.unpack("<I", data[80:84])[0]
    arr = np.frombuffer(data, dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]), count=n, offset=84)
    verts = arr["v"].reshape(-1, 3).astype(np.float64)
    faces = np.arange(len(verts), dtype=np.int32).reshape(-1, 3)
    return verts, faces


def _read_obj_tris(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    verts, faces = [], []
    for line in data.decode("utf-8").splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:]]
            for k in range(1, len(idx) - 1):
                faces.append([idx[0], idx[k], idx[k + 1]])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def _read_mesh_tris(filename: str, data: bytes) -> tuple[np.ndarray, np.ndarray]:
    if filename.lower().endswith(".obj"):
        return _read_obj_tris(data)
    return _read_stl_tris(data)


def _geom_T(d, gid: int) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = d.geom_xmat[gid].reshape(3, 3)
    T[:3, 3] = d.geom_xpos[gid]
    return T


def _body_T(d, bid: int) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = d.xmat[bid].reshape(3, 3)
    T[:3, 3] = d.xpos[bid]
    return T


def _smin(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def _smax(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    return -_smin(-a, -b, k)


def _capsule_sdf(X, Y, Z, p0: np.ndarray, p1: np.ndarray, r0: float, r1: float) -> np.ndarray:
    ab = p1 - p0
    ab_len2 = float(np.dot(ab, ab))
    t = ((X - p0[0]) * ab[0] + (Y - p0[1]) * ab[1] + (Z - p0[2]) * ab[2]) / max(ab_len2, 1e-12)
    t = np.clip(t, 0.0, 1.0)
    cx = p0[0] + t * ab[0]
    cy = p0[1] + t * ab[1]
    cz = p0[2] + t * ab[2]
    r = r0 + t * (r1 - r0)
    return np.sqrt((X - cx) ** 2 + (Y - cy) ** 2 + (Z - cz) ** 2) - r


def _rasterize_mesh_to_grid(verts: np.ndarray, faces: np.ndarray, origin: np.ndarray, shape: tuple[int, int, int], pitch: float) -> np.ndarray:
    occ = np.zeros(shape, dtype=bool)
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    e1, e2 = v1 - v0, v2 - v0
    lmax = np.maximum(np.maximum(np.linalg.norm(e1, axis=1), np.linalg.norm(e2, axis=1)), np.linalg.norm(v2 - v1, axis=1)) / pitch
    steps = np.clip(np.ceil(lmax * 1.8).astype(np.int32), 1, 24)
    for n in np.unique(steps):
        sel = steps == n
        tv0, te1, te2 = v0[sel], e1[sel], e2[sel]
        us, vs = [], []
        for i in range(n + 1):
            for j in range(n + 1 - i):
                us.append(i / n)
                vs.append(j / n)
        u = np.array(us, dtype=np.float32)[:, None, None]
        v = np.array(vs, dtype=np.float32)[:, None, None]
        pts = (tv0[None, :, :] + u * te1[None, :, :] + v * te2[None, :, :]).reshape(-1, 3)
        idx = np.rint((pts - origin) / pitch).astype(np.int32)
        valid = (
            (idx[:, 0] >= 0) & (idx[:, 0] < shape[0]) &
            (idx[:, 1] >= 0) & (idx[:, 1] < shape[1]) &
            (idx[:, 2] >= 0) & (idx[:, 2] < shape[2])
        )
        idx = idx[valid]
        occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    return occ


def _fill_solid_sdf(occ: np.ndarray, pitch: float) -> np.ndarray:
    struct3 = ndimage.generate_binary_structure(3, 1)
    filled = ndimage.binary_fill_holes(ndimage.binary_closing(occ, structure=struct3, iterations=1))
    d_out = ndimage.distance_transform_edt(~filled).astype(np.float32) * pitch
    d_in = ndimage.distance_transform_edt(filled).astype(np.float32) * pitch
    return d_out - d_in


def _sdf_morph_close(sdf: np.ndarray, radius: float, pitch: float) -> np.ndarray:
    dilated = ndimage.binary_fill_holes(sdf <= radius)
    d_out = ndimage.distance_transform_edt(~dilated).astype(np.float32) * pitch
    d_in = ndimage.distance_transform_edt(dilated).astype(np.float32) * pitch
    return (d_out - d_in) + radius


def _taubin_smooth(verts: np.ndarray, faces: np.ndarray, iters: int = 26, lam: float = 0.50, mu: float = -0.53) -> np.ndarray:
    n = len(verts)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.vstack([edges, edges[:, ::-1]])
    keys = edges[:, 0].astype(np.int64) * n + edges[:, 1].astype(np.int64)
    _, uniq = np.unique(keys, return_index=True)
    edges = edges[uniq]
    src, dst = edges[:, 0], edges[:, 1]
    deg = np.maximum(np.bincount(src, minlength=n).astype(np.float64), 1.0)[:, None]
    v = verts.astype(np.float64).copy()
    for _ in range(iters):
        for factor in (lam, mu):
            acc = np.zeros_like(v)
            np.add.at(acc, src, v[dst])
            v = v + factor * (acc / deg - v)
    return v.astype(np.float32)


def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    fn = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    n = np.zeros_like(verts, dtype=np.float64)
    for k in range(3):
        np.add.at(n, faces[:, k], fn)
    return (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def _sample_surface_points(verts: np.ndarray, faces: np.ndarray, n_samples: int) -> np.ndarray:
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total = float(areas.sum())
    if total < 1e-12:
        return verts[:min(len(verts), n_samples)]
    rng = np.random.default_rng(12345)
    fidx = rng.choice(len(faces), size=n_samples, p=areas / total)
    r1 = np.sqrt(rng.random(n_samples, dtype=np.float32))[:, None]
    r2 = rng.random(n_samples, dtype=np.float32)[:, None]
    return ((1.0 - r1) * v0[fidx] + (r1 * (1.0 - r2)) * v1[fidx] + (r1 * r2) * v2[fidx]).astype(np.float32)


def _compile_robot(urdf_zip: Path):
    """The archive's robot as the workcell build compiles it, without what this script makes."""
    height = prepare_workcell.read_workcell()["stations"]["nominal"]["mountHeightM"]
    with tempfile.TemporaryDirectory() as directory, zipfile.ZipFile(urdf_zip) as archive:
        archive.extractall(directory)
        urdf = next(n for n in archive.namelist() if n.endswith("/n001_fixed.urdf"))
        # The build compares resolved paths, and the temporary directory may lie behind a link.
        assembly = (Path(directory) / urdf).resolve().parent
        _, robot, assets, _, _ = prepare_workcell.robot_mjcf(assembly, height)
    return mujoco.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"), {f"meshes/{n}": v for n, v in assets.items()})


def _extract_bind_mold(m, urdf_zip: Path) -> dict[str, dict]:
    d = mujoco.MjData(m)
    q_bind = np.zeros(m.nq, dtype=np.float64)
    for pfx in ("l_", "r_"):
        for jn, deg in BIND_POSE_DEG.items():
            ji = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, pfx + jn)
            q_bind[m.jnt_qposadr[ji]] = np.radians(deg)

    molds: dict[str, dict] = {}
    with zipfile.ZipFile(urdf_zip) as zf:
        urdf_member = next(n for n in zf.namelist() if n.endswith("/n001_fixed.urdf"))
        urdf_dir = posixpath.dirname(urdf_member)
        urdf_root = ET.fromstring(zf.read(urdf_member))
        urdf_links = {lk.attrib["name"]: lk for lk in urdf_root.findall("link")}
        cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        def get_urdf_visual(link_name: str):
            if link_name not in cache:
                lk = urdf_links[link_name]
                v = next(el for el in lk.findall("visual") if el.find(".//mesh") is not None)
                mel = v.find(".//mesh")
                sc = np.array([float(x) for x in mel.attrib.get("scale", "1 1 1").split()], dtype=np.float64)
                vT = _parse_origin(v.find("origin"))
                fn = posixpath.normpath(posixpath.join(urdf_dir, mel.attrib["filename"]))
                verts, faces = _read_mesh_tris(fn, zf.read(fn))
                cache[link_name] = (verts * sc, faces, vT)
            return cache[link_name]

        for side, pfx, bracket_link in [
            ("left", "l_", "left_step_part_01"),
            ("right", "r_", "right_step_part_02"),
        ]:
            d.qpos[:] = q_bind
            mujoco.mj_forward(m, d)
            bid_w = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{pfx}wrist")
            Tw_inv = np.linalg.inv(_body_T(d, bid_w))

            bid_br = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bracket_link)
            br_v, _, br_vT = get_urdf_visual(bracket_link)
            M_br = Tw_inv @ _body_T(d, bid_br) @ br_vT
            br_w = br_v @ M_br[:3, :3].T + M_br[:3, 3]

            # Sanity-check exact alignment against MuJoCo collision mesh for thenar_cover.
            bid_th = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{pfx}thenar_cover")
            th_v, _, th_vT = get_urdf_visual(f"{pfx}thenar_cover")
            M_th = Tw_inv @ _body_T(d, bid_th) @ th_vT
            th_u = (th_v @ M_th[:3, :3].T + M_th[:3, 3]) * 1000.0
            gid_thc = next(
                g
                for g in range(m.ngeom)
                if m.geom_bodyid[g] == bid_th and m.geom_group[g] == 3 and (m.geom_contype[g] & prepare_workcell.ROBOT_CONTACT)
            )
            mid_thc = m.geom_dataid[gid_thc]
            cv = m.mesh_vert[m.mesh_vertadr[mid_thc] : m.mesh_vertadr[mid_thc] + m.mesh_vertnum[mid_thc]]
            Mc = Tw_inv @ _geom_T(d, gid_thc)
            th_c = (cv @ Mc[:3, :3].T + Mc[:3, 3]) * 1000.0
            err_mm = max(np.abs(th_u.min(0) - th_c.min(0)).max(), np.abs(th_u.max(0) - th_c.max(0)).max())
            if err_mm >= 0.5:
                raise RuntimeError(f"URDF vs MuJoCo collision mismatch on {pfx}thenar_cover: {err_mm:.3f} mm")

            shape_names, T_link_bind = [], []
            bone_verts, bone_faces = [], []
            for suf in BONE_SUFFIXES:
                bname = f"{pfx}{suf}"
                bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
                sname = next(
                    (
                        m.geom(g).name
                        for g in range(m.ngeom)
                        if m.geom_bodyid[g] == bid and m.geom_group[g] != 3 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                    ),
                    None,
                )
                if sname is None:
                    raise RuntimeError(f"Missing shape geom on {bname} in the model")
                shape_names.append(sname)
                T_link_bind.append(Tw_inv @ _body_T(d, bid))

                link_list = [bname] + [f"{pfx}{c}" for c in BONE_COVERS.get(suf, [])]
                v_list, f_list, v_off = [], [], 0
                for lname in link_list:
                    l_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, lname)
                    vv, ff, vT = get_urdf_visual(lname)
                    M = Tw_inv @ _body_T(d, l_bid) @ vT
                    vv_w = vv @ M[:3, :3].T + M[:3, 3]
                    v_list.append(vv_w)
                    f_list.append(ff + v_off)
                    v_off += len(vv_w)
                bone_verts.append(np.vstack(v_list).astype(np.float32))
                bone_faces.append(np.vstack(f_list).astype(np.int32))

            molds[side] = {
                "shape_names": np.array(shape_names),
                "T_link_bind": np.array(T_link_bind, dtype=np.float64),
                "all_verts": np.vstack(bone_verts),
                "all_faces": np.vstack(bone_faces),
                "v_offs": np.cumsum([0] + [len(x) for x in bone_verts]),
                "f_offs": np.cumsum([0] + [len(x) for x in bone_faces]),
                "bracket_z_range_m": np.array([br_w[:, 2].min(), br_w[:, 2].max()], dtype=np.float64),
                # Every drawn geom of the hand lies under the glove.
                "covers": np.array(
                    [
                        m.geom(i).name
                        for i in range(m.ngeom)
                        if m.geom(i).name.startswith(pfx) and m.geom_group[i] != 3 and m.geom_rgba[i][3] > 0
                    ]
                ),
                "link6": _link6_cap(m, LINK6[side]),
            }
    return molds


def _welded_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals, with the vertices that share a position sharing a normal: the knit coordinates
    split vertices along each seam, and the surface is smooth across it."""
    _, welded = np.unique(np.round(verts.astype(np.float64) * 1e7).astype(np.int64), axis=0, return_inverse=True)
    welded = welded.reshape(-1)
    fn = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]]).astype(np.float64)
    n = np.zeros((int(welded.max()) + 1, 3), dtype=np.float64)
    for k in range(3):
        np.add.at(n, welded[faces[:, k]], fn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return n[welded].astype(np.float32)


def _link6_cap(m, body: str, segments: int = 64):
    """The cap's disc in the link's frame: the link's drawn geom, vertices, normals and triangles. The flat faces and
    the rim have vertices of their own, so the edge between them stays sharp."""
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
    geom = next(
        (
            m.geom(g).name
            for g in range(m.ngeom)
            if m.geom_bodyid[g] == bid and m.geom_group[g] != 3 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
        ),
        None,
    )
    if bid < 0 or geom is None:
        raise RuntimeError(f"Missing the drawn geom of {body}")
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    ring = np.stack([np.zeros(segments), np.cos(angles), np.sin(angles)], axis=1)
    verts, normals, faces = [], [], []
    for sign in (1.0, -1.0):
        first = len(verts)
        x = CAP_CENTER_X_M + sign * CAP_HALF_THICKNESS_M
        verts += [[x, 0.0, 0.0], *(ring * CAP_RADIUS_M + [x, 0.0, 0.0]).tolist()]
        normals += [[sign, 0.0, 0.0]] * (segments + 1)
        for i in range(segments):
            a, b = first + 1 + i, first + 1 + (i + 1) % segments
            faces.append([first, a, b] if sign > 0 else [first, b, a])
    first = len(verts)
    for sign in (1.0, -1.0):
        verts += (ring * CAP_RADIUS_M + [CAP_CENTER_X_M + sign * CAP_HALF_THICKNESS_M, 0.0, 0.0]).tolist()
        normals += ring.tolist()
    for i in range(segments):
        j = (i + 1) % segments
        faces += [[first + i, first + segments + i, first + segments + j], [first + i, first + segments + j, first + j]]
    return geom, np.array(verts, dtype=np.float32), np.array(normals, dtype=np.float32), np.array(faces, dtype=np.int32)


def _compute_dqs_weights(verts, faces, all_v, all_f, v_offs, f_offs, palmar_sign: float):
    V, n_bones = len(verts), 21
    d_bone = np.empty((V, n_bones), dtype=np.float32)

    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.vstack([edges, edges[:, ::-1]])
    keys = edges[:, 0].astype(np.int64) * V + edges[:, 1].astype(np.int64)
    _, uniq = np.unique(keys, return_index=True)
    edges = edges[uniq]
    src, dst = edges[:, 0], edges[:, 1]
    deg = np.maximum(np.bincount(src, minlength=V).astype(np.float64), 1.0)[:, None]

    for b in range(n_bones):
        bv = all_v[v_offs[b]:v_offs[b + 1]]
        bf = all_f[f_offs[b]:f_offs[b + 1]]
        ns = 24000 if b == 0 else (12000 if b in (1, 2, 3, 4) else 9000)
        d, _ = cKDTree(_sample_surface_points(bv, bf, ns)).query(verts, k=1)
        d_bone[:, b] = d.astype(np.float32)

    d_palm = d_bone[:, 0]
    d_thumb = d_bone[:, [1, 2, 3, 4]].min(axis=1)
    d_idx = d_bone[:, [5, 6, 7, 8]].min(axis=1)
    d_mid = d_bone[:, [9, 10, 11, 12]].min(axis=1)
    d_rng = d_bone[:, [13, 14, 15, 16]].min(axis=1)
    d_pnk = d_bone[:, [17, 18, 19, 20]].min(axis=1)

    zone = np.argmin(np.stack([d_palm, d_thumb, d_idx, d_mid, d_rng, d_pnk], axis=1), axis=1)
    in_web = (
        (verts[:, 0] > 0.032) & (verts[:, 2] > -0.072) & (verts[:, 2] < -0.015) &
        (verts[:, 1] * palmar_sign > 0.004) & (d_thumb < d_idx + 0.010)
    )
    zone[in_web] = 1
    for _ in range(4):
        votes = np.zeros((V, 6), dtype=np.int32)
        np.add.at(votes, (src, zone[dst]), 1)
        votes[np.arange(V), zone] += 1
        zone = np.argmax(votes, axis=1)

    finger_dists = np.stack([d_idx, d_mid, d_rng, d_pnk], axis=1)
    f_order = np.argsort(finger_dists, axis=1)
    f_d1 = finger_dists[np.arange(V), f_order[:, 0]]
    f_d2 = finger_dists[np.arange(V), f_order[:, 1]]
    in_crotch = (f_d2 - f_d1 < 0.0075) & (f_d1 < 0.016) & (verts[:, 2] > -0.102)

    allowed = np.zeros((V, n_bones), dtype=bool)
    allowed[:, 0] = True
    m_palm = zone == 0
    allowed[m_palm, 1] = True
    allowed[m_palm, 2] = True
    for fi, fb in enumerate([5, 9, 13, 17]):
        allowed[m_palm & (d_bone[:, fb] < 0.016) & (f_order[:, 0] == fi), fb] = True
    for z_id, blist in [(1, [1, 2, 3, 4]), (2, [5, 6, 7, 8]), (3, [9, 10, 11, 12]), (4, [13, 14, 15, 16]), (5, [17, 18, 19, 20])]:
        mz = zone == z_id
        for b in blist:
            allowed[mz, b] = True
    if np.any(in_crotch):
        ci = np.nonzero(in_crotch)[0]
        allowed[ci, :] = False
        allowed[ci, 0] = True
        for k in range(2):
            fk = f_order[ci, k]
            allowed[ci, 5 + fk * 4] = True
            allowed[ci, 6 + fk * 4] = True

    sigmas = np.full(n_bones, 0.0078, dtype=np.float32)
    sigmas[0], sigmas[1], sigmas[2], sigmas[3], sigmas[4] = 0.0145, 0.0145, 0.0130, 0.0095, 0.0085
    for fb in [5, 9, 13, 17]:
        sigmas[fb] = 0.0105

    d_masked = np.where(allowed, d_bone, 1e6)
    d_min = d_masked.min(axis=1, keepdims=True)
    W = np.where(allowed, np.exp(-((d_masked - d_min) / sigmas[None, :]) ** 2), 0.0).astype(np.float64)
    if np.any(in_crotch):
        W[in_crotch, 0] *= 2.5

    cuff_t = np.clip((verts[:, 2] + 0.004) / 0.009, 0.0, 1.0)
    cm = cuff_t > 0.0
    if np.any(cm):
        ct = cuff_t[cm, None]
        Wn = W[cm] / np.maximum(W[cm].sum(axis=1, keepdims=True), 1e-12)
        Wc = np.zeros_like(Wn)
        Wc[:, 0] = 1.0
        W[cm] = (1.0 - ct) * Wn + ct * Wc
    W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-12)

    for _ in range(36):
        acc = np.zeros_like(W)
        np.add.at(acc, src, W[dst])
        alpha = np.where((zone == 0) | (zone == 1) | in_crotch, 0.48, 0.34)[:, None]
        W_new = np.where(allowed | in_crotch[:, None], (1.0 - alpha) * W + alpha * (acc / deg), 0.0)
        hc = verts[:, 2] > 0.005
        if np.any(hc):
            W_new[hc, :] = 0.0
            W_new[hc, 0] = 1.0
        W = W_new / np.maximum(W_new.sum(axis=1, keepdims=True), 1e-12)

    order = np.argsort(-W, axis=1)[:, :4]
    top_w = np.take_along_axis(W, order, axis=1)
    top_w /= np.maximum(top_w.sum(axis=1, keepdims=True), 1e-12)
    return order.astype(np.int32), top_w.astype(np.float32), zone.astype(np.int32)


def _compute_seamless_uvs(verts, faces, bone_idx, bone_w, zone, bone_pos, tile_m: float = 0.024):
    tube_params = {
        0: (np.array([0.0, float(verts[zone == 0, 1].mean()), 0.0]), np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]), 0.036)
    }
    for zid, (bs, be, rad) in {1: (1, 4, 0.0135), 2: (5, 8, 0.0105), 3: (9, 12, 0.0105), 4: (13, 16, 0.0105), 5: (17, 20, 0.0098)}.items():
        p0, p1 = bone_pos[bs].astype(np.float64), bone_pos[be].astype(np.float64)
        axis = (p1 - p0) / max(float(np.linalg.norm(p1 - p0)), 1e-12)
        ref = np.array([1.0, 0.0, 0.0]) if abs(float(np.dot(axis, [1.0, 0.0, 0.0]))) <= 0.85 else np.array([0.0, 0.0, -1.0])
        u_dir = ref - np.dot(ref, axis) * axis
        u_dir /= np.linalg.norm(u_dir)
        tube_params[zid] = (p0, axis, u_dir, rad)

    f_zones = zone[faces]
    dom_zone = np.where(f_zones[:, 0] == f_zones[:, 1], f_zones[:, 0], np.where(f_zones[:, 1] == f_zones[:, 2], f_zones[:, 1], f_zones[:, 0]))
    fv_uv = np.empty((len(faces), 3, 2), dtype=np.float64)
    for zid in range(6):
        sel = dom_zone == zid
        if not np.any(sel):
            continue
        p0, axis, u_dir, rad = tube_params[zid]
        v_dir = np.cross(axis, u_dir)
        rel = verts[faces[sel].ravel()].astype(np.float64) - p0[None, :]
        period = float(max(2, round((2.0 * np.pi * rad) / tile_m)))
        u = (np.arctan2(rel @ v_dir, rel @ u_dir) / (2.0 * np.pi)) * period
        v = (rel @ axis) / tile_m
        uv_sub = np.stack([u, v], axis=1).reshape(-1, 3, 2)
        u_tri = uv_sub[:, :, 0]
        u_max = u_tri.max(axis=1, keepdims=True)
        wrap = (u_max - u_tri.min(axis=1, keepdims=True)) > (0.5 * period)
        if np.any(wrap):
            uv_sub[:, :, 0] = np.where(wrap & (u_tri < (u_max - 0.5 * period)), u_tri + period, u_tri)
        fv_uv[sel] = uv_sub

    uv_q = np.rint(fv_uv * 1000.0).astype(np.int64)
    v_map: dict[tuple[int, int, int], int] = {}
    out_v, out_uv, out_bi, out_bw = [], [], [], []
    new_f = np.empty_like(faces)
    for fi in range(len(faces)):
        for cj in range(3):
            vi = int(faces[fi, cj])
            key = (vi, int(uv_q[fi, cj, 0]), int(uv_q[fi, cj, 1]))
            nvi = v_map.get(key)
            if nvi is None:
                nvi = len(out_v)
                v_map[key] = nvi
                out_v.append(verts[vi])
                out_uv.append(fv_uv[fi, cj])
                out_bi.append(bone_idx[vi])
                out_bw.append(bone_w[vi])
            new_f[fi, cj] = nvi
    return (
        np.asarray(out_v, dtype=np.float32),
        new_f.astype(np.int32),
        np.asarray(out_uv, dtype=np.float32),
        np.asarray(out_bi, dtype=np.int32),
        np.asarray(out_bw, dtype=np.float32),
    )


def _build_conformed_nail_plate(glove_v, glove_n, T_link, axes, is_thumb: bool):
    """A plate and its screw in the frame of the distal link, whose pose is T_link, laid along its `axes`, a row of
    PLATE_AXES."""
    p_curr = T_link[:3, 3]
    axis_f, dorsal = (T_link[:3, :3] @ np.array(axis) for axis in axes)
    axis_f /= np.linalg.norm(axis_f)
    dorsal = (dorsal - np.dot(dorsal, axis_f) * axis_f)
    dorsal /= np.linalg.norm(dorsal)
    side_u = np.cross(axis_f, dorsal)
    side_u /= np.linalg.norm(side_u)

    rel = glove_v.astype(np.float64) - p_curr[None, :]
    along = rel @ axis_f
    perp = np.linalg.norm(rel - along[:, None] * axis_f[None, :], axis=1)
    tip_mask = (along > -0.004) & (along < 0.036) & (perp < 0.018)
    tip_v, tip_n = glove_v[tip_mask].astype(np.float64), glove_n[tip_mask].astype(np.float64)
    max_along = float(along[tip_mask].max())

    if is_thumb:
        half_w, half_l, center_along = 0.0054, 0.0062, max_along - 0.0112
    else:
        half_w, half_l, center_along = 0.0044, 0.0054, max_along - 0.0100

    dors_v = tip_v[(tip_n @ dorsal) > 0.20]
    dors_h = (dors_v - p_curr) @ dorsal
    tree_2d = cKDTree(np.stack([(dors_v - p_curr) @ side_u, (dors_v - p_curr) @ axis_f], axis=1))

    def dorsal_height(u, l):
        dists, idxs = tree_2d.query(np.stack([u, l], axis=1), k=min(8, len(dors_v)))
        w = 1.0 / np.maximum(dists, 1e-4) ** 2
        return (w * dors_h[idxs]).sum(axis=1) / w.sum(axis=1)

    n_ang = 36
    angles = np.linspace(0.0, 2.0 * np.pi, n_ang, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    denom = (np.abs(ca / half_w) ** 4.5 + np.abs(sa / half_l) ** 4.5) ** (1.0 / 4.5)
    bu, bl = ca / denom, sa / denom

    r_fracs = np.array([0.0, 0.28, 0.55, 0.78, 0.93, 1.0])
    h_top = np.array([0.00075, 0.00075, 0.00072, 0.00066, 0.00048, 0.00010])
    h_bot = np.full_like(h_top, -0.00045)

    def make_dome(h_offs, flip: bool):
        pu, pl, ph_off = [0.0], [center_along], [h_offs[0]]
        for ri in range(1, len(r_fracs)):
            for ai in range(n_ang):
                pu.append(bu[ai] * r_fracs[ri])
                pl.append(center_along + bl[ai] * r_fracs[ri])
                ph_off.append(h_offs[ri])
        pu_a, pl_a = np.array(pu), np.array(pl)
        ph_a = dorsal_height(pu_a, pl_a) + np.array(ph_off)
        pts = p_curr[None, :] + pu_a[:, None] * side_u[None, :] + pl_a[:, None] * axis_f[None, :] + ph_a[:, None] * dorsal[None, :]
        tris = [[0, 1 + ai, 1 + (ai + 1) % n_ang] for ai in range(n_ang)]
        for ri in range(1, len(r_fracs) - 1):
            b0, b1 = 1 + (ri - 1) * n_ang, 1 + ri * n_ang
            for ai in range(n_ang):
                an = (ai + 1) % n_ang
                tris.append([b0 + ai, b1 + ai, b1 + an])
                tris.append([b0 + ai, b1 + an, b0 + an])
        arr = np.asarray(tris, dtype=np.int32)
        return pts, (arr[:, [0, 2, 1]] if flip else arr)

    top_v, top_f = make_dome(h_top, False)
    tn0 = np.cross(top_v[top_f[0, 1]] - top_v[top_f[0, 0]], top_v[top_f[0, 2]] - top_v[top_f[0, 0]])
    need_flip = float(np.dot(tn0, dorsal)) < 0.0
    if need_flip:
        top_f = top_f[:, [0, 2, 1]]
    bot_v, bot_f = make_dome(h_bot, not need_flip)

    n_top = len(top_v)
    t_ring = 1 + (len(r_fracs) - 2) * n_ang
    b_ring = n_top + t_ring
    rim = []
    for ai in range(n_ang):
        an = (ai + 1) % n_ang
        if not need_flip:
            rim.extend([[t_ring + ai, b_ring + ai, b_ring + an], [t_ring + ai, b_ring + an, t_ring + an]])
        else:
            rim.extend([[t_ring + ai, b_ring + an, b_ring + ai], [t_ring + ai, t_ring + an, b_ring + an]])
    plate_v = np.vstack([top_v, bot_v])
    plate_f = np.vstack([top_f, bot_f + n_top, np.asarray(rim, dtype=np.int32)])

    sc_l, sc_r, n_sc = center_along - half_l * 0.42, 0.00110, 18
    sa_sc = np.linspace(0.0, 2.0 * np.pi, n_sc, endpoint=False)
    su_t = np.concatenate([[0.0], sc_r * np.cos(sa_sc)])
    sl_t = np.concatenate([[sc_l], sc_l + sc_r * np.sin(sa_sc)])
    sh_t = dorsal_height(su_t, sl_t) + 0.00098
    su_b, sl_b = sc_r * 1.05 * np.cos(sa_sc), sc_l + sc_r * 1.05 * np.sin(sa_sc)
    sh_b = dorsal_height(su_b, sl_b) + 0.00060
    sv_t = p_curr[None, :] + su_t[:, None] * side_u[None, :] + sl_t[:, None] * axis_f[None, :] + sh_t[:, None] * dorsal[None, :]
    sv_b = p_curr[None, :] + su_b[:, None] * side_u[None, :] + sl_b[:, None] * axis_f[None, :] + sh_b[:, None] * dorsal[None, :]
    screw_v = np.vstack([sv_t, sv_b])
    sc_tris = []
    for i in range(n_sc):
        ni = (i + 1) % n_sc
        sc_tris.extend([[0, 1 + i, 1 + ni], [1 + i, 1 + n_sc + i, 1 + n_sc + ni], [1 + i, 1 + n_sc + ni, 1 + ni]])
    screw_f = np.asarray(sc_tris, dtype=np.int32)
    if need_flip:
        screw_f = screw_f[:, [0, 2, 1]]

    T_inv = np.linalg.inv(T_link)
    return (
        (plate_v @ T_inv[:3, :3].T + T_inv[:3, 3]).astype(np.float32),
        plate_f.astype(np.int32),
        (screw_v @ T_inv[:3, :3].T + T_inv[:3, 3]).astype(np.float32),
        screw_f.astype(np.int32),
    )


def build(mjb_path: Path | None, urdf_zip: Path, out_npz: Path) -> dict:
    try:
        from skimage.measure import marching_cubes
        import trimesh
    except ImportError as exc:
        raise RuntimeError(
            "Offline glove remeshing requires optional packages `scikit-image` and `trimesh`. "
"Run this script as its first lines say."
        ) from exc

    model = mujoco.MjModel.from_binary_path(str(mjb_path)) if mjb_path else _compile_robot(urdf_zip)
    molds = _extract_bind_mold(model, urdf_zip)
    # The pose the skins are bound at: every joint that is not at zero, by its name in the model.
    pose = {pfx + joint: deg for pfx in ("l_", "r_") for joint, deg in BIND_POSE_DEG.items()}
    pack: dict[str, np.ndarray] = {"format": np.array(prepare_workcell.DRAWN_FORMAT), "pose": np.array(json.dumps(pose))}
    summary: dict[str, dict] = {}

    for side in ("left", "right"):
        t0 = time.time()
        palmar_sign = -1.0 if side == "left" else 1.0
        mold = molds[side]
        all_v, all_f = mold["all_verts"], mold["all_faces"]
        v_offs, f_offs = mold["v_offs"], mold["f_offs"]
        T_lb = mold["T_link_bind"]

        bmin = all_v.min(axis=0) - PAD
        bmax = all_v.max(axis=0) + PAD
        bmax[2] = max(float(bmax[2]), 0.024)
        origin = bmin.astype(np.float64)
        shape = tuple(np.ceil((bmax - bmin) / PITCH).astype(int).tolist())
        xs = origin[0] + np.arange(shape[0], dtype=np.float32) * PITCH
        ys = origin[1] + np.arange(shape[1], dtype=np.float32) * PITCH
        zs = origin[2] + np.arange(shape[2], dtype=np.float32) * PITCH
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

        def rasterize_bones(blist):
            occ = np.zeros(shape, dtype=bool)
            for b in blist:
                occ |= _rasterize_mesh_to_grid(all_v[v_offs[b]:v_offs[b + 1]], all_f[f_offs[b]:f_offs[b + 1]], origin, shape, PITCH)
            return occ

        # Region 0: palm + tapered knitted cuff + thenar + thumb metacarpal + thumb-index web bridge.
        occ_palm = rasterize_bones([0, 1, 2, 5, 9, 13, 17])
        t_z = np.clip((Z + 0.010) / 0.021, 0.0, 1.0)
        rx_t = 0.0255 * (1.0 - 0.25 * t_z)
        ry_t = 0.0180 * (1.0 - 0.20 * t_z)
        occ_palm |= ((((X / rx_t) ** 2 + ((Y - 0.0025 * palmar_sign) / ry_t) ** 2) <= 1.0) & (Z >= -0.010) & (Z <= 0.0108))

        sdf_palm_raw = _fill_solid_sdf(occ_palm, PITCH)
        p_a = np.array([0.030, 0.008 * palmar_sign, -0.066], dtype=np.float32)
        p_m = np.array([0.036, 0.015 * palmar_sign, -0.044], dtype=np.float32)
        p_b = np.array([0.050, 0.026 * palmar_sign, -0.034], dtype=np.float32)
        sdf_web = _smin(_capsule_sdf(X, Y, Z, p_a, p_m, 0.0095, 0.0105), _capsule_sdf(X, Y, Z, p_m, p_b, 0.0105, 0.0105), 0.006)
        sdf_palm = _sdf_morph_close(_smin(sdf_palm_raw, sdf_web, 0.008), radius=0.0085, pitch=PITCH) - 0.0015

        tz_f = np.clip((Z + 0.006) / 0.018, 0.0, 1.0)
        rx_e = 0.049 - 0.023 * (tz_f ** 1.3)
        ry_e = 0.041 - 0.020 * (tz_f ** 1.3)
        cy_e = (0.010 - 0.008 * tz_f) * palmar_sign
        sdf_funnel = np.where(Z > -0.006, (np.sqrt((X / rx_e) ** 2 + ((Y - cy_e) / ry_e) ** 2) - 1.0) * 0.025, -0.10)
        sdf_palm = _smax(sdf_palm, sdf_funnel, 0.005)

        # Region 1: free thumb blended smoothly into palm + web.
        sdf_thumb = _sdf_morph_close(_fill_solid_sdf(rasterize_bones([2, 3, 4]), PITCH), radius=0.0055, pitch=PITCH) - 0.0017
        sdf_pt = _smin(sdf_palm, sdf_thumb, 0.0125)

        # Regions 2..5: four strictly independent fingers combined via hard minimum.
        sdf_fingers = None
        for fbones in FINGER_CHAINS:
            sdf_f = _sdf_morph_close(_fill_solid_sdf(rasterize_bones(fbones), PITCH), radius=0.0040, pitch=PITCH) - 0.00120
            sdf_fingers = sdf_f if sdf_fingers is None else np.minimum(sdf_fingers, sdf_f)

        sdf_all = ndimage.gaussian_filter(_smax(_smin(sdf_pt, sdf_fingers, 0.0038), Z - 0.0112, 0.0022), sigma=1.15)
        mc_v, mc_f, _, _ = marching_cubes(sdf_all, level=0.0, spacing=(PITCH, PITCH, PITCH))
        tm = max(trimesh.Trimesh(vertices=mc_v + origin[None, :], faces=mc_f, process=True).split(only_watertight=False), key=lambda c: len(c.faces))

        v_sm = _taubin_smooth(tm.vertices, tm.faces, iters=26, lam=0.50, mu=-0.53)
        target_reduction = max(0.0, 1.0 - 14000 / len(tm.faces))
        v_dec, f_dec = fast_simplification.simplify(v_sm.astype(np.float32), tm.faces.astype(np.int32), target_reduction=target_reduction)
        v_dec = _taubin_smooth(v_dec, f_dec, iters=3, lam=0.35, mu=-0.37)
        tm_dec = trimesh.Trimesh(vertices=v_dec, faces=f_dec, process=True)
        if tm_dec.volume < 0:
            tm_dec.invert()
        v_dec = np.asarray(tm_dec.vertices, dtype=np.float32)
        f_dec = np.asarray(tm_dec.faces, dtype=np.int32)

        clr_mm = float(mold["bracket_z_range_m"][0] * 1000.0 - v_dec[:, 2].max() * 1000.0)
        if clr_mm <= 3.5:
            raise RuntimeError(f"Insufficient cuff-to-bracket clearance on {side}: {clr_mm:.2f} mm")

        bone_idx, bone_w, zone = _compute_dqs_weights(v_dec, f_dec, all_v, all_f, v_offs, f_offs, palmar_sign)
        v_norms = _compute_vertex_normals(v_dec, f_dec)
        pfx = side[0] + "_"

        def part(name, on, verts, normals, faces):
            # A rigid part rides on a drawn geom of the model, with its vertices in the frame of that geom's link.
            pack[f"part/{name}/on"] = np.array(on)
            pack[f"part/{name}/vertices"] = np.asarray(verts, dtype=np.float32)
            pack[f"part/{name}/normals"] = np.asarray(normals, dtype=np.float32)
            pack[f"part/{name}/faces"] = np.asarray(faces, dtype=np.int32)

        for db, lbl, axes in zip(DISTAL_BONES, DISTAL_LABELS, PLATE_AXES[side], strict=True):
            pv, pf, sv, sf = _build_conformed_nail_plate(v_dec, v_norms, T_lb[db], axes, is_thumb=(db == 4))
            on = str(mold["shape_names"][db])
            part(f"{pfx}{lbl}_nail_plate", on, pv, _compute_vertex_normals(pv, pf), pf)
            part(f"{pfx}{lbl}_nail_screw", on, sv, _compute_vertex_normals(sv, sf), sf)
        part(f"{side}_link6_cap", *mold["link6"])

        v_fin, f_fin, uv_fin, bi_fin, bw_fin = _compute_seamless_uvs(v_dec, f_dec, bone_idx, bone_w, zone, T_lb[:, :3, 3])
        skin = f"skin/{pfx}glove/"
        # A skin moves with drawn geoms of the model. Each bind matrix takes a bind vertex into the frame of its
        # geom's link.
        pack[skin + "bones"] = mold["shape_names"]
        pack[skin + "bind"] = np.linalg.inv(T_lb).astype(np.float64)
        pack[skin + "covers"] = mold["covers"]
        pack[skin + "vertices"] = v_fin
        pack[skin + "normals"] = _welded_normals(v_fin, f_fin)
        # One knit tile per unit. The image's first row is where v starts, as in the package's other meshes.
        pack[skin + "uvs"] = (uv_fin * [1.0, -1.0]).astype(np.float32)
        pack[skin + "faces"] = f_fin
        pack[skin + "influences"] = bi_fin
        pack[skin + "weights"] = bw_fin
        summary[side] = {
            "vertices": int(len(v_fin)),
            "triangles": int(len(f_fin)),
            "watertight": bool(tm_dec.is_watertight),
            "volumeCm3": round(float(tm_dec.volume * 1e6), 2),
            "cuffClearanceMm": round(clr_mm, 2),
            "seconds": round(time.time() - t0, 2),
        }

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **pack)
    return {"output": str(out_npz), "sizeKb": round(out_npz.stat().st_size / 1024.0, 1), "sides": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mjb", type=Path, default=None, help="A prepared workcell.mjb to model on, instead of compiling the robot from the archive.")
    parser.add_argument("--urdf-zip", type=Path, default=DEFAULT_URDF_ZIP, help="Path to dex-rokae-wuji-urdf ZIP archive.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Where the file is written.")
    args = parser.parse_args()
    print(json.dumps(build(args.mjb and args.mjb.resolve(), args.urdf_zip.resolve(), args.out.resolve())))


if __name__ == "__main__":
    main()
