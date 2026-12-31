"""Checks of the object catalog and its pinned mesh downloads, without network access."""

import json
import os
import re
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from hashlib import sha256
from pathlib import Path
from unittest import mock

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import physics_sidecar  # noqa: E402
import prepare_workcell  # noqa: E402
import prepare_assets  # noqa: E402

CONTENT = b"pinned mesh"
FILE = {
    "url": "https://example.invalid/mesh.glb",
    "sha256": sha256(CONTENT).hexdigest(),
    "license": "CC-BY-4.0",
}
# A drawn-only mesh from a member of a zip archive, in its own texture, at a uniform scale.
MEMBER = {**FILE, "url": "https://example.invalid/meshes.zip", "member": "kitchen/Pot001/visual/Pot001.obj"}
DRAWN = {"type": "mesh", "collides": False, "scale": 0.5, "visual": MEMBER, "texture": FILE}
# A small OpenUSD asset laid out as a SimReady one: a y-up root layer in centimeters references a payload layer that
# holds a body and a lid. The body's quad is bound through a GeomSubset to a material with a scaled albedo texture,
# and its triangle, like the lid, to a material of one colour.
USD_ROOT = b"""#usda 1.0
(
    defaultPrim = "Root"
    metersPerUnit = 0.01
    upAxis = "Y"
)
def Xform "Root" (prepend references = @payloads/geo.usda@</Root>)
{
}
"""
USD_GEO = b"""#usda 1.0
def Xform "Root"
{
    def Xform "Body"
    {
        double3 xformOp:translate = (0, 10, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Mesh "Mesh" (prepend apiSchemas = ["MaterialBindingAPI"])
        {
            int[] faceVertexCounts = [4, 3]
            int[] faceVertexIndices = [0, 1, 2, 3, 1, 4, 2]
            point3f[] points = [(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0), (20, 0, 0)]
            texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1), (1, 0), (0.5, 0), (0.5, 1)] (
                interpolation = "faceVarying"
            )
            rel material:binding = </Root/Materials/Plain>
            def GeomSubset "Painted" (prepend apiSchemas = ["MaterialBindingAPI"])
            {
                uniform token elementType = "face"
                uniform token familyName = "materialBind"
                int[] indices = [0]
                rel material:binding = </Root/Materials/Painted>
            }
        }
    }
    def Xform "Lid"
    {
        def Mesh "Mesh" (prepend apiSchemas = ["MaterialBindingAPI"])
        {
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
            point3f[] points = [(0, 30, 0), (10, 30, 0), (0, 30, 10)]
            rel material:binding = </Root/Materials/Plain>
        }
    }
    def Scope "Materials"
    {
        def Material "Painted"
        {
            token outputs:surface.connect = </Root/Materials/Painted/Surface.outputs:surface>
            def Shader "Surface"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </Root/Materials/Painted/Albedo.outputs:rgb>
                token outputs:surface
            }
            def Shader "Albedo"
            {
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @../textures/albedo.png@
                float2 inputs:st.connect = </Root/Materials/Painted/Mapping.outputs:result>
                float3 outputs:rgb
            }
            def Shader "Mapping"
            {
                uniform token info:id = "UsdTransform2d"
                float2 inputs:in.connect = </Root/Materials/Painted/Reader.outputs:result>
                float2 inputs:scale = (2, 2)
                float2 outputs:result
            }
            def Shader "Reader"
            {
                uniform token info:id = "UsdPrimvarReader_float2"
                string inputs:varname = "st"
                float2 outputs:result
            }
        }
        def Material "Plain"
        {
            token outputs:surface.connect = </Root/Materials/Plain/Surface.outputs:surface>
            def Shader "Surface"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.5, 0.5, 0.5)
                token outputs:surface
            }
        }
    }
}
"""
USD_FILES = {
    "asset.usda": USD_ROOT,
    "payloads/geo.usda": USD_GEO,
    "textures/albedo.png": prepare_workcell.encode_png(np.full((4, 4, 3), 200, dtype=np.uint8)),
}
USD_BASE = "https://example.invalid/pot/"
USD_DRAWN = {
    "type": "mesh",
    "collides": False,
    "visual": {**FILE, "url": USD_BASE + "asset.usda"},
    "layers": [{**FILE, "url": USD_BASE + "payloads/geo.usda"}],
    "textures": [{**FILE, "url": USD_BASE + "textures/albedo.png"}],
}


class PinnedFiles(unittest.TestCase):
    def test_digest_mismatch_is_refused(self):
        prepare_workcell.check_digest(CONTENT, FILE, "memory")
        with self.assertRaisesRegex(
            ValueError, "Checksum mismatch for https://example.invalid/mesh.glb"
        ):
            prepare_workcell.check_digest(b"other mesh", FILE, "memory")

    def test_a_cached_file_is_checked_before_use(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            (cache / FILE["sha256"]).write_bytes(CONTENT)
            self.assertEqual(prepare_workcell.fetch(FILE, cache), CONTENT)
            # A corrupted cache entry fails the build instead of triggering a download.
            (cache / FILE["sha256"]).write_bytes(b"corrupted")
            with self.assertRaisesRegex(
                ValueError, "Checksum mismatch .* in " + re.escape(str(cache))
            ):
                prepare_workcell.fetch(FILE, cache)


class Finish(unittest.TestCase):
    BOX = {"type": "box", "halfSizeM": [0.02, 0.02, 0.02]}
    ENTRY = {"massKg": 0.2, "friction": [0.7, 0.004, 0.0001], "color": "#336699", "geoms": [BOX, {**BOX, "collides": False}]}

    def model(self, entry):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "pot.json").write_text(json.dumps(entry))
            catalog = prepare_workcell.read_catalog(Path(directory))
            root = ET.Element("mujoco")
            asset, world = ET.SubElement(root, "asset"), ET.SubElement(root, "worldbody")
            files = prepare_workcell.add_objects(world, asset, catalog, Path(directory))
            return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), files)

    def test_an_object_states_the_finish_of_every_geom_it_draws(self):
        model = self.model({**self.ENTRY, "finish": {"roughness": 0.2, "metallic": 0.6}})
        self.assertEqual(model.ngeom, 2)
        for geom in range(model.ngeom):
            material = model.geom_matid[geom]
            self.assertAlmostEqual(model.mat_roughness[material], 0.2)
            self.assertAlmostEqual(model.mat_metallic[material], 0.6)
            # The geom keeps its own color.
            self.assertTrue(np.allclose(model.geom_rgba[geom], [0.2, 0.4, 0.6, 1]))

    def test_an_object_without_a_finish_names_no_material(self):
        model = self.model(self.ENTRY)
        self.assertEqual(model.nmat, 0)

    def test_a_finish_is_a_roughness_and_a_metallic_from_0_to_1(self):
        for finish in ({"roughness": 0.2}, {"roughness": 1.2, "metallic": 0}, {"roughness": 0.2, "metallic": 0, "ior": 1.5}):
            with self.subTest(finish=finish), self.assertRaisesRegex(ValueError, "Invalid catalog object pot.json"):
                self.model({**self.ENTRY, "finish": finish})


class Catalog(unittest.TestCase):
    def test_tracked_catalog(self):
        names = [item["name"] for item in prepare_workcell.read_catalog()]
        self.assertEqual(
            names,
            [
                "blue_block",
                "green_block",
                "red_block",
            ],
        )

    def test_invalid_entries_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "Bad-Name.json").write_text(
                '{"massKg": 0.1, "friction": [0.7, 0.004, 0.0001], "color": "#ffffff",'
                ' "geoms": [{"type": "box", "halfSizeM": [0.01, 0.01, 0.01]}]}'
            )
            with self.assertRaisesRegex(
                ValueError, "Invalid catalog object Bad-Name.json"
            ):
                prepare_workcell.read_catalog(Path(directory))

    def test_nested_subdirectories_are_read_in_name_order(self):
        entry = json.dumps(
            {
                "massKg": 0.1,
                "friction": [0.7, 0.004, 0.0001],
                "color": "#ffffff",
                "geoms": [{"type": "box", "halfSizeM": [0.01, 0.01, 0.01]}],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "kitchen").mkdir()
            (root / "home" / "shelf").mkdir(parents=True)
            (root / "cube.json").write_text(entry)
            (root / "kitchen" / "bowl.json").write_text(entry)
            (root / "home" / "shelf" / "box.json").write_text(entry)
            names = [item["name"] for item in prepare_workcell.read_catalog(root)]
            self.assertEqual(names, ["bowl", "box", "cube"])

    def test_duplicate_object_names_across_subdirectories_are_refused(self):
        entry = json.dumps(
            {
                "massKg": 0.1,
                "friction": [0.7, 0.004, 0.0001],
                "color": "#ffffff",
                "geoms": [{"type": "box", "halfSizeM": [0.01, 0.01, 0.01]}],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "kitchen").mkdir()
            (root / "home").mkdir()
            (root / "kitchen" / "cup.json").write_text(entry)
            (root / "home" / "cup.json").write_text(entry)
            with self.assertRaisesRegex(ValueError, "Duplicate catalog object cup"):
                prepare_workcell.read_catalog(root)

    def test_empty_catalog_directory_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "No catalog objects in"):
                prepare_workcell.read_catalog(Path(directory))

    def test_markers_are_weightless_primitive_shapes(self):
        box = {"type": "box", "halfSizeM": [0.01, 0.01, 0.001]}
        mesh = {"type": "mesh", "visual": FILE, "collision": [FILE]}
        marker = {"marker": True, "color": "#808080", "geoms": [box]}
        for entry, valid in (
            (marker, True),
            ({**marker, "massKg": 0.1}, False),
            ({**marker, "marker": False}, False),
            ({**marker, "geoms": [mesh]}, False),
        ):
            with tempfile.TemporaryDirectory() as directory:
                (Path(directory) / "pad.json").write_text(json.dumps(entry))
                if valid:
                    (item,) = prepare_workcell.read_catalog(Path(directory))
                    self.assertIs(item["marker"], True)
                    continue
                with self.assertRaisesRegex(
                    ValueError, "Invalid catalog object pad.json"
                ):
                    prepare_workcell.read_catalog(Path(directory))

    def test_primitives_may_have_their_own_color_and_be_drawn_only(self):
        body = {"type": "box", "halfSizeM": [0.02, 0.03, 0.01]}
        dot = {
            "type": "cylinder",
            "radiusM": 0.005,
            "halfHeightM": 0.0002,
            "posM": [0, 0, 0.01],
            "color": "#1d3a8a",
            "collides": False,
        }
        tile = {"massKg": 0.05, "friction": [0.7, 0.004, 0.0001], "color": "#f0e9d6"}
        mesh = {"type": "mesh", "visual": FILE, "collision": [FILE]}
        for geoms, valid in (
            ([body, dot], True),
            ([{**body, "color": "#ffffff"}], True),
            ([dot], False),
            ([body, {**dot, "collides": True}], False),
            ([body, {**dot, "color": "blue"}], False),
            ([body, {**mesh, "color": "#ffffff"}], False),
        ):
            with tempfile.TemporaryDirectory() as directory:
                (Path(directory) / "tile.json").write_text(json.dumps({**tile, "geoms": geoms}))
                if valid:
                    prepare_workcell.read_catalog(Path(directory))
                    continue
                with self.assertRaisesRegex(
                    ValueError, "Invalid catalog object tile.json"
                ):
                    prepare_workcell.read_catalog(Path(directory))

    def test_a_seam_holds_two_parts_along_a_line_of_the_first_and_a_blade_has_a_site(self):
        box = {"type": "box", "halfSizeM": [0.01, 0.01, 0.01]}
        joint = {"type": "hinge", "axis": [0, 0, 1], "range": [0, 1.5]}
        lid = {"name": "lid", "massKg": 0.05, "posM": [0, 0, 0.03], "geoms": [box], "joint": joint}
        sites = [{"name": "a", "part": "lid", "posM": [0, 0, 0]}, {"name": "b", "part": "lid", "posM": [0.04, 0, 0]}, {"name": "foot", "posM": [0, 0, 0]}]
        base = {"massKg": 0.1, "friction": [0.7, 0.004, 0.0001], "color": "#ffffff", "geoms": [box], "parts": [lid], "sites": sites}
        seam = {"parts": ["lid", "base"], "line": ["a", "b"], "cells": 4, "reachM": 0.01, "minLoadN": 0, "toughnessJPerM": 2}
        blade = {"site": "foot", "radiusM": 0.01}

        def build(entry):
            with tempfile.TemporaryDirectory() as directory:
                (Path(directory) / "tin.json").write_text(json.dumps(entry))
                pack = Path(directory) / "pack"
                pack.mkdir()
                manifest = prepare_workcell.compile_library(pack, "tins", prepare_workcell.read_catalog(Path(directory)), Path(directory))
                (_, document), = physics_sidecar.read_parts((pack / "objects" / "tin.bin").read_bytes(), "library").items()
                return manifest["objects"][0], ET.fromstring(document)

        for change in (
            {"seam": {**seam, "parts": ["lid", "side"]}},
            {"seam": {**seam, "parts": ["lid", "lid"]}},
            {"seam": {**seam, "parts": ["base", "lid"]}},
            {"seam": {**seam, "parts": "lid"}},
            {"seam": {**seam, "line": ["a", "c"]}},
            {"seam": {**seam, "line": ["a", "a"]}},
            {"seam": {**seam, "line": ["a", "foot"]}},
            {"seam": {**seam, "cells": 0}},
            {"seam": {**seam, "cells": 65}},
            {"seam": {**seam, "cells": 4.0}},
            {"seam": {**seam, "reachM": 0}},
            {"seam": {**seam, "minLoadN": -1}},
            {"seam": {**seam, "toughnessJPerM": 0}},
            {"seam": {k: v for k, v in seam.items() if k != "toughnessJPerM"}},
            {"seam": {**seam, "glue": 1}},
            {"seam": seam, "sites": sites[:1]},
            {"blade": {**blade, "site": "c"}},
            {"blade": {**blade, "radiusM": 0}},
            {"blade": {"site": "foot"}},
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Invalid catalog object tin.json"):
                build({**base, **change})
        entry, document = build({**base, "seam": seam, "blade": blade})
        self.assertEqual((entry["seam"], entry["blade"]), (seam, blade))
        held = document.findall("equality/connect")
        self.assertEqual([c.get("name") for c in held], [f"tin_seam_{k}" for k in range(4)])
        self.assertEqual({(c.get("body1"), c.get("body2")) for c in held}, {("tin_lid", "tin")})
        # Each holds the middle of its cell.
        for k, c in enumerate(held):
            self.assertTrue(np.allclose([float(v) for v in c.get("anchor").split()], [0.005 + 0.01 * k, 0, 0]))
        # An object without a seam compiles to what it did before there were any.
        entry, document = build(base)
        self.assertEqual({"seam", "blade"} & set(entry), set())
        self.assertIsNone(document.find("equality"))

    def test_moving_parts_need_a_joint_whose_range_holds_zero(self):
        box = {"type": "box", "halfSizeM": [0.01, 0.01, 0.01]}
        joint = {"type": "hinge", "axis": [0, 0, 1], "range": [0, 1.5], "damping": 0.1}
        part = {"name": "lid", "massKg": 0.05, "posM": [0, 0, 0.01], "geoms": [box], "joint": joint}
        base = {"massKg": 0.1, "friction": [0.7, 0.004, 0.0001], "color": "#ffffff", "geoms": [box]}
        for entry, valid in (
            ({**base, "parts": [part]}, True),
            ({**base, "fixed": True, "parts": [part]}, True),
            ({**base, "fixed": False}, False),
            ({**base, "parts": []}, False),
            ({**base, "parts": [part, part]}, False),
            ({**base, "parts": [{**part, "name": "base"}]}, False),
            ({**base, "parts": [{**part, "joint": {**joint, "range": [0.1, 1.5]}}]}, False),
            ({**base, "parts": [{**part, "joint": {**joint, "type": "ball"}}]}, False),
            ({**base, "parts": [{**part, "joint": {**joint, "axis": [0, 0, 0]}}]}, False),
            ({**base, "parts": [{**part, "joint": {**joint, "damping": -1}}]}, False),
            ({**base, "parts": [{**part, "joint": {**joint, "frictionLoss": 2, "armature": 0.1}}]}, True),
            ({**base, "parts": [{**part, "joint": {**joint, "armature": -0.1}}]}, False),
            ({**base, "parts": [{**part, "joint": {**joint, "armature": "heavy"}}]}, False),
            ({**base, "parts": [{**part, "geoms": [{"type": "mesh", "visual": FILE, "collision": [FILE]}]}]}, False),
            # A part may draw a mesh over its collision primitives. Its source needs a credit.
            (
                {**base, "credit": "a source", "parts": [{**part, "geoms": [{**box, "drawn": False}, DRAWN]}]},
                True,
            ),
            ({**base, "parts": [{**part, "geoms": [box, DRAWN]}]}, False),
            ({"marker": True, "color": "#808080", "geoms": [box], "parts": [part]}, False),
            # A part may carry a drawn-only marking in its own color, but needs a colliding geom for its mass.
            ({**base, "parts": [{**part, "geoms": [box, {**box, "color": "#c8102e", "collides": False}]}]}, True),
            ({**base, "parts": [{**part, "geoms": [{**box, "collides": False}]}]}, False),
        ):
            with tempfile.TemporaryDirectory() as directory:
                (Path(directory) / "crate.json").write_text(json.dumps(entry))
                if valid:
                    (item,) = prepare_workcell.read_catalog(Path(directory))
                    self.assertEqual(item["parts"][0]["name"], "lid")
                    continue
                with self.assertRaisesRegex(ValueError, "Invalid catalog object crate.json"):
                    prepare_workcell.read_catalog(Path(directory))

    def test_meshes_may_be_drawn_over_collision_primitives(self):
        box = {"type": "box", "halfSizeM": [0.01, 0.01, 0.01]}
        hidden = {**box, "drawn": False}
        mesh = {"type": "mesh", "visual": FILE, "collision": [FILE]}
        base = {"massKg": 0.1, "friction": [0.7, 0.004, 0.0001], "color": "#ffffff", "credit": "a source"}
        for geoms, valid in (
            ([hidden, DRAWN], True),
            ([box, DRAWN], True),
            ([{**mesh, "scale": 2, "buffer": FILE}], True),
            ([hidden, {**DRAWN, "node": "pot_enamel_01_lid"}], True),
            ([hidden, {**DRAWN, "node": ""}], False),
            ([hidden, {**DRAWN, "node": 0}], False),
            ([DRAWN], False),
            ([hidden, {**DRAWN, "collision": [FILE]}], False),
            ([hidden, {**DRAWN, "scale": 0}], False),
            ([hidden, {**DRAWN, "scale": [1, 1, 1]}], False),
            ([hidden, {**DRAWN, "drawn": False}], False),
            ([hidden, {**DRAWN, "texture": {**FILE, "license": ""}}], False),
            ([hidden, {**DRAWN, "visual": {**MEMBER, "member": "../Pot001.obj"}}], False),
            ([hidden, {**DRAWN, "visual": {**MEMBER, "member": "/Pot001.obj"}}], False),
            ([{**box, "drawn": True}, DRAWN], False),
            ([{**hidden, "color": "#000000"}, DRAWN], False),
            ([{**hidden, "collides": False}, box], False),
        ):
            with tempfile.TemporaryDirectory() as directory:
                (Path(directory) / "pot.json").write_text(json.dumps({**base, "geoms": geoms}))
                if valid:
                    prepare_workcell.read_catalog(Path(directory))
                    continue
                with self.assertRaisesRegex(ValueError, "Invalid catalog object pot.json"):
                    prepare_workcell.read_catalog(Path(directory))
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "pad.json").write_text(
                json.dumps({"marker": True, "color": "#808080", "geoms": [hidden]})
            )
            with self.assertRaisesRegex(ValueError, "Invalid catalog object pad.json"):
                prepare_workcell.read_catalog(Path(directory))

    def test_a_primitive_may_carry_its_own_mass(self):
        # A steel head on a wooden handle: the head keeps its own mass and the handle takes the rest.
        head = {"type": "box", "halfSizeM": [0.01, 0.01, 0.01], "massKg": 0.3}
        handle = {"type": "cylinder", "posM": [0, 0, 0.1], "radiusM": 0.01, "halfHeightM": 0.1}
        base = {"massKg": 0.4, "friction": [0.7, 0.004, 0.0001], "color": "#ffffff"}
        for geoms, valid in (
            ([head, handle], True),
            ([head, {**handle, "massKg": 0.05}, {**handle, "posM": [0, 0, 0.3]}], True),
            ([head], False),
            ([{**head, "massKg": 0.4}, handle], False),
            ([{**head, "massKg": 0}, handle], False),
            ([{**head, "collides": False}, handle], False),
            ([head, {**handle, "collides": False}], False),
        ):
            with tempfile.TemporaryDirectory() as directory:
                (Path(directory) / "tool.json").write_text(json.dumps({**base, "geoms": geoms}))
                if not valid:
                    with self.assertRaisesRegex(ValueError, "Invalid catalog object tool.json"):
                        prepare_workcell.read_catalog(Path(directory))
                    continue
                read = prepare_workcell.read_catalog(Path(directory))
                if geoms == [head, handle]:
                    catalog = read
        # Compiled, the head keeps its 0.3 kg and the handle carries the other 0.1 kg, which puts the center of mass
        # 25 mm up the handle instead of the 89 mm a uniform density would.
        root = ET.Element("mujoco")
        asset, world = ET.SubElement(root, "asset"), ET.SubElement(root, "worldbody")
        prepare_workcell.add_objects(world, asset, catalog, Path(directory))
        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        body = model.body("tool")
        self.assertAlmostEqual(float(body.mass[0]), 0.4, places=9)
        self.assertAlmostEqual(float(body.ipos[2]), 0.025, places=9)

    def test_an_object_file_does_not_depend_on_its_library(self):
        # The same block compiled alone, and in a library that holds another object before it.
        block = {"massKg": 0.1, "friction": [0.7, 0.004, 0.0001], "color": "#ffffff"}
        block["geoms"] = [{"type": "box", "halfSizeM": [0.02, 0.02, 0.02]}]
        files = []
        for names in (("block",), ("anvil", "block")):
            with tempfile.TemporaryDirectory() as directory:
                for name in names:
                    (Path(directory) / f"{name}.json").write_text(json.dumps(block))
                catalog = prepare_workcell.read_catalog(Path(directory))
                tree = ET.Element("mujoco")
                asset, world = ET.SubElement(tree, "asset"), ET.SubElement(tree, "worldbody")
                meshes = prepare_workcell.add_objects(world, asset, catalog, Path(directory))
                files.append(dict(prepare_workcell.object_parts(tree, catalog, meshes))["objects/block.xml"])
        self.assertEqual(*files)

    def test_colliding_primitives_of_the_base_may_declare_an_affordance(self):
        # A mallet: the hand takes its shaft and strikes with its head, and its handle's knob declares nothing.
        head = {"type": "cylinder", "radiusM": 0.03, "halfHeightM": 0.06, "quat": [0.7071068, -0.7071068, 0, 0]}
        shaft = {"type": "cylinder", "posM": [0.1, 0, 0], "radiusM": 0.012, "halfHeightM": 0.08, "quat": [0.7071068, 0, 0.7071068, 0]}
        knob = {"type": "sphere", "posM": [0.19, 0, 0], "radiusM": 0.015}
        grip = {"type": "box", "posM": [0, 0, 0.05], "halfSizeM": [0.02, 0.005, 0.01]}
        box = {"type": "box", "halfSizeM": [0.01, 0.01, 0.01]}
        joint = {"type": "slide", "axis": [0, 0, 1], "range": [-0.01, 0]}
        part = {"name": "button", "massKg": 0.01, "posM": [0, 0, 0.02], "geoms": [box], "joint": joint}
        base = {"massKg": 0.5, "friction": [0.7, 0.004, 0.0001], "color": "#ffffff"}
        tool = [{**head, "affordance": "head"}, {**shaft, "affordance": "handle"}, knob]
        for entry, valid in (
            ({**base, "geoms": tool}, True),
            ({**base, "geoms": [{**knob, "affordance": "handle"}]}, True),
            ({**base, "geoms": [{**grip, "affordance": "handle"}]}, True),
            ({**base, "geoms": [{**grip, "quat": [1, 0, 0, 0], "affordance": "handle"}]}, True),
            ({**base, "geoms": [{**shaft, "drawn": False, "affordance": "handle"}, DRAWN], "credit": "a source"}, True),
            # Only the known names, on colliding primitives of the base, and a box only where it stands square.
            ({**base, "geoms": [{**shaft, "affordance": "grip"}]}, False),
            ({**base, "geoms": [{**shaft, "affordance": ["handle"]}]}, False),
            ({**base, "geoms": [box, {**shaft, "collides": False, "affordance": "handle"}]}, False),
            ({**base, "geoms": [{**grip, "quat": [0.7071068, 0, 0, 0.7071068], "affordance": "handle"}]}, False),
            ({**base, "geoms": [{"type": "mesh", "visual": FILE, "collision": [FILE], "affordance": "handle"}], "credit": "a source"}, False),
            ({**base, "geoms": [box], "parts": [{**part, "geoms": [{**box, "affordance": "handle"}]}]}, False),
            ({"marker": True, "color": "#808080", "geoms": [{**box, "affordance": "handle"}]}, False),
        ):
            with tempfile.TemporaryDirectory() as directory:
                (Path(directory) / "mallet.json").write_text(json.dumps(entry))
                if not valid:
                    with self.assertRaisesRegex(ValueError, "Invalid catalog object mallet.json"):
                        prepare_workcell.read_catalog(Path(directory))
                    continue
                (item,) = prepare_workcell.read_catalog(Path(directory))
                if entry["geoms"] is tool:
                    catalog = [item]
        # The manifest names the declaring geoms as the model names them, and the model holds no trace of the field.
        self.assertEqual(
            prepare_workcell.object_affordances(catalog[0]),
            {"affordances": {"handle": ["mallet_1"], "head": ["mallet_0"]}},
        )
        self.assertEqual(prepare_workcell.object_affordances({"name": "plain", "geoms": [box]}), {})
        root = ET.Element("mujoco")
        asset, world = ET.SubElement(root, "asset"), ET.SubElement(root, "worldbody")
        prepare_workcell.add_objects(world, asset, catalog, Path(directory))
        plain = ET.Element("mujoco")
        bare = [{**catalog[0], "geoms": [head, shaft, knob]}]
        prepare_workcell.add_objects(ET.SubElement(plain, "worldbody"), ET.SubElement(plain, "asset"), bare, Path(directory))
        self.assertEqual(ET.tostring(world), ET.tostring(plain.find("worldbody")))
        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.assertEqual(model.geom("mallet_1").size[1], 0.08)

    def test_a_drawn_box_may_have_a_texture(self):
        # A board's wood grain: a hidden collision box under a drawn-only box in a pinned texture.
        png = prepare_workcell.encode_png(np.full((4, 4, 3), 180, dtype=np.uint8))
        texture = {"url": "https://example.invalid/wood.png", "sha256": sha256(png).hexdigest(), "license": "CC0-1.0"}
        board = {"type": "box", "halfSizeM": [0.07, 0.05, 0.02]}
        grain = {**board, "collides": False, "texture": texture}
        base = {"massKg": 1, "friction": [0.7, 0.004, 0.0001], "color": "#a9824f", "credit": "a source"}
        for entry, valid in (
            ({**base, "geoms": [{**board, "drawn": False}, grain]}, True),
            ({**base, "geoms": [board, {**grain, "collides": True}]}, False),
            ({**base, "geoms": [board, {**grain, "color": "#ffffff"}]}, False),
            ({**base, "geoms": [board, {**grain, "texture": {**texture, "license": ""}}]}, False),
            ({**base, "geoms": [board, {**grain, "type": "cylinder", "radiusM": 0.01, "halfHeightM": 0.01}]}, False),
            ({key: value for key, value in base.items() if key != "credit"} | {"geoms": [board, grain]}, False),
        ):
            with tempfile.TemporaryDirectory() as directory:
                (Path(directory) / "board.json").write_text(json.dumps(entry))
                if not valid:
                    with self.assertRaisesRegex(ValueError, "Invalid catalog object board.json"):
                        prepare_workcell.read_catalog(Path(directory))
                    continue
                catalog = prepare_workcell.read_catalog(Path(directory))
        with tempfile.TemporaryDirectory() as cache:
            (Path(cache) / texture["sha256"]).write_bytes(png)
            root = ET.Element("mujoco")
            asset, world = ET.SubElement(root, "asset"), ET.SubElement(root, "worldbody")
            files = prepare_workcell.add_objects(world, asset, catalog, Path(cache))
            model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), files)
        # The drawn box is a mesh of its six faces in its texture, drawn only.
        (drawn,) = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
        mesh = model.geom_dataid[drawn]
        self.assertGreaterEqual(model.geom_matid[drawn], 0)
        self.assertEqual(model.geom_contype[drawn], 0)
        self.assertEqual(model.mesh_texcoordnum[mesh], 24)
        vertices = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
        self.assertTrue(np.allclose(sorted(vertices.max(axis=0) - vertices.min(axis=0)), [0.04, 0.1, 0.14]))
        # The top, the widest face, spans the whole texture along the box's longest side, and a side face 100 by 40 mm
        # spans 100/140 by 40/140 of it, so the grain keeps one scale.
        points, faces, coords = prepare_workcell.box_mesh([0.07, 0.05, 0.02])
        for axis, extent in ((2, [1, 0.1 / 0.14]), (0, [0.1 / 0.14, 0.04 / 0.14])):
            face = np.unique(faces[(np.abs(points[faces][:, :, axis] - 0.07 * (axis == 0) - 0.02 * (axis == 2)) < 1e-9).all(axis=1)])
            self.assertTrue(np.allclose(sorted(np.ptp(coords[face], axis=0)), sorted(extent)))

    def test_an_empty_interior_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "crate.json").write_text(
                '{"massKg": 0.1, "friction": [0.7, 0.004, 0.0001], "color": "#ffffff",'
                ' "interiorM": [[0, 0, 0], [0.01, -0.01, 0.01]],'
                ' "geoms": [{"type": "box", "halfSizeM": [0.01, 0.01, 0.01]}]}'
            )
            with self.assertRaisesRegex(
                ValueError, "Invalid catalog object crate.json"
            ):
                prepare_workcell.read_catalog(Path(directory))


    def test_a_round_interior_fits_its_box(self):
        def entry(**fields):
            return json.dumps(
                {
                    "massKg": 0.1,
                    "friction": [0.7, 0.004, 0.0001],
                    "color": "#ffffff",
                    "geoms": [{"type": "box", "halfSizeM": [0.04, 0.04, 0.04]}],
                    **fields,
                }
            )

        box = [[-0.03, -0.03, -0.03], [0.03, 0.03, 0.04]]
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "jar.json").write_text(entry(interiorM=box, interiorRadiusM=0.03))
            (jar,) = prepare_workcell.read_catalog(Path(directory))
            self.assertEqual(jar["interiorRadiusM"], 0.03)
        # Wider than its box, not positive, or without a box.
        for fields in (
            {"interiorM": box, "interiorRadiusM": 0.031},
            {"interiorM": box, "interiorRadiusM": 0},
            {"interiorRadiusM": 0.03},
        ):
            with tempfile.TemporaryDirectory() as directory:
                (Path(directory) / "jar.json").write_text(entry(**fields))
                with self.assertRaisesRegex(ValueError, "Invalid catalog object jar.json"):
                    prepare_workcell.read_catalog(Path(directory))


class CompiledObjects(unittest.TestCase):
    """A library is the same to the bit however many of its objects were compiled before."""

    BOX = {"type": "box", "halfSizeM": [0.02, 0.02, 0.02]}
    BLOCK = {"massKg": 0.1, "friction": [0.7, 0.004, 0.0001], "color": "#ffffff", "geoms": [BOX]}

    def setUp(self):
        self.enterContext(mock.patch.dict(os.environ))
        os.environ.pop("YMIR_OBJECT_CACHE_DISABLE", None)
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cache, self.objects = root / "cache", root / "objects"
        self.cache.mkdir()
        self.objects.mkdir()

    def write(self, **objects):
        for name, entry in objects.items():
            (self.objects / f"{name}.json").write_text(json.dumps(entry))

    def pinned(self, name, content):
        digest = sha256(content).hexdigest()
        (self.cache / digest).write_bytes(content)
        return {"url": f"https://example.invalid/{name}", "sha256": digest, "license": "CC0-1.0"}

    def build(self):
        """The manifest and the files of the library as it now stands, and the objects this process compiled."""
        compiled = []
        compile_one = prepare_workcell.compile_one_object

        def counted(item, cache):
            compiled.append(item["name"])
            return compile_one(item, cache)

        with tempfile.TemporaryDirectory() as pack, mock.patch.object(prepare_workcell, "compile_one_object", counted):
            # Workers are other processes, which a patch does not reach, so this one stands in for them.
            with mock.patch.object(prepare_workcell, "ProcessPoolExecutor", InProcess):
                manifest = self.compile(pack)
            files = {p.relative_to(pack).as_posix(): p.read_bytes() for p in Path(pack).rglob("*") if p.is_file()}
        return (manifest, files), compiled

    def compile(self, pack):
        return prepare_workcell.compile_library(Path(pack), "things", prepare_workcell.read_catalog(self.objects), self.cache)

    def cold(self):
        with mock.patch.dict(os.environ, {"YMIR_OBJECT_CACHE_DISABLE": "1"}):
            return self.build()

    def write_library(self):
        """Objects of each kind whose files or entries the build derives: textured, hulled, damped, sealed, fixed, marked."""
        obj = b"v 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nv 0 0 0.1\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 3/3 2/2\nf 1/1 2/2 4/3\nf 1/1 4/3 3/2\nf 2/1 3/2 4/3\n"
        mesh = self.pinned("mesh.obj", obj)
        texture = self.pinned("mesh.png", prepare_workcell.encode_png(np.full((4, 4, 3), 200, dtype=np.uint8)))
        drawn = {"type": "mesh", "visual": mesh, "texture": texture, "collision": [mesh]}
        fixtures = Path(__file__).parent / "fixtures"
        self.write(
            wedge={**self.BLOCK, "geoms": [drawn], "credit": "a source", "finish": {"roughness": 0.2, "metallic": 0.6}},
            ball={**self.BLOCK, "geoms": [{"type": "sphere", "radiusM": 0.03}], "angularDampingPerS": 0.7},
            post={**self.BLOCK, "fixed": True},
            spot={"marker": True, "color": "#808080", "geoms": [self.BOX]},
            sealed_case=json.loads((fixtures / "seams/sealed_case.json").read_text()),
            folding_arm=json.loads((fixtures / "objects/folding_arm.json").read_text()),
        )
        return ["ball", "folding_arm", "post", "sealed_case", "spot", "wedge"]

    def test_a_library_keeps_its_bytes_however_it_is_built(self):
        names = self.write_library()
        first, compiled = self.build()
        self.assertEqual(compiled, names)
        again, compiled = self.build()
        self.assertEqual(compiled, [])
        cold, compiled = self.cold()
        self.assertEqual(compiled, names)
        self.assertEqual(first, cold)
        self.assertEqual(again, cold)
        self.assertEqual(
            set(cold[1]),
            {*(f"objects/{name}.bin" for name in names), "objects.json", "licenses/objects.json"},
        )
        # The edit of one object compiles that object alone, and gives the library a build without a cache gives.
        self.write(post={**self.BLOCK, "fixed": True, "color": "#101010"})
        edited, compiled = self.build()
        self.assertEqual(compiled, ["post"])
        self.assertNotEqual(edited[0]["packageSha256"], cold[0]["packageSha256"])
        self.assertEqual(edited, self.cold()[0])

    def test_worker_processes_compile_what_one_process_does(self):
        names = self.write_library()
        with tempfile.TemporaryDirectory() as pack:
            manifest = self.compile(pack)
            parts = {f"objects/{name}.bin": (Path(pack) / "objects" / f"{name}.bin").read_bytes() for name in names}
        (expected, files), compiled = self.cold()
        self.assertEqual(manifest, expected)
        for path, blob in parts.items():
            self.assertEqual(blob, files[path])
        # The build kept what its workers compiled.
        self.assertEqual(self.build()[1], [])

    def test_a_library_is_its_objects_compiled_in_one_model(self):
        # The reference: one tree holds every object, as an installation's scene does, and is cut into per-object parts.
        self.write_library()
        catalog = prepare_workcell.read_catalog(self.objects)
        tree = ET.Element("mujoco")
        ET.SubElement(tree, "compiler", angle="radian", meshdir="meshes", texturedir="meshes")
        asset, world = ET.SubElement(tree, "asset"), ET.SubElement(tree, "worldbody")
        meshes = {f"meshes/{n}": v for n, v in prepare_workcell.add_objects(world, asset, catalog, self.cache).items()}
        prepare_workcell.damp_objects(tree, catalog, meshes)
        prepare_workcell.add_seams(tree, catalog)
        model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"), assets=meshes)
        manifest, files = self.cold()[0]
        self.assertEqual(manifest["objects"], [prepare_workcell.object_entry(model, item) for item in catalog])
        for item in catalog:
            name = item["name"]
            expected = prepare_workcell.object_parts(tree, [item], meshes)
            doc_path = f"objects/{name}.xml"
            ordered = {doc_path: expected[doc_path], **{p: expected[p] for p in sorted(expected) if p != doc_path}}
            self.assertEqual(files[f"objects/{name}.bin"], prepare_workcell.pack_files(ordered))

    def test_a_disabled_cache_is_neither_read_nor_written(self):
        self.write(block=self.BLOCK)
        self.cold()
        self.assertFalse((self.cache / ".compiled").exists())
        self.build()
        (kept,) = (self.cache / ".compiled").iterdir()
        kept.write_bytes(b"other")
        self.assertEqual(self.cold()[1], ["block"])
        self.assertEqual(kept.read_bytes(), b"other")

    def test_a_damaged_entry_is_compiled_again(self):
        self.write(block=self.BLOCK)
        library, _ = self.build()
        (kept,) = (self.cache / ".compiled").iterdir()
        content = kept.read_bytes()
        for damaged in (b"", content[: len(content) // 2], content.replace(b"mujoco", b"mujocO")):
            with self.subTest(size=len(damaged)):
                kept.write_bytes(damaged)
                self.assertEqual(self.build(), (library, ["block"]))
                self.assertEqual(self.build(), (library, []))

    def test_an_entry_serves_only_what_it_was_compiled_from(self):
        item = {"name": "tin", "seam": {"cells": 4, "reachM": 0.01}}
        key = prepare_workcell.compiled_key(item, "1")
        self.assertEqual(key, prepare_workcell.compiled_key(json.loads(json.dumps(item)), "1"))
        self.assertNotEqual(key, prepare_workcell.compiled_key(item, "2"))
        # The manifest repeats the seam's fields in the order the catalog gives them.
        turned = {**item, "seam": {"reachM": 0.01, "cells": 4}}
        self.assertNotEqual(key, prepare_workcell.compiled_key(turned, "1"))
        with mock.patch.object(mujoco, "__version__", "0"):
            self.assertNotEqual(key, prepare_workcell.compiled_key(item, "1"))

    def test_two_objects_that_name_the_same_body_are_refused(self):
        joint = {"type": "hinge", "axis": [0, 0, 1], "range": [0, 1.5]}
        lid = {"name": "lid", "massKg": 0.05, "posM": [0, 0, 0.05], "geoms": [self.BOX], "joint": joint}
        self.write(pot={**self.BLOCK, "parts": [lid]}, pot_lid=self.BLOCK)
        # On the first build and on one from the cache.
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "objects/pot.xml and objects/pot_lid.xml both name a body pot_lid"):
                self.build()


class InProcess:
    """A process pool that runs its work here."""

    def __init__(self, *_):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    map = staticmethod(map)


class MeshFiles(unittest.TestCase):
    def test_an_obj_keeps_its_texture_coordinates(self):
        obj = b"v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nf 1/1 2/2 3/3 -1/-1\n"
        ((points, faces, uv, image),) = prepare_workcell.read_mesh(obj, "quad")
        self.assertIsNone(image)
        self.assertEqual(len(faces), 2)
        # The quad splits into a fan, and OBJ's texture origin at the bottom left moves to the top left.
        corners = points[faces]
        self.assertTrue(np.allclose(corners[0], [[0, 0, 0], [1, 0, 0], [1, 1, 0]]))
        self.assertTrue(np.allclose(corners[1], [[0, 0, 0], [1, 1, 0], [0, 1, 0]]))
        self.assertTrue(np.allclose(uv[faces][0], [[0, 1], [1, 1], [1, 0]]))
        # Written back, MuJoCo reads one texture coordinate per corner.
        text = prepare_workcell.encode_obj(points, faces, uv)
        self.assertIn(b"vt 0 0\n", text)
        self.assertIn(b"f 1/1 2/2 3/3\n", text)

    def test_a_gltf_document_reads_its_pinned_buffer(self):
        points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype="<f4")
        uv = np.array([[0, 0], [1, 0], [0, 1]], dtype="<f4")
        faces = np.array([0, 1, 2], dtype="<u2")
        buffer = points.tobytes() + uv.tobytes() + faces.tobytes()
        views = [[0, 36], [36, 24], [60, 6]]
        doc = {
            "asset": {"version": "2.0"},
            "buffers": [{"uri": "pot.bin", "byteLength": len(buffer)}],
            "bufferViews": [{"buffer": 0, "byteOffset": o, "byteLength": n} for o, n in views],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"},
                {"bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"},
            ],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2}]}],
            # glTF's y axis points up; a node turns it to z.
            "nodes": [{"mesh": 0, "rotation": [0.7071068, 0, 0, 0.7071068]}],
            "scenes": [{"nodes": [0]}],
        }
        content = json.dumps(doc).encode()
        with self.assertRaisesRegex(ValueError, "needs its pinned buffer"):
            prepare_workcell.read_mesh(content, "pot")
        ((read, _, coords, _),) = prepare_workcell.read_mesh(content, "pot", buffer)
        self.assertTrue(np.allclose(read, [[0, 0, 0], [1, 0, 0], [0, 0, 1]], atol=1e-6))
        self.assertTrue(np.array_equal(coords, uv))

    def test_a_gltf_scene_narrows_to_one_named_node(self):
        # Poly Haven puts a pot and its lid in one scene as two nodes; a catalog object draws one of them.
        points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype="<f4")
        faces = np.array([0, 1, 2], dtype="<u2")
        buffer = points.tobytes() + faces.tobytes()
        doc = {
            "asset": {"version": "2.0"},
            "buffers": [{"uri": "pot.bin", "byteLength": len(buffer)}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}, {"buffer": 0, "byteOffset": 36, "byteLength": 6}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
            ],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
            "nodes": [
                {"mesh": 0, "name": "pot_base"},
                {"name": "pot_lid", "translation": [0, 2, 0], "children": [2]},
                {"mesh": 0, "translation": [0, 0, 3]},
            ],
            "scenes": [{"nodes": [0, 1]}],
        }
        content = json.dumps(doc).encode()
        self.assertEqual(len(prepare_workcell.read_mesh(content, "pot", buffer)), 2)
        ((base, *_),) = prepare_workcell.read_mesh(content, "pot", buffer, "pot_base")
        self.assertTrue(np.allclose(base, points))
        # A node carries its children, in the frames the scene gives them.
        ((lid, *_),) = prepare_workcell.read_mesh(content, "pot", buffer, "pot_lid")
        self.assertTrue(np.allclose(lid, points + [0, 2, 3]))
        with self.assertRaisesRegex(ValueError, "no scene node named handle"):
            prepare_workcell.read_mesh(content, "pot", buffer, "handle")
        with self.assertRaisesRegex(ValueError, "only a glTF scene has named nodes"):
            prepare_workcell.read_mesh(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", "pot", None, "pot_base")

    def test_a_mesh_may_collide_as_the_hulls_of_its_own_surface_in_the_cells_of_a_grid(self):
        base = {"massKg": 0.1, "friction": [0.7, 0.004, 0.0001], "color": "#ffffff", "credit": "a source"}
        for collision, valid in (
            ({"cells": [2, 2, 1]}, True),
            ({"cells": [2, [0.0, 0.01], 12]}, True),
            ({"cells": [0, 1, 1]}, False),
            ({"cells": [13, 1, 1]}, False),
            ({"cells": [1, 1]}, False),
            ({"cells": [1, [0.01, 0.0], 1]}, False),
            ({"cells": [1, [], 1]}, False),
            ({"cells": [1, 1, 1], "files": [FILE]}, False),
            ({"cells": [1, 1, [0.003]], "sectors": 16, "throughM": [0.01, 0, 0]}, True),
            ({"cells": [1, [0.003], 1], "sectors": 16, "about": "y"}, True),
            ({"cells": [1, 1, 1], "sectors": 2}, False),
            ({"cells": [1, 1, 1], "throughM": [0, 0, 0]}, False),
            ({"cells": [1, 1, 1], "sectors": 8, "about": "w"}, False),
            ({"cells": [1, 1, 1], "sectors": 8, "throughM": [0, 0]}, False),
        ):
            with tempfile.TemporaryDirectory() as directory:
                geoms = [{"type": "mesh", "visual": FILE, "collision": collision}]
                (Path(directory) / "pot.json").write_text(json.dumps({**base, "geoms": geoms}))
                if valid:
                    prepare_workcell.read_catalog(Path(directory))
                    continue
                with self.assertRaisesRegex(ValueError, "Invalid catalog object pot.json"):
                    prepare_workcell.read_catalog(Path(directory))

        # A square frame of four bars, 10 cm outside and 6 cm inside, 2 cm high, drawn as four boxes.
        def bar(center, half):
            corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half + center
            hull, faces = prepare_workcell.convex_hull(corners)
            return corners, faces

        frame = [
            bar([0, 0.04, 0], [0.05, 0.01, 0.01]),
            bar([0, -0.04, 0], [0.05, 0.01, 0.01]),
            bar([0.04, 0, 0], [0.01, 0.03, 0.01]),
            bar([-0.04, 0, 0], [0.01, 0.03, 0.01]),
        ]
        volume = lambda hulls: sum(prepare_workcell.ConvexHull(points).volume for points in hulls)  # noqa: E731
        # One cell fills the opening. Cut at the inside of the bars, eight cells hold the frame and the ninth nothing.
        self.assertAlmostEqual(volume(prepare_workcell.cell_hulls(frame, [1, 1, 1])), 0.1 * 0.1 * 0.02, places=9)
        cut = prepare_workcell.cell_hulls(frame, [[-0.03, 0.03], [-0.03, 0.03], 1])
        self.assertEqual(len(cut), 8)
        self.assertAlmostEqual(volume(cut), (0.1 * 0.1 - 0.06 * 0.06) * 0.02, places=9)
        self.assertTrue(all(np.abs(points[:, :2]).max(1).min() >= 0.03 - 1e-12 for points in cut))
        # Equal cells cut the bars where they fall, and each corner's hull closes a little of the opening.
        even = prepare_workcell.cell_hulls(frame, [3, 3, 1])
        self.assertEqual(len(even), 8)
        self.assertGreater(volume(even), volume(cut))
        self.assertLess(volume(even), 0.1 * 0.1 * 0.02 * 0.8)
        # A tube 4 cm in radius with a wall of 3 mm, away from the origin. One cell fills it, and sectors about its
        # own axis follow the wall.
        turn = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        ring = np.stack([np.cos(turn), np.sin(turn)], axis=1)
        points = np.array([[0.1 + r * x, r * y, z] for r in (0.04, 0.037) for z in (0, 0.05) for x, y in ring])
        faces = [
            corner
            for shell in (0, 128)
            for k in range(64)
            for corner in ([shell + k, shell + (k + 1) % 64, shell + 64 + k], [shell + (k + 1) % 64, shell + 64 + (k + 1) % 64, shell + 64 + k])
        ]
        tube, wall = [(points, np.array(faces))], np.pi * (0.04**2 - 0.037**2) * 0.05
        self.assertGreater(volume(prepare_workcell.cell_hulls(tube, [1, 1, 1])), 5 * wall)
        around = prepare_workcell.cell_hulls(tube, [1, 1, 1], 16, [0.1, 0, 0])
        self.assertEqual(len(around), 16)
        self.assertLess(volume(around), 1.3 * wall)
        self.assertTrue(all(np.linalg.norm(points[:, :2] - [0.1, 0], axis=1).min() > 0.035 for points in around))
        # The same tube with its axis along y, as a mesh modelled with y up, takes its sectors about y.
        lying = [(points[:, [1, 2, 0]], np.array(faces))]
        about = prepare_workcell.cell_hulls(lying, [1, 1, 1], 16, [0, 0, 0.1], 1)
        self.assertEqual(len(about), 16)
        self.assertAlmostEqual(volume(about), volume(around), places=9)
        self.assertGreater(volume(prepare_workcell.cell_hulls(lying, [1, 1, 1], 16, [0, 0, 0.1])), 2 * wall)

    def test_a_usd_stage_draws_one_mesh_per_material(self):
        drawn, layers, textures = prepare_workcell.read_usd(USD_FILES, "asset.usda", "pot")
        self.assertEqual(layers, {"payloads/geo.usda"})
        # The albedo path is anchored to the layer that names it, not to the root layer.
        self.assertEqual(textures, {"textures/albedo.png"})
        # Groups follow the traversal: the mesh's own material, then its subsets'.
        (_, plain_faces, none, color), (points, faces, uv, texture) = drawn
        self.assertEqual(texture, "textures/albedo.png")
        self.assertEqual(len(faces), 2)
        # Centimeters become meters and the y-up stage turns z up, with the body's offset of 10 cm up.
        corners = points[faces]
        self.assertTrue(np.allclose(corners[0], [[0, 0, 0.1], [0.1, 0, 0.1], [0.1, 0, 0.2]]))
        # The UsdTransform2d scales the coordinates by 2, and their origin moves to the image's top left.
        self.assertTrue(np.allclose(uv[faces][0], [[0, 1], [2, 1], [2, -1]]))
        self.assertIsNone(none)
        # A constant linear diffuse colour of 0.5 draws in sRGB, and the lid joins the body's plain triangle.
        self.assertTrue(np.allclose(color, [0.735357] * 3, atol=1e-6))
        self.assertEqual(len(plain_faces), 2)
        ((_, lid_faces, _, _),) = prepare_workcell.read_usd(USD_FILES, "asset.usda", "pot", "/Root/Lid")[0]
        self.assertEqual(len(lid_faces), 1)
        with self.assertRaisesRegex(ValueError, "no prim /Root/Handle"):
            prepare_workcell.read_usd(USD_FILES, "asset.usda", "pot", "/Root/Handle")
        with self.assertRaisesRegex(ValueError, "payloads/geo.usda"):
            prepare_workcell.read_usd({"asset.usda": USD_ROOT}, "asset.usda", "pot")

    def test_a_usd_visual_pins_exactly_the_files_its_stage_uses(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            pins = {}
            for name, content in USD_FILES.items():
                (cache / sha256(content).hexdigest()).write_bytes(content)
                pins[name] = {**FILE, "url": USD_BASE + name, "sha256": sha256(content).hexdigest()}
            geom = {
                **USD_DRAWN,
                "visual": pins["asset.usda"],
                "layers": [pins["payloads/geo.usda"]],
                "textures": [pins["textures/albedo.png"]],
            }
            pieces = prepare_workcell.visual_mesh(geom, cache)
            self.assertEqual([p[3] is not None for p in pieces], [False, True])
            self.assertEqual(pieces[1][3][:8], prepare_workcell.PNG_SIGNATURE)
            with self.assertRaisesRegex(ValueError, r"pin the textures the stage uses: missing \['textures/albedo.png'\]"):
                prepare_workcell.visual_mesh({**geom, "textures": []}, cache)
            unused = {**pins["payloads/geo.usda"], "url": USD_BASE + "payloads/other.usda"}
            with self.assertRaisesRegex(ValueError, r"pin the layers .* unused \['payloads/other.usda'\]"):
                prepare_workcell.visual_mesh({**geom, "layers": [*geom["layers"], unused]}, cache)

    def test_usd_visuals_are_validated_where_the_catalog_enters(self):
        hidden = {"type": "box", "halfSizeM": [0.01, 0.01, 0.01], "drawn": False}
        base = {"massKg": 0.1, "friction": [0.7, 0.004, 0.0001], "color": "#ffffff", "credit": "a source"}
        layer = {**FILE, "url": USD_BASE + "payloads/geo.usda"}
        texture = {**FILE, "url": USD_BASE + "textures/albedo.png"}
        for geom, valid in (
            (USD_DRAWN, True),
            ({**USD_DRAWN, "prim": "/Root/Lid", "scale": 0.5, "triangles": 15000}, True),
            ({**USD_DRAWN, "triangles": 99}, False),
            ({**USD_DRAWN, "triangles": 1500.0}, False),
            ({**USD_DRAWN, "prim": "Root/Lid"}, False),
            ({**USD_DRAWN, "node": "lid"}, False),
            ({**USD_DRAWN, "texture": texture}, False),
            ({**USD_DRAWN, "collision": [FILE]}, False),
            ({key: value for key, value in USD_DRAWN.items() if key != "collides"}, False),
            ({key: value for key, value in USD_DRAWN.items() if key != "layers"}, False),
            ({**USD_DRAWN, "layers": layer}, False),
            ({**USD_DRAWN, "layers": [texture]}, False),
            ({**USD_DRAWN, "textures": [layer]}, False),
            ({**USD_DRAWN, "layers": [layer, layer]}, False),
            ({**USD_DRAWN, "layers": [{**layer, "url": "https://example.invalid/other/geo.usda"}]}, False),
            ({**USD_DRAWN, "layers": [{**layer, "url": USD_BASE + "../geo.usda"}]}, False),
            ({**USD_DRAWN, "visual": {**USD_DRAWN["visual"], "member": "asset.usda"}}, False),
        ):
            with tempfile.TemporaryDirectory() as directory:
                (Path(directory) / "pot.json").write_text(json.dumps({**base, "geoms": [hidden, geom]}))
                if valid:
                    prepare_workcell.read_catalog(Path(directory))
                    continue
                with self.assertRaisesRegex(ValueError, "Invalid catalog object pot.json"):
                    prepare_workcell.read_catalog(Path(directory))

    def test_a_drawn_mesh_simplifies_within_budget_keeping_seams_and_texture_coordinates(self):
        # A curved 41 x 41 grid in two texture islands that meet at x = 0, each island with its own copies of the seam
        # vertices, and texture coordinates that follow x and y.
        steps = np.linspace(-0.05, 0.05, 41)
        x, y = np.meshgrid(steps, steps)
        surface = np.c_[x.ravel(), y.ravel(), 0.2 * (x.ravel() ** 2 + 0.5 * y.ravel() ** 2)]
        cells = [(i * 41 + j, i * 41 + j + 1, (i + 1) * 41 + j + 1, (i + 1) * 41 + j) for i in range(40) for j in range(40)]
        points, faces = [], []
        for left in (True, False):
            keep = [c for c in cells if (surface[c[0], 0] < -1e-9) == left]
            used = np.unique(np.array(keep))
            index = {v: k + len(points) for k, v in enumerate(used)}
            points += list(surface[used])
            faces += [[index[a], index[b], index[c]] for a, b, c, d in keep] + [[index[a], index[c], index[d]] for a, b, c, d in keep]
        points, faces = np.array(points), np.array(faces, dtype=np.int32)
        uv = points[:, :2] * 10
        moved, kept, coords = prepare_workcell.simplify_drawn(points, faces, uv, 400)
        self.assertLessEqual(len(kept), 400)
        # The seam and the outer border stay where they were, so the two islands still meet without a crack.
        seam = np.abs(points[:, 0]) < 1e-9
        self.assertTrue(all(np.min(np.linalg.norm(moved - q, axis=1)) < 1e-12 for q in points[seam]))
        # A vertex takes the texture coordinates of its nearest point on the original surface.
        self.assertLess(np.abs(coords - moved[:, :2] * 10).max(), 1e-3)
        # Within budget, a piece is left as it is.
        self.assertIs(prepare_workcell.simplify_drawn(points, faces, uv, 10000)[1], faces)

    def test_textures_decode_as_written_and_halve_to_the_limit(self):
        rng = np.random.default_rng(3)
        image = rng.integers(0, 256, (64, 32, 3), dtype=np.uint8)
        image[:, :16] = image[:, :16] // 8  # Smooth areas take other PNG filters than noise does.

        def decode(png):
            m = mujoco.MjModel.from_xml_string(
                '<mujoco><asset><texture name="t" type="2d" file="t.png"/></asset></mujoco>', {"t.png": png}
            )
            return m.tex_data.reshape(m.tex_height[0], m.tex_width[0], 3)

        png = prepare_workcell.encode_png(image)
        self.assertTrue(np.array_equal(decode(png), image))
        self.assertEqual(prepare_workcell.texture_png(png, "t", 1), png)
        # At 8000 pixels per meter a 4 mm mesh keeps at most 32 pixels a side.
        half = decode(prepare_workcell.texture_png(png, "t", 0.004))
        self.assertEqual(half.shape, (32, 16, 3))
        self.assertEqual(int(half[0, 0, 0]), round(image[:2, :2, 0].mean()))
        with self.assertRaisesRegex(ValueError, "expected a PNG"):
            prepare_workcell.texture_png(b"GIF89a", "t", 1)

    def test_oss_v4_endpoint_and_signature(self):
        from datetime import datetime, timezone

        url = "https://example-bucket.oss-cn-beijing.aliyuncs.com/ymir/objects/apple/v1/asset.usd"
        self.assertIsNone(prepare_workcell.oss_endpoint_info("https://huggingface.co/datasets/foo/bar"))
        info = prepare_workcell.oss_endpoint_info(url)
        self.assertEqual(info, (url, "example-bucket", "cn-beijing", "example-bucket.oss-cn-beijing.aliyuncs.com"))
        old = os.environ.get("YMIR_OSS_INTERNAL_REGION")
        os.environ["YMIR_OSS_INTERNAL_REGION"] = "cn-beijing"
        try:
            internal = prepare_workcell.oss_endpoint_info(url)
            self.assertEqual(
                internal,
                (
                    "https://example-bucket.oss-cn-beijing-internal.aliyuncs.com/ymir/objects/apple/v1/asset.usd",
                    "example-bucket",
                    "cn-beijing",
                    "example-bucket.oss-cn-beijing-internal.aliyuncs.com",
                ),
            )
        finally:
            if old is None:
                os.environ.pop("YMIR_OSS_INTERNAL_REGION", None)
            else:
                os.environ["YMIR_OSS_INTERNAL_REGION"] = old
        now = datetime(2026, 12, 26, 6, 0, 0, tzinfo=timezone.utc)
        headers = prepare_workcell.sign_oss_v4(
            url,
            "example-bucket",
            "cn-beijing",
            "example-bucket.oss-cn-beijing.aliyuncs.com",
            method="GET",
            credentials=("test-ak", "test-sk", "test-sts"),
            now=now,
        )
        self.assertEqual(headers["x-oss-date"], "20261226T060000Z")
        self.assertEqual(headers["x-oss-content-sha256"], "UNSIGNED-PAYLOAD")
        self.assertEqual(headers["x-oss-security-token"], "test-sts")
        self.assertRegex(
            headers["Authorization"],
            r"^OSS4-HMAC-SHA256 Credential=test-ak/20261226/cn-beijing/oss/aliyun_v4_request,AdditionalHeaders=host,Signature=[0-9a-f]{64}$",
        )

    def test_batched_libraries_skip_unchanged_inputs_and_restore_missing_objects(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            first, second = root / "first", root / "second"
            block = (prepare_workcell.CATALOG / "blue_block.json").read_text()
            for directory in [first, second]:
                directory.mkdir()
                (directory / f"{directory.name}.json").write_text(block)
            args = [
                "prepare_assets.py", "--output", str(root), "--object-cache", str(root / "cache"),
                "--batch", f"{first}:first", "--batch", f"{second}:second",
            ]
            with (
                mock.patch.object(sys, "argv", args),
                mock.patch("builtins.print"),
                mock.patch.object(prepare_workcell, "publish_library", wraps=prepare_workcell.publish_library) as publish,
            ):
                prepare_assets.main()
                self.assertEqual(publish.call_count, 2)
                publish.reset_mock()
                prepare_assets.main()
                publish.assert_not_called()
                (first / "first.json").write_text(json.dumps({**json.loads(block), "massKg": 0.75}))
                prepare_assets.main()
                self.assertEqual([call.args[1] for call in publish.call_args_list], ["first"])
                index = json.loads((root / "libraries.json").read_text())
                part = root / index["second"]["packageSha256"] / "objects/second.bin"
                part.unlink()
                prepare_assets.main()
                self.assertTrue(part.is_file())
                self.assertEqual([call.args[1] for call in publish.call_args_list], ["first", "second"])

    def test_selective_catalog_and_prepare_assets_only_task_merge(self):
        import subprocess, sys

        block = {
            "massKg": 0.1,
            "friction": [0.7, 0.004, 0.0001],
            "color": "#336699",
            "geoms": [{"type": "box", "halfSizeM": [0.02, 0.02, 0.02]}],
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            objs = root / "objects"
            objs.mkdir()
            for name in ("alpha", "beta", "gamma"):
                (objs / f"{name}.json").write_text(json.dumps(block))
            # Selective read_catalog filters cleanly and rejects unknown names.
            sub = prepare_workcell.read_catalog(objs, only=["beta", "alpha"])
            self.assertEqual([o["name"] for o in sub], ["alpha", "beta"])
            with self.assertRaisesRegex(ValueError, "Unknown catalog object missing"):
                prepare_workcell.read_catalog(objs, only=["missing"])

            # Task file referencing beta + an object from another library (blue_block) + a local base scene with gamma.
            base_scene = root / "base_scene.json"
            base_scene.write_text(json.dumps({"objects": [{"name": "gamma"}]}))
            task = root / "task.json"
            task.write_text(
                json.dumps(
                    {
                        "id": "demo",
                        "scene": {
                            "extends": "base_scene.json",
                            "objects": [{"name": "beta"}, {"name": "blue_block"}],
                        },
                    }
                )
            )
            self.assertEqual(prepare_workcell.task_object_names([task]), ["beta", "blue_block", "gamma"])
            # An instance of a catalog object under a name of its own references its asset, once.
            instances = root / "instances.json"
            instances.write_text(
                json.dumps(
                    {
                        "id": "instances",
                        "scene": {
                            "objects": [
                                {"name": "beta"},
                                {"name": "beta_2", "asset": "beta"},
                                {"name": "cube", "asset": "alpha", "color": "#00ff80"},
                            ]
                        },
                    }
                )
            )
            self.assertEqual(prepare_workcell.task_object_names([instances]), ["alpha", "beta"])

            out = root / "out"
            cache = root / "cache"
            script = Path(__file__).resolve().parents[1] / "scripts" / "prepare_assets.py"
            run = lambda *extra: json.loads(
                subprocess.check_output(
                    [sys.executable, str(script), "--assets", str(objs), "--id", "custom", "--output", str(out), "--object-cache", str(cache), *extra],
                    text=True,
                )
            )
            r1 = run("--only", "alpha")
            self.assertEqual(r1["objects"], 1)
            libs = json.loads((out / "libraries.json").read_text())
            self.assertEqual(sorted(libs["custom"]["objectParts"]), ["alpha"])
            r2 = run("--task", str(task), "--merge")
            self.assertEqual(r2["objects"], 3)
            libs = json.loads((out / "libraries.json").read_text())
            self.assertEqual(sorted(libs["custom"]["objectParts"]), ["alpha", "beta", "gamma"])

    def test_asset_mirror_serves_by_sha256_and_falls_back_on_404(self):
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        payload_a = b"mirrored-asset-bytes"
        sha_a = prepare_workcell.sha256(payload_a).hexdigest()
        payload_b = b"upstream-only-bytes"
        sha_b = prepare_workcell.sha256(payload_b).hexdigest()
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append(self.path)
                if self.path == f"/mirror/{sha_a}":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(payload_a)
                elif self.path == "/upstream/b.bin":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(payload_b)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        old = os.environ.get("YMIR_ASSET_MIRROR")
        os.environ["YMIR_ASSET_MIRROR"] = f"http://localhost:{port}/mirror"
        try:
            with tempfile.TemporaryDirectory() as td:
                cache = Path(td)
                # Mirror hit serves directly without touching upstream.
                got_a = prepare_workcell.fetch({"url": f"http://127.0.0.1:{port}/upstream/a.bin", "sha256": sha_a}, cache)
                self.assertEqual(got_a, payload_a)
                # Mirror 404 falls back cleanly to upstream.
                got_b = prepare_workcell.fetch({"url": f"http://127.0.0.1:{port}/upstream/b.bin", "sha256": sha_b}, cache)
                self.assertEqual(got_b, payload_b)
            self.assertEqual(seen, [f"/mirror/{sha_a}", f"/mirror/{sha_b}", "/upstream/b.bin"])
        finally:
            server.shutdown()
            server.server_close()
            if old is None:
                os.environ.pop("YMIR_ASSET_MIRROR", None)
            else:
                os.environ["YMIR_ASSET_MIRROR"] = old




if __name__ == "__main__":
    unittest.main()
