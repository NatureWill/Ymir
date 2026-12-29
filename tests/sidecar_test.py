"""Checks of the scenes the physics sidecar composes: any number of instances of one catalog object, each under a
name of its own, as src/physics/mujoco.ts composes them for the host's own world."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import physics_sidecar as sidecar  # noqa: E402

DOCUMENTS = json.loads((Path(__file__).resolve().parent / "fixtures" / "instance-documents.json").read_text())

ROBOT = '<mujoco model="robot"><compiler angle="radian"/><option timestep="0.0016666666666666668" impratio="1"/></mujoco>'
GROUND = (
    '<worldbody><body name="environment"><geom name="table_top" type="box" pos="0 0 -0.01" size="1 1 0.01" '
    'contype="1" conaffinity="3"/></body></worldbody>'
)
# A block in a finish, whose document brings a material, and a box with a sprung cap that a seam holds down.
BLOCK = """<?xml version='1.0' encoding='utf-8'?>
<mujoco model="block">
  <asset>
    <material name="object_block_finish" roughness="0.5" metallic="0.0" />
  </asset>
  <worldbody>
    <body name="block" pos="0 0 1000">
      <freejoint name="block_free" />
      <geom name="block_0" mass="0.1" contype="1" conaffinity="3" type="box" size="0.025 0.025 0.025" rgba="0.8 0.2 0.2 1" material="object_block_finish" />
      <geom name="block_1" mass="0" contype="0" conaffinity="0" type="box" size="0.02 0.02 0.026" group="3" rgba="0 0 0 0" />
    </body>
  </worldbody>
</mujoco>"""
BUTTON = """<?xml version='1.0' encoding='utf-8'?>
<mujoco model="button">
  <worldbody>
    <body name="button" pos="0 0 1000">
      <freejoint name="button_free" />
      <geom name="button_0" mass="0.3" contype="1" conaffinity="3" type="box" size="0.04 0.04 0.02" rgba="0.2 0.2 0.2 1" />
      <body name="button_cap" pos="0 0 0.02">
        <joint name="button_cap" type="slide" axis="0 0 1" pos="0 0 0" range="-0.008 0.02" limited="true" stiffness="20" springref="0.02" damping="0.5" />
        <geom name="button_cap_0" mass="0.01" contype="1" conaffinity="3" type="cylinder" size="0.015 0.006" pos="0 0 0.006" rgba="0.8 0.1 0.2 1" />
      </body>
    </body>
  </worldbody>
  <equality>
    <connect name="button_seam_0" body1="button_cap" body2="button" anchor="0 0 0" solref="0.005 1" />
  </equality>
</mujoco>"""
SPEC = {
    "engine": mujoco.mj_versionString(),
    "physicsHz": 600,
    "solver": {"impratio": 1},
    "joints": [],
    "objects": [
        {"name": "block", "massKg": 0.1, "color": "#cc3333", "affordances": {"handle": ["block_0"]}},
        {
            "name": "button",
            "massKg": 0.31,
            "color": "#333333",
            "joints": [{"name": "cap", "kind": "slide", "range": [-0.008, 0.02]}],
            "sites": [
                {"name": "head", "part": "cap", "posM": [-0.01, 0, 0]},
                {"name": "tail", "part": "cap", "posM": [0.01, 0, 0]},
            ],
            "seam": {
                "parts": ["cap", "base"],
                "line": ["head", "tail"],
                "cells": 1,
                "reachM": 0.006,
                "minLoadN": 0.5,
                "toughnessJPerM": 1,
            },
        },
    ],
}
PARTS = {"robot.xml": ROBOT.encode(), "objects/block.xml": BLOCK.encode(), "objects/button.xml": BUTTON.encode()}


def start(name, x, y, z, joints=None):
    return {"name": name, "pose": [x, y, z, 1.0, 0.0, 0.0, 0.0], **({"joints": joints} if joints else {})}


class InstanceDocuments(unittest.TestCase):
    def test_each_document_is_the_one_the_host_writes(self):
        xml = DOCUMENTS["xml"]
        for case in DOCUMENTS["cases"]:
            with self.subTest(case["title"]):
                made = sidecar.instance_document(
                    xml, case["asset"], case["name"], case["includeAssets"], case.get("color")
                )
                self.assertEqual(made, case["expected"])

    def test_the_catalog_object_under_its_own_name_keeps_its_document(self):
        xml = DOCUMENTS["xml"]
        self.assertEqual(sidecar.instance_document(xml, "cup", "cup", True), xml)
        later = sidecar.instance_document(xml, "cup", "mug_2", False, "#00ff80")
        self.assertNotIn("<asset", later)
        # The meshes and materials a geom draws keep their names, and a name that only begins like the asset's too.
        self.assertIn('mesh="object_cup_0_visual" material="object_cup_0_visual" rgba="1 1 1 1"', later)
        self.assertIn('name="cupboard"', later)
        self.assertIn('<connect name="mug_2_seam_0" body1="mug_2_lid" body2="mug_2"', later)
        self.assertIn('group="3" rgba="0 1 0.501961 0"', later)
        self.assertIn('rgba="0 1 0.501961 0.5"', later)

    def test_a_scene_names_each_object_once_and_an_instance_by_its_asset(self):
        refs = sidecar.scene_refs(["block", {"name": "block_2", "asset": "block", "color": "#00FF80"}, {"name": "cap"}])
        self.assertEqual(
            refs,
            [
                {"name": "block", "asset": "block", "color": None},
                {"name": "block_2", "asset": "block", "color": "#00FF80"},
                {"name": "cap", "asset": "cap", "color": None},
            ],
        )
        for refused in (
            ["block", "block"],
            [{"name": "twin", "asset": "block"}, {"name": "twin", "asset": "button"}],
            [{"name": "Block", "asset": "block"}],
            [{"name": "block_2", "asset": "block", "color": "green"}],
            [{"name": "block_2", "asset": "block", "color": "#00ff80\n"}],
            [{"asset": "block"}],
            [7],
        ):
            with self.subTest(refused), self.assertRaisesRegex(ValueError, "Unknown or repeated workcell object"):
                sidecar.scene_refs(refused)

    def test_an_instance_has_its_assets_entry_under_its_own_name(self):
        block = SPEC["objects"][0]
        self.assertIs(sidecar.instance_entry(block, {"name": "block", "asset": "block", "color": None}), block)
        self.assertEqual(
            sidecar.instance_entry(block, {"name": "block_2", "asset": "block", "color": "#00ff80"}),
            {"name": "block_2", "massKg": 0.1, "color": "#00ff80", "affordances": {"handle": ["block_2_0"]}},
        )
        self.assertEqual(
            sidecar.instance_entry(block, {"name": "brick", "asset": "block", "color": None})["color"], "#cc3333"
        )
        self.assertEqual(block["affordances"], {"handle": ["block_0"]})


class InstanceScenes(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.engine = sidecar.MujocoEngine(SPEC, PARTS, Path(self.directory.name) / "scenes")

    def rgba(self, geom):
        model = self.engine.model
        return [round(float(v), 6) for v in model.geom_rgba[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom)]]

    def test_several_instances_of_one_block_fall_apart_and_rest_in_their_own_colors(self):
        engine = self.engine
        objects = ["block", {"name": "block_2", "asset": "block"}, {"name": "green", "asset": "block", "color": "#00FF80"}]
        engine.scene(GROUND, objects)
        model = engine.model
        self.assertEqual([e["name"] for e in engine.entries], ["block", "block_2", "green"])
        self.assertEqual(model.nq, 21)
        # The model names the one material the block's document brings once.
        self.assertEqual(model.nmat, 1)
        self.assertEqual(self.rgba("block_0"), [0.8, 0.2, 0.2, 1.0])
        self.assertEqual(self.rgba("block_2_0"), [0.8, 0.2, 0.2, 1.0])
        self.assertEqual(self.rgba("green_0"), [0.0, 1.0, 0.501961, 1.0])
        # A shape that is not drawn stays so.
        self.assertEqual(self.rgba("green_1"), [0.0, 1.0, 0.501961, 0.0])
        engine.reset([start("block", 0, -0.2, 0.05), start("block_2", 0, 0, 0.05), start("green", 0, 0.2, 0.05)], [])
        for tick in range(1, 601):
            engine.step([], tick)
        state = engine.state()["objects"]
        self.assertEqual([[round(v, 3) for v in o["pose"][:2]] for o in state], [[0, -0.2], [0, 0], [0, 0.2]])
        for item in state:
            self.assertAlmostEqual(item["pose"][2], 0.025, places=3)
            self.assertTrue(item["table"])
            self.assertEqual(item["touching"], [])
        # One instance on another: each touches the other by its place in the scene.
        engine.reset([start("block", 0, 0, 0.0255), start("block_2", 0, 0, 0.0765), start("green", 0, 0.2, 0.0255)], [])
        for tick in range(1, 301):
            engine.step([], tick)
        lower, upper, apart = engine.state()["objects"]
        self.assertEqual((lower["touching"], upper["touching"], apart["touching"]), ([1], [0], []))
        self.assertFalse(upper["table"])

    def test_a_scene_compiles_once_for_the_same_names_assets_and_colors(self):
        engine = self.engine
        objects = ["block", {"name": "block_2", "asset": "block", "color": "#00ff80"}]
        engine.scene(GROUND, objects)
        model = engine.model
        engine.scene(GROUND, [{"name": "block", "asset": "block"}, {"name": "block_2", "asset": "block", "color": "#00ff80"}])
        self.assertIs(engine.model, model)
        engine.scene(GROUND, ["block", {"name": "block_2", "asset": "block", "color": "#00ff81"}])
        self.assertIsNot(engine.model, model)
        self.assertEqual(self.rgba("block_2_0"), [0.0, 1.0, 0.505882, 1.0])
        recolored = engine.model
        engine.scene(GROUND, ["block", {"name": "block_2", "asset": "button", "color": "#00ff81"}])
        self.assertIsNot(engine.model, recolored)
        # Names alone stay a scene of catalog objects, composed from the library's own documents.
        engine.scene(GROUND, ["block", "button"])
        self.assertEqual((engine.root / "scene.xml").read_text().count("__inst_"), 0)
        # The catalog object after another instance of it, and in another color, gets a document of its own.
        engine.scene(GROUND, [{"name": "first", "asset": "block"}, {"name": "block", "color": "#0000ff"}])
        scene = (engine.root / "scene.xml").read_text()
        self.assertIn('<include file="objects/__inst_first.xml"/><include file="objects/__inst_block.xml"/>', scene)
        self.assertIn("<asset>", (engine.root / "objects/__inst_first.xml").read_text())
        self.assertNotIn("<asset", (engine.root / "objects/__inst_block.xml").read_text())
        self.assertEqual(self.rgba("block_0"), [0.0, 0.0, 1.0, 1.0])
        self.assertEqual(self.rgba("first_0"), [0.8, 0.2, 0.2, 1.0])
        # The library's own document stays as it was written.
        self.assertEqual((engine.root / "objects/block.xml").read_text(), BLOCK)
        for refused in (["block", "block"], [{"name": "brick", "asset": "no_such_block"}], [{"name": "brick"}]):
            with self.subTest(refused), self.assertRaisesRegex(ValueError, "Unknown or repeated workcell object"):
                engine.scene(GROUND, refused)

    def test_instances_of_a_jointed_sealed_object_have_their_own_parts_and_seams(self):
        engine = self.engine
        engine.scene(GROUND, ["button", {"name": "knob", "asset": "button", "color": "#123456"}, "block"])
        model = engine.model
        button, knob, _ = engine.objects
        self.assertEqual([p["name"] for p in knob["parts"]], ["cap"])
        self.assertNotEqual(knob["parts"][0]["position"], button["parts"][0]["position"])
        # Each instance has the constraint of its own seam, between its own bodies.
        self.assertEqual(model.neq, 2)
        self.assertNotEqual(knob["seam"]["held"], button["seam"]["held"])
        self.assertNotEqual(knob["seam"]["bodies"], button["seam"]["bodies"])
        self.assertEqual(self.rgba("knob_0"), [0.070588, 0.203922, 0.337255, 1.0])
        self.assertEqual(self.rgba("knob_cap_0"), [0.070588, 0.203922, 0.337255, 1.0])
        self.assertEqual(self.rgba("button_cap_0"), [0.8, 0.1, 0.2, 1.0])
        engine.reset(
            [start("button", 0, -0.2, 0.0205), start("knob", 0, 0.2, 0.0205, {"cap": -0.004}), start("block", 0.3, 0, 0.0255)],
            [],
        )
        first = engine.state()["objects"]
        self.assertEqual([o.get("joints") for o in first], [[0.0], [-0.004], None])
        for tick in range(1, 301):
            engine.step([], tick)
        held, pressed, block = engine.state()["objects"]
        # The seam of each holds its cap down against the spring, whole.
        self.assertLess(abs(held["joints"][0]), 0.002)
        self.assertLess(abs(pressed["joints"][0]), 0.002)
        self.assertEqual((held["rupture"], pressed["rupture"]), ([0.0], [0.0]))
        self.assertNotIn("rupture", block)
        # Let go of one seam only: that cap springs up, and the other stays held.
        engine.data.eq_active[knob["seam"]["held"][0]] = 0
        for tick in range(301, 901):
            engine.step([], tick)
        held, released, _ = engine.state()["objects"]
        self.assertLess(abs(held["joints"][0]), 0.002)
        self.assertGreater(released["joints"][0], 0.01)


if __name__ == "__main__":
    unittest.main()
