"""Checks of the robot settings and environment geometry where the workcell build reads them."""

import json
import os
import re
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_workcell  # noqa: E402

# The repository's default workcell profile and the robot description it names.
PROFILE = prepare_workcell.read_profile()
ROBOT = PROFILE["robot"]
ENVIRONMENT = prepare_workcell.SCENES / "workstation.json"
READERS = {
    ROBOT: prepare_workcell.read_robot,
    ENVIRONMENT: prepare_workcell.read_ground,
}
REMOVED = object()


class Finishes(unittest.TestCase):
    MODEL = """<mujoco><worldbody>
      <geom name="arm_visual_0" size="0.1"/>
      <geom name="hand_visual_0" size="0.1" rgba="0.2 0.2 0.2 1"/>
      <geom name="arm_collision_0" size="0.1" group="3" rgba="0 0 0 0"/>
      <geom name="floor" type="plane" size="1 1 0.1"/>
    </worldbody></mujoco>"""
    KINDS = {"paint": {"color": "#336699", "roughness": 0.4, "metallic": 0}, "alloy": {"roughness": 0.3, "metallic": 0.7}}

    def finishes(self, parts):
        model = mujoco.MjModel.from_xml_string(self.MODEL)
        return prepare_workcell.part_finishes(model, {"kinds": self.KINDS, "parts": parts}, {"floor"})

    def test_each_drawn_geom_of_the_robot_takes_the_first_finish_that_names_it(self):
        kinds, finished, _ = self.finishes([["^arm_", "paint"], ["_visual_", "alloy"]])
        self.assertEqual(kinds, [{"color": [0.2, 0.4, 0.6], "roughness": 0.4, "metallic": 0}, {"roughness": 0.3, "metallic": 0.7}])
        # The colliding geom and the scene's floor take none.
        self.assertEqual(finished, [[0, 0], [1, 1]])

    def test_a_drawn_geom_without_a_finish_and_a_pattern_without_a_geom_fail_the_build(self):
        with self.assertRaisesRegex(ValueError, "gives hand_visual_0 no finish"):
            self.finishes([["^arm_", "paint"]])
        with self.assertRaisesRegex(ValueError, r"match no drawn geom: \['\^wrist_'\]"):
            self.finishes([["^arm_", "paint"], ["^wrist_", "alloy"], ["_visual_", "alloy"]])

    def test_a_part_names_a_finish_the_description_has(self):
        document = json.loads(ROBOT.read_text())
        document["finishes"]["parts"][0][1] = "chrome"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ROBOT.name
            path.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, "names an unknown finish chrome"):
                prepare_workcell.read_robot(path)


class Drawn(unittest.TestCase):
    # An upper arm, and a forearm on a hinge about the vertical line through (1, 0, 0).
    MODEL = """<mujoco><worldbody>
      <geom name="floor" type="plane" size="1 1 0.1"/>
      <body name="upper"><geom name="upper_visual_0" size="0.1" pos="0.5 0 0"/>
        <body name="fore" pos="1 0 0"><joint name="elbow" axis="0 0 1"/>
          <geom name="fore_visual_0" size="0.1" pos="0.5 0 0"/>
          <geom name="fore_collision_0" size="0.1" group="3"/>
        </body>
      </body>
    </worldbody></mujoco>"""
    KINDS = {
        "paint": {"roughness": 0.4, "metallic": 0},
        "cloth": {"color": "#0d0d0d", "roughness": 0.9, "metallic": 0, "normalMap": "weave"},
    }

    def drawn(self, pose_deg=30.0):
        """A sleeve over the forearm, bound to both links with the elbow at 30 degrees, and a badge on the upper arm, all
        in the frames of the links."""
        model = mujoco.MjModel.from_xml_string(self.MODEL)
        data = mujoco.MjData(model)
        data.qpos[0] = np.radians(30.0)
        mujoco.mj_kinematics(model, data)
        bind = []
        for name in ("upper", "fore"):
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = data.body(name).xmat.reshape(3, 3), data.body(name).xpos
            bind.append(np.linalg.inv(pose))
        triangle = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        mesh = {"vertices": triangle, "normals": np.tile([0, 0, 1], (3, 1)).astype(np.float32), "faces": np.array([[0, 1, 2]])}
        sleeve = {
            **mesh,
            "bones": np.array(["upper_visual_0", "fore_visual_0"]),
            "bind": np.array(bind),
            "covers": np.array(["fore_visual_0"]),
            "uvs": np.zeros((3, 2), dtype=np.float32),
            "influences": np.array([[0, 1, 0, 0]] * 3),
            "weights": np.array([[0.5, 0.5, 0, 0]] * 3, dtype=np.float32),
        }
        return model, {
            "pose": {"elbow": pose_deg},
            "skins": {"sleeve": sleeve},
            "parts": {"badge": {**mesh, "on": np.array("upper_visual_0")}},
            "maps": {"weave": np.zeros((2, 2, 4), dtype=np.uint8)},
        }

    def test_skins_and_parts_name_the_models_geoms_and_take_finishes_by_name(self):
        model, drawn = self.drawn()
        placed = prepare_workcell.place_drawn(model, drawn)
        upper, fore = model.geom("upper_visual_0").id, model.geom("fore_visual_0").id
        self.assertEqual((placed["covered"], placed["skins"]["sleeve"]["bones"], placed["parts"]["badge"]["on"]), ([fore], [upper, fore], upper))
        # A bind row is a position and a row-major rotation: the upper arm's geom is unturned, 0.5 m along x.
        self.assertTrue(np.allclose(placed["skins"]["sleeve"]["bind"][0], [-0.5, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]))
        self.assertTrue(np.allclose(placed["parts"]["badge"]["vertices"], drawn["parts"]["badge"]["vertices"] - [0.5, 0, 0]))
        finishes = {"kinds": self.KINDS, "parts": [["^sleeve$", "cloth"], ["", "paint"]]}
        kinds, finished, named = prepare_workcell.part_finishes(model, finishes, {"floor"}, placed)
        # The forearm lies under the sleeve and takes no finish. The sleeve's names its map by position.
        self.assertEqual((finished, named), ([[upper, 0]], {"sleeve": 1, "badge": 0}))
        self.assertEqual(kinds[1], {"color": [13 / 255] * 3, "roughness": 0.9, "metallic": 0, "normalMap": 0})

    def test_what_is_drawn_stays_in_place_when_the_drawn_meshes_simplify_to_other_frames(self):
        # A drawn mesh's geom lies along the principal axes of the simplified mesh, and the simplification differs
        # between machines: the left wrist's geom came out 2.4 degrees and 1.7 mm elsewhere on arm64 than on x86-64.
        def world(model, drawn, elbow_deg):
            """The sleeve's vertices as each bone's geom places them, and the badge's vertices and normals."""
            placed = prepare_workcell.place_drawn(model, drawn)
            data = mujoco.MjData(model)
            data.qpos[0] = np.radians(elbow_deg)
            mujoco.mj_kinematics(model, data)

            def put(geom, points, shift=1):
                return points @ data.geom_xmat[geom].reshape(3, 3).T + shift * data.geom_xpos[geom]

            sleeve, badge = placed["skins"]["sleeve"], placed["parts"]["badge"]
            binds = [(np.array(row[:3]), np.array(row[3:]).reshape(3, 3)) for row in sleeve["bind"]]
            skin = [put(bone, sleeve["vertices"] @ turn.T + at) for bone, (at, turn) in zip(sleeve["bones"], binds)]
            return np.array([*skin, put(badge["on"], badge["vertices"]), put(badge["on"], badge["normals"], 0)])

        model, drawn = self.drawn()
        spec = mujoco.MjSpec.from_string(self.MODEL)
        half = np.radians(2.4) / 2
        for name, axis, shift in (("upper_visual_0", [0.6, 0, 0.8], [1.7e-3, 0, 0]), ("fore_visual_0", [0, 1, 0], [0, -1e-3, 1.4e-3])):
            geom = spec.geom(name)
            geom.quat = [np.cos(half), *(np.sin(half) * np.array(axis))]
            geom.pos = geom.pos + shift
        moved = spec.compile()
        self.assertGreater(np.abs(moved.geom_quat - model.geom_quat).max(), 0.01)
        np.testing.assert_array_equal(moved.body_pos, model.body_pos)
        np.testing.assert_array_equal(moved.body_quat, model.body_quat)
        for elbow_deg in (30.0, 75.0):
            with self.subTest(elbow_deg=elbow_deg):
                before = world(model, drawn, elbow_deg)
                self.assertLess(np.abs(world(moved, drawn, elbow_deg) - before).max(), 1e-6)
        # At the bind pose every bone places the sleeve where the file states it.
        np.testing.assert_allclose(world(moved, drawn, 30.0)[:2], [drawn["skins"]["sleeve"]["vertices"]] * 2, atol=1e-6)

    def test_a_skin_bound_at_another_pose_or_to_another_robot_fails_the_build(self):
        model, drawn = self.drawn(pose_deg=0.0)
        with self.assertRaisesRegex(ValueError, "The skin sleeve is not bound to this robot"):
            prepare_workcell.place_drawn(model, drawn)
        model, drawn = self.drawn()
        drawn["parts"]["badge"]["on"] = np.array("wrist_visual_0")
        with self.assertRaisesRegex(ValueError, "badge names a geom the robot does not have: wrist_visual_0"):
            prepare_workcell.place_drawn(model, drawn)
        model, drawn = self.drawn()
        drawn["skins"]["sleeve"]["covers"] = np.array(["fore_collision_0"])
        with self.assertRaisesRegex(ValueError, "covers a geom that is not drawn: fore_collision_0"):
            prepare_workcell.place_drawn(model, drawn)

    def test_the_tracked_parts_are_whole_and_a_broken_file_is_refused(self):
        stated = prepare_workcell.read_robot()["drawn"]
        drawn = prepare_workcell.read_drawn(stated)
        self.assertEqual((sorted(drawn["skins"]), len(drawn["parts"]), list(drawn["maps"])), (["l_glove", "r_glove"], 22, ["knit"]))
        self.assertEqual(drawn["maps"]["knit"].shape[2], 4)
        source = prepare_workcell.resolve_asset(stated["parts"], [PROFILE["directory"], prepare_workcell.ASSETS])
        with np.load(source) as file:
            arrays = {key: file[key] for key in file.files}
        # A vertex whose weights do not sum to one.
        arrays["skin/l_glove/weights"] = arrays["skin/l_glove/weights"] * 0.5
        with tempfile.TemporaryDirectory() as directory:
            np.savez(Path(directory) / "parts.npz", **arrays)
            with self.assertRaisesRegex(ValueError, r"Invalid drawn parts in parts.npz: .*\['l_glove'\]"):
                prepare_workcell.read_drawn({"parts": "parts.npz", "maps": {}}, Path(directory))
            # A file from before the format was stated gives its poses in the frames of the drawn geoms.
            del arrays["format"]
            np.savez(Path(directory) / "parts.npz", **arrays)
            with self.assertRaisesRegex(ValueError, "expected ymir-drawn@1, not a file that states no format"):
                prepare_workcell.read_drawn({"parts": "parts.npz", "maps": {}}, Path(directory))


class Settings(unittest.TestCase):
    def test_tracked_files_are_accepted(self):
        for read in READERS.values():
            read()

    def test_station_packages_match_their_digests(self):
        directory = prepare_workcell.ROOT / os.environ.get("YMIR_WORKCELL_DIR", "artifacts/workcell")
        stations = json.loads((directory / "stations.json").read_text())
        installation = PROFILE["installation"]
        checked = set()
        for name in installation["stations"]:
            with self.subTest(station=name):
                manifest = stations[name]
                self.assertEqual(manifest["archiveSha256"], installation["archiveSha256"])
                digest = manifest["packageSha256"]
                self.assertRegex(digest, r"^[0-9a-f]{64}$")
                if digest not in checked:
                    self.assertEqual(prepare_workcell.package_digest(directory / digest), digest)
                    checked.add(digest)

    def test_malformed_fields_are_refused_by_file_and_field(self):
        for source, field, value in (
            (ROBOT, "arm.servo.stiffnessNmPerRad", [400.0] * 6),
            (ROBOT, "arm.controlLimits.positionJointLimitsDeg", [[145.0, -60.0]] * 7),
            (ROBOT, "hand.tracker.profile.execution.commandHz", "250"),
            # A missing or unknown key is reported against the group that holds it.
            (ROBOT, "hand.tracker.source", REMOVED),
            (ROBOT, "finishes.kinds", {"paint": {"roughness": 1.2, "metallic": 0}}),
            (ROBOT, "finishes.kinds", {"paint": {"color": "white", "roughness": 0.4, "metallic": 0}}),
            (ROBOT, "finishes.parts", [["^AR5", "arm_paint", "extra"]]),
            (ROBOT, "drawn.maps", {"knit": 3}),
            (ENVIRONMENT, "surfaces.0.halfSizeM", [0.42, -0.62]),
            # The work surface has its own entry, so no fixture takes its name.
            (
                ENVIRONMENT,
                "fixtures",
                [{"name": "table_top", "type": "box", "posM": [0, 0, 0], "halfSizeM": [1, 1, 1], "rgba": [0, 0, 0, 1]}],
            ),
        ):
            document = json.loads(source.read_text())
            *groups, key = field.split(".")
            group = document
            for name in groups:
                group = group[int(name) if name.isdigit() else name]
            if value is REMOVED:
                del group[key]
                field = ".".join(groups)
            else:
                group[key] = value
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / source.name
                path.write_text(json.dumps(document))
                with self.assertRaisesRegex(
                    ValueError,
                    f"^Invalid {re.escape(field)} in {re.escape(str(path))}: expected",
                ):
                    READERS[source](path)


class Environments(unittest.TestCase):
    def scene(self, path):
        document = ET.Element("mujoco")
        bodies = prepare_workcell.environment_bodies(prepare_workcell.read_ground(path))
        ET.SubElement(document, "worldbody").extend(bodies)
        return bodies, mujoco.MjModel.from_xml_string(ET.tostring(document, encoding="unicode"))

    def test_the_table_stands_in_the_environment_body(self):
        bodies, model = self.scene(ENVIRONMENT)
        self.assertEqual([b.get("name") for b in bodies], ["environment"])
        self.assertEqual((model.nmocap, model.geom("table_top").bodyid[0]), (0, model.body("environment").id))


if __name__ == "__main__":
    unittest.main()
