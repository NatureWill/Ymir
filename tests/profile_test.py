"""Checks of workcell profiles, and of what a robot description may state beside the settings every robot has."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
from hashlib import sha256
from math import radians
from pathlib import Path
from unittest import mock

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_workcell  # noqa: E402

DEFAULT = "rokae-wuji-20261124"
PROFILE = prepare_workcell.read_profile()


def variant(directory, name="bench-variant", **changes):
    """A profile in a directory of its own that names the repository's hardware by absolute paths."""
    home = Path(directory) / name
    home.mkdir(parents=True)
    stated = {
        "name": name,
        "id": "rokae-wuji@1",
        "archive": str(PROFILE["archive"]),
        "archiveSha256": PROFILE["archiveSha256"],
        "robot": str(PROFILE["robot"]),
        "notices": str(PROFILE["notices"]),
        "scene": "workstation",
        "library": "objects",
        "defaultStation": "bench",
        "stations": {"bench": {"mountHeightM": 0.4, "controller": "rokae-wuji-joint-pchip@1", "machineId": "cell-7"}},
        **changes,
    }
    (home / "profile.json").write_text(json.dumps({k: v for k, v in stated.items() if v is not None}))
    return home


class Profiles(unittest.TestCase):
    def test_the_default_profile_states_the_installation_the_hosts_run(self):
        self.assertEqual(json.loads((prepare_workcell.WORKCELLS / "default.json").read_text()), {"profile": DEFAULT})
        self.assertEqual((PROFILE["name"], PROFILE["directory"]), (DEFAULT, prepare_workcell.WORKCELLS / DEFAULT))
        self.assertEqual(
            PROFILE["installation"],
            {
                "id": "rokae-wuji@1",
                "archiveSha256": "300a88339ade052a0897353fbc9fa02a54f176f7f04b0f91ea707b9e2fee3d23",
                "scene": "workstation",
                "library": "objects",
                "stations": {"nominal": {"mountHeightM": 0.4, "controller": "rokae-wuji-joint-pchip@1"}},
                "defaultStation": "nominal",
                "defaultGloveGrip": "high",
                "tableLook": "wood095",
                "housing": {"mode": "always", "asset": "n001"},
                "trainingGeometrySha256": "b79a578beccccae0a23616c5a479b236d5856d700e904efc08f73900d4244d7e",
            },
        )
        for key in ("archive", "robot", "notices", "drawnParts", "trainingGeometry"):
            self.assertTrue(PROFILE[key].exists(), key)
        self.assertEqual((PROFILE["urdf"], PROFILE["torsoCollision"]), (prepare_workcell.DEFAULT_URDF, False))

    def test_a_profile_is_found_by_its_name_in_the_listed_directories_and_by_its_path(self):
        with tempfile.TemporaryDirectory() as directory:
            home = variant(directory).resolve()
            with self.assertRaisesRegex(ValueError, "Unknown workcell profile bench-variant"):
                prepare_workcell.read_profile("bench-variant")
            with mock.patch.dict(os.environ, {"YMIR_WORKCELL_PROFILES_DIR": f"{directory}:/nowhere"}):
                found = prepare_workcell.read_profile("bench-variant")
                # The repository's own profiles stay beside the listed ones.
                self.assertEqual(prepare_workcell.read_profile(DEFAULT)["name"], DEFAULT)
            self.assertEqual((found["path"], found["defaultStation"]), (home / "profile.json", "bench"))
            self.assertEqual(found["stations"]["bench"]["machineId"], "cell-7")
            self.assertNotIn("tableLook", found["installation"])
            for reference in (home, home / "profile.json"):
                self.assertEqual(prepare_workcell.read_profile(reference)["name"], "bench-variant")
            with mock.patch.dict(os.environ, {"YMIR_WORKCELL_PROFILE": str(home)}):
                self.assertEqual(prepare_workcell.read_profile()["name"], "bench-variant")
                self.assertEqual(prepare_workcell.read_robot(), prepare_workcell.read_robot(PROFILE["robot"]))

    def test_the_stations_are_stated_in_the_profile_or_in_a_file_beside_it(self):
        with tempfile.TemporaryDirectory() as directory:
            home = variant(directory, stations="stations.json", defaultStation=None)
            (home / "stations.json").write_text(json.dumps({"nominal": {"mountHeightM": 0.4}}))
            self.assertEqual(prepare_workcell.read_profile(home)["stations"], {"nominal": {"mountHeightM": 0.4}})

    def test_malformed_profiles_are_refused_by_field(self):
        for field, value in (
            ("name", "another-name"),
            ("archiveSha256", "abc"),
            ("scene", "Work Station"),
            ("housing", {"mode": "sometimes"}),
            ("tableLook", "Wood 095"),
            ("archiveUrl", "ftp://example.com/archive.zip"),
            ("torsoCollision", "yes"),
        ):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                home = variant(directory)
                stated = json.loads((home / "profile.json").read_text())
                (home / "profile.json").write_text(json.dumps({**stated, field: value}))
                with self.assertRaisesRegex(ValueError, f"^Invalid {field} in .*profile.json: expected"):
                    prepare_workcell.read_profile(home)
        for changes, message in (
            ({"stations": {"bench": {"mountHeightM": -1}}}, "Invalid stations"),
            ({"stations": {"bench": {"mountHeightM": 0.4, "controller": ""}}}, "Invalid stations"),
            ({"defaultStation": "nominal"}, "expected the station nominal among bench"),
            ({"trainingGeometry": "geometry.json"}, "trainingGeometry and trainingGeometrySha256 together"),
            ({"robot": "missing.json"}, "Missing missing.json"),
        ):
            with self.subTest(changes=changes), tempfile.TemporaryDirectory() as directory:
                with self.assertRaisesRegex(ValueError, message):
                    prepare_workcell.read_profile(variant(directory, **changes))


class Capabilities(unittest.TestCase):
    def robot(self, change):
        """The default robot description with a change, read from a file of its own."""
        document = json.loads(PROFILE["robot"].read_text())
        change(document)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "robot.json"
            path.write_text(json.dumps(document))
            return prepare_workcell.read_robot(path)

    def test_the_default_description_states_its_cameras_and_none_of_the_optional_settings(self):
        robot = prepare_workcell.read_robot()
        self.assertEqual((robot["wristCameras"]["imageSize"], robot["tcanvas"]["width"], robot["tcanvas"]["height"]), ([864, 486], 448, 384))
        self.assertEqual(robot["wristCameras"]["left"]["bodyFromCamera"][12:], [0, 0, 0, 1])
        for group, key in (("hand", "collisionHulls"), ("hand", "fingertipContact")):
            self.assertNotIn(key, robot[group])
        for key in ("workspaceJointLimitsDeg", "softAvoidanceStartDeg"):
            self.assertNotIn(key, robot["arm"]["controlLimits"])
        # A description without its cameras is as valid as one with them.
        self.robot(lambda d: [d.pop(key) for key in ("wristCameras", "tcanvas")])

    def test_malformed_optional_settings_are_refused_by_field(self):
        for field, value in (
            ("arm.controlLimits.workspaceJointLimitsDeg", [[-10, 10]] * 6),
            ("arm.controlLimits.softAvoidanceStartDeg", [[10, -10]] * 7),
            ("hand.fingertipContact", {"source": "measured", "solref": [0.01], "solimp": [0.9, 0.95, 0.001]}),
            ("hand.collisionHulls", {"source": "computed"}),
            ("wristCameras.left.bodyFromCamera", [1.0] * 16),
            ("tcanvas.head.padY", -1),
            ("finishes.kinds", {"paint": {"roughness": 0.4, "metallic": 0, "map": 3}}),
        ):
            *groups, key = field.split(".")

            def change(document):
                group = document
                for name in groups:
                    group = group[name]
                group[key] = value

            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "^Invalid "):
                self.robot(change)
        with self.assertRaisesRegex(ValueError, "Invalid tcanvas .* within the canvas"):
            self.robot(lambda d: d["tcanvas"].update(height=300))
        with self.assertRaisesRegex(ValueError, "names an unknown map weave"):
            self.robot(lambda d: d["finishes"]["kinds"]["glove_knit"].update(map="weave"))

    def test_workspace_limits_narrow_the_admission_and_soft_avoidance_starts_inside_it(self):
        arm = json.loads(PROFILE["robot"].read_text())["arm"]
        joints = [{"name": f"left_joint{i}", "kind": "arm", "lower": -3.2, "upper": 3.2} for i in range(1, 8)]
        plain = prepare_workcell.arm_tracker(arm, joints)["admission"]
        self.assertEqual(set(plain), {"lowerRad", "upperRad", "coupled"})
        limits = arm["controlLimits"]
        limits["workspaceJointLimitsDeg"] = [None, [-90, 100], None, None, None, None, None]
        limits["softAvoidanceStartDeg"] = [None, [-80, 90], None, None, None, None, [-70, 70]]
        stated = prepare_workcell.arm_tracker(arm, joints)["admission"]
        self.assertEqual(stated["lowerRad"][0], plain["lowerRad"][0])
        self.assertEqual((stated["lowerRad"][1], stated["upperRad"][1]), (radians(-90), radians(100)))
        self.assertEqual(stated["softLowerRad"], [None, radians(-80), None, None, None, None, radians(-70)])
        self.assertEqual(stated["softUpperRad"], [None, radians(90), None, None, None, None, radians(70)])
        # The workspace never widens the envelope the control limits give.
        limits["workspaceJointLimitsDeg"][1] = [-400, 400]
        self.assertEqual(prepare_workcell.arm_tracker(arm, joints)["admission"]["lowerRad"][1], plain["lowerRad"][1])
        limits["softAvoidanceStartDeg"][6] = [-89, 89]
        with self.assertRaisesRegex(ValueError, "Soft avoidance of arm joint 7 starts outside its admitted travel"):
            prepare_workcell.arm_tracker(arm, joints)
        limits["workspaceJointLimitsDeg"][3] = [150, 160]
        with self.assertRaisesRegex(ValueError, "The workspace limits of arm joint 4 leave it no travel"):
            prepare_workcell.arm_tracker(arm, joints)

    def test_convex_pieces_are_read_from_any_file_of_the_hull_family(self):
        cube = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=np.float64)
        digest = "ab" * 32
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hulls.npz"
            for stated in ("ymir-hulls@1", "ymir-pieces@1"):
                np.savez(path, format=np.array(stated), metadata=np.array("{}"), **{f"hull/{digest}/0": cube, f"hull/{digest}/1": cube + 2})
                pieces = prepare_workcell.read_hulls(path)
                self.assertEqual(list(pieces), [digest])
                self.assertTrue(np.array_equal(pieces[digest][1], cube + 2))
            for stated, arrays, message in (
                ({}, {f"hull/{digest}/0": cube}, "a file that states no format"),
                ({"format": np.array("hulls@1")}, {f"hull/{digest}/0": cube}, "not hulls@1"),
                ({"format": np.array("ymir-hulls@1")}, {f"hull/{digest}/1": cube}, "are not numbered from 0"),
                ({"format": np.array("ymir-hulls@1")}, {f"hull/{digest}/0": cube[:3]}, "unexpected hull/"),
                ({"format": np.array("ymir-hulls@1")}, {"piece/0": cube}, "unexpected piece/0"),
            ):
                np.savez(path, **stated, **arrays)
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    prepare_workcell.read_hulls(path)

    def test_a_profile_with_the_optional_settings_compiles_through_the_same_build(self):
        with tempfile.TemporaryDirectory() as directory:
            # The collision mesh of one fingertip, cut into two convex pieces across its longest extent.
            with zipfile.ZipFile(PROFILE["archive"]) as archive:
                urdf = next(n for n in archive.namelist() if n.endswith(PROFILE["urdf"]))
                description = ET.fromstring(archive.read(urdf))
                link = description.find("link[@name='l_index_finger_distal']")
                reference = link.find("collision/geometry/mesh").attrib["filename"]
                member = os.path.normpath(os.path.join(os.path.dirname(urdf), reference))
                content = archive.read(member)
            faces = np.frombuffer(content, dtype=prepare_workcell.STL_FACE, offset=84)
            points = np.unique(faces["vertices"].reshape(-1, 3), axis=0).astype(np.float64)
            axis = int(np.argmax(np.ptp(points, axis=0)))
            cut = np.median(points[:, axis])
            digest = sha256(content).hexdigest()
            home = variant(directory, robot="robot.json", torsoCollision=True, sourceRevision="rev-7")
            np.savez(
                home / "hulls.npz",
                format=np.array("ymir-hulls@1"),
                metadata=np.array(json.dumps({"pieces": 2})),
                **{f"hull/{digest}/0": points[points[:, axis] <= cut], f"hull/{digest}/1": points[points[:, axis] >= cut]},
            )
            robot = json.loads(PROFILE["robot"].read_text())
            robot["hand"]["collisionHulls"] = {"source": "Two halves of one fingertip, for this check.", "hulls": "hulls.npz"}
            robot["hand"]["fingertipContact"] = {"source": "Chosen for this check.", "solref": [0.01, 1], "solimp": [0.9, 0.95, 0.002]}
            robot["arm"]["controlLimits"]["workspaceJointLimitsDeg"] = [None, [-100, 100], None, None, None, None, None]
            robot["arm"]["controlLimits"]["softAvoidanceStartDeg"] = [None, [-90, 90], None, None, None, None, None]
            (home / "robot.json").write_text(json.dumps(robot))
            output = Path(directory) / "workcell"
            script = prepare_workcell.ROOT / "scripts/prepare_workcell.py"
            run = subprocess.run(
                [sys.executable, str(script), "--profile", str(home / "profile.json"), "--output", str(output)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(json.loads(run.stdout)["profile"], "bench-variant")
            prepared = json.loads((output / "profile.json").read_text())
            self.assertEqual((prepared["name"], prepared["defaultStation"]), ("bench-variant", "bench"))
            self.assertFalse((output / prepare_workcell.TRAINING_GEOMETRY).exists())
            manifest = json.loads((output / "stations.json").read_text())["bench"]
            self.assertEqual(manifest, json.loads((output / "workcell.json").read_text()))
            self.assertEqual(manifest["station"], {"id": "bench", "mountHeightM": 0.4, "controller": "rokae-wuji-joint-pchip@1", "machineId": "cell-7"})
            self.assertEqual(manifest["sourceRevision"], "rev-7")
            self.assertEqual(manifest["wristCameras"]["left"]["body"], "AR5-5_08L-W4C6C11_link7")
            admission = manifest["armTracker"]["admission"]
            self.assertEqual((admission["lowerRad"][1], admission["softLowerRad"]), (radians(-100), [None, radians(-90), None, None, None, None, None]))
            # The package differs from the default one, and holds the pieces beside the whole fingertip's hull.
            default = json.loads((prepare_workcell.ROOT / os.environ.get("YMIR_WORKCELL_DIR", "artifacts/workcell") / "workcell.json").read_text())
            self.assertNotEqual(manifest["packageSha256"], default["packageSha256"])
            # Every mesh of that content collides as its pieces: each further piece is one more fingertip geom, named
            # after the first, and the other geoms keep their names.
            hand, before = manifest["hands"]["left"], default["hands"]["left"]
            added = set(hand["tips"]) - set(before["tips"])
            self.assertIn("l_index_finger_distal_collision_0_1", added)
            self.assertTrue(all(name.endswith("_distal_collision_0_1") for name in added), added)
            self.assertEqual(set(hand["tips"]) - added, set(before["tips"]))
            self.assertEqual(hand["palm"], before["palm"])
            # A mesh of other content collides as before.
            self.assertEqual(manifest["hands"]["right"], default["hands"]["right"])
            model = mujoco.MjModel.from_binary_path(str(output / manifest["modelFile"]))
            pieces = [model.geom(name) for name in ("l_index_finger_distal_collision_0", "l_index_finger_distal_collision_0_1")]
            cover = model.geom("l_index_finger_distal_collision_0_self")
            self.assertEqual(len({int(g.dataid[0]) for g in (*pieces, cover)}), 3)
            # The fingertips close a contact as stated, and the cover between the digits keeps its own.
            for geom in pieces:
                self.assertTrue(np.allclose(geom.solref, [0.01, 1]) and np.allclose(geom.solimp[:3], [0.9, 0.95, 0.002]))
            self.assertTrue(np.allclose(cover.solref, [0.025, 1]))
            self.assertFalse(np.allclose(model.geom("l_index_finger_proximal_collision_0").solref, [0.01, 1]))
            # The links an arm moves meet the torso, and not each other.
            torso = [g for g in range(model.ngeom) if model.geom_contype[g] & prepare_workcell.TORSO_CONTACT]
            self.assertTrue(torso)
            self.assertTrue(all(model.body(model.geom_bodyid[g]).name in prepare_workcell.TORSO_BODIES for g in torso))
            arm = model.geom("AR5-5_08L-W4C6C11_link3_collision_1")
            self.assertTrue(arm.conaffinity[0] & prepare_workcell.TORSO_CONTACT)
            self.assertFalse(arm.contype[0] & arm.conaffinity[0])


if __name__ == "__main__":
    unittest.main()
