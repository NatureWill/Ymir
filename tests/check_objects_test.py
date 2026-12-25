"""Checks of the comparison of what an object draws with what it collides with."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_objects  # noqa: E402

DRAWN = 'contype="0" conaffinity="0" group="1" mass="0" rgba="1 0 0 1"'
SOLID = 'contype="1" conaffinity="3" group="3" mass="0.1" rgba="0 0 0 0"'


def compare(geoms, name="thing"):
    with tempfile.TemporaryDirectory() as root:
        (Path(root) / "objects").mkdir()
        (Path(root) / "objects" / f"{name}.xml").write_text(
            f'<mujoco model="{name}"><worldbody><body name="{name}" pos="0 0 1000">{geoms}</body></worldbody></mujoco>'
        )
        return check_objects.compare(root, name)


class CheckObjects(unittest.TestCase):
    def test_a_drawing_lifted_off_its_collision_shape_is_found_both_ways(self):
        found = compare(
            f'<freejoint/><geom type="box" size="0.05 0.05 0.05" pos="0 0 0.01" {DRAWN}/>'
            f'<geom type="box" size="0.05 0.05 0.05" {SOLID}/>'
        )
        self.assertEqual(found["findings"], ["drawn_outside_solid", "solid_outside_drawn"])
        # The drawn top stands 1 cm above the collision shape, and the collision shape's bottom 1 cm below the drawing.
        self.assertAlmostEqual(found["drawnOutsideSolid"]["maxM"], 0.01, places=3)
        self.assertAlmostEqual(found["drawnOutsideSolid"]["atM"][2], 0.06, places=3)
        self.assertAlmostEqual(found["solidOutsideDrawn"]["maxM"], 0.01, places=3)
        self.assertAlmostEqual(found["solidOutsideDrawn"]["atM"][2], -0.05, places=3)
        self.assertAlmostEqual(found["drawnBoundsM"][1][2], 0.06, places=3)

    def test_convex_pieces_that_fill_a_drawing_leave_no_gap_where_they_meet(self):
        found = compare(
            f'<freejoint/><geom type="cylinder" size="0.04 0.05" {DRAWN}/>'
            f'<geom type="cylinder" size="0.04 0.025" pos="0 0 -0.025" {SOLID}/>'
            f'<geom type="cylinder" size="0.04 0.025" pos="0 0 0.025" {SOLID}/>'
        )
        self.assertEqual(found["findings"], [])
        self.assertLess(found["drawnOutsideSolid"]["maxM"], 0.0005)
        self.assertLess(found["solidOutsideDrawn"]["maxM"], 0.002)

    def test_a_filled_hollow_is_collision_beyond_the_drawing(self):
        # A drawn ring of four walls whose collision shape is the solid block.
        walls = "".join(
            f'<geom type="box" size="{sx} {sy} 0.03" pos="{x} {y} 0" {DRAWN}/>'
            for sx, sy, x, y in ((0.05, 0.005, 0, 0.045), (0.05, 0.005, 0, -0.045), (0.005, 0.05, 0.045, 0), (0.005, 0.05, -0.045, 0))
        )
        found = compare(f'<freejoint/>{walls}<geom type="box" size="0.05 0.05 0.03" {SOLID}/>')
        self.assertEqual(found["findings"], ["solid_outside_drawn"])
        self.assertGreater(found["solidOutsideDrawn"]["maxM"], 0.03)

    def test_a_marker_that_rises_is_found(self):
        marker = '<body name="{0}" mocap="true" pos="0 0 1000"><geom type="box" size="0.05 0.05 {1}" pos="0 0 {1}" contype="0" conaffinity="0" rgba="0 1 0 1"/></body>'

        def check(half):
            with tempfile.TemporaryDirectory() as root:
                (Path(root) / "objects").mkdir()
                (Path(root) / "objects" / "pad.xml").write_text(
                    f'<mujoco model="pad"><worldbody>{marker.format("pad", half)}</worldbody></mujoco>'
                )
                return check_objects.compare(root, "pad")

        self.assertEqual(check(0.003)["findings"], ["marker_stands_up"])
        self.assertEqual(check(0.0005), {**check(0.0005), "findings": [], "marker": True, "heightM": 0.001})


if __name__ == "__main__":
    unittest.main()
