"""Unit tests for the finger joint-angle math."""

import math
import unittest

from geometry import JOINT_NAMES, compute_angles


def chain_with_bend(joint_index: int, bend_deg: float, flip: bool = False):
    """Build a 5-point chain with one bend at joint_index (1=MCP, 2=PIP, 3=DIP)."""
    bend = math.radians(-bend_deg if flip else bend_deg)
    segment_angles = [0.0] * joint_index + [bend] * (4 - joint_index)
    points = [(0.0, 0.0)]
    for angle in segment_angles:
        x, y = points[-1]
        points.append((x + 10.0 * math.cos(angle), y + 10.0 * math.sin(angle)))
    return points


class GeometryTests(unittest.TestCase):
    def test_straight_finger_has_zero_flexion(self):
        points = [(0, 0), (10, 0), (20, 0), (30, 0), (40, 0)]
        angles = compute_angles(points)
        for name in JOINT_NAMES:
            self.assertAlmostEqual(angles[name]["included_deg"], 180.0, places=6)
            self.assertAlmostEqual(angles[name]["flexion_deg"], 0.0, places=6)

    def test_bend_at_each_joint_alone(self):
        for joint_index, joint_name in zip((1, 2, 3), JOINT_NAMES):
            for bend in (30.0, 45.0, 60.0, 90.0, 120.0):
                with self.subTest(joint=joint_name, bend=bend):
                    angles = compute_angles(chain_with_bend(joint_index, bend))
                    for name in JOINT_NAMES:
                        expected = bend if name == joint_name else 0.0
                        self.assertAlmostEqual(
                            angles[name]["flexion_deg"], expected, places=5
                        )

    def test_bend_direction_is_unsigned(self):
        left = compute_angles(chain_with_bend(2, 65.0, flip=False))
        right = compute_angles(chain_with_bend(2, 65.0, flip=True))
        self.assertAlmostEqual(
            left["PIP"]["flexion_deg"], right["PIP"]["flexion_deg"], places=5
        )
        self.assertAlmostEqual(left["PIP"]["flexion_deg"], 65.0, places=5)

    def test_angles_do_not_change_with_position_scale_or_rotation(self):
        points = [(0, 0), (12, 1), (24, 0), (34, 11), (37, 23)]
        expected = compute_angles(points)

        angle = math.radians(37.0)
        scale = 1.8
        transformed = []
        for x, y in points:
            rotated_x = scale * (x * math.cos(angle) - y * math.sin(angle))
            rotated_y = scale * (x * math.sin(angle) + y * math.cos(angle))
            transformed.append((rotated_x + 120.0, rotated_y - 45.0))

        actual = compute_angles(transformed)
        for name in JOINT_NAMES:
            self.assertAlmostEqual(
                actual[name]["flexion_deg"], expected[name]["flexion_deg"], places=5
            )

    def test_missing_point_marks_dependent_joint_lost(self):
        points = [None, (10, 0), (20, 0), (30, 0), (40, 0)]
        angles = compute_angles(points)
        self.assertTrue(math.isnan(angles["MCP"]["flexion_deg"]))
        self.assertTrue(math.isnan(angles["MCP"]["included_deg"]))
        self.assertAlmostEqual(angles["PIP"]["flexion_deg"], 0.0, places=6)
        self.assertAlmostEqual(angles["DIP"]["flexion_deg"], 0.0, places=6)

    def test_nan_point_is_treated_as_missing(self):
        points = [(0, 0), (10, 0), (20, 0), (float("nan"), 0), (40, 0)]
        angles = compute_angles(points)
        self.assertTrue(math.isnan(angles["PIP"]["flexion_deg"]))
        self.assertTrue(math.isnan(angles["DIP"]["flexion_deg"]))
        self.assertAlmostEqual(angles["MCP"]["flexion_deg"], 0.0, places=6)

    def test_zero_length_segment_marks_angle_lost(self):
        points = [(0, 0), (10, 0), (10, 0), (20, 10), (30, 20)]
        angles = compute_angles(points)
        self.assertTrue(math.isnan(angles["MCP"]["flexion_deg"]))
        self.assertTrue(math.isnan(angles["PIP"]["flexion_deg"]))
        self.assertAlmostEqual(angles["DIP"]["flexion_deg"], 0.0, places=6)

    def test_wrong_number_of_points_is_rejected(self):
        with self.assertRaises(ValueError):
            compute_angles([(0, 0), (10, 0), (20, 0), (30, 0)])


if __name__ == "__main__":
    unittest.main()
