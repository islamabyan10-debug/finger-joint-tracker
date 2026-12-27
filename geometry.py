"""Joint-angle math for a side-profile finger.

Points are ordered along the finger:
    palm_ref, MCP, PIP, DIP, tip

Angles are unsigned 2D angles:
    flexion_deg = 180 - included_deg
    0 deg means straight, larger values mean more bend.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

LANDMARK_NAMES = ("palm_ref", "MCP", "PIP", "DIP", "tip")
JOINT_NAMES = ("MCP", "PIP", "DIP")
JOINT_LANDMARKS = ((0, 1, 2), (1, 2, 3), (2, 3, 4))

Point = Tuple[float, float]


def _clean_point(point) -> Optional[Point]:
    if point is None:
        return None
    try:
        x, y = point
        x = float(x)
        y = float(y)
    except (TypeError, ValueError) as exc:
        raise ValueError("Each point must have two numeric values: (x, y).") from exc
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return (x, y)


def included_angle_deg(previous, joint, next_point) -> float:
    """Return the angle at ``joint`` between the two finger segments.

    The result is in the range 0..180 degrees, or NaN if a point is missing
    or a segment has zero length.
    """
    p = _clean_point(previous)
    j = _clean_point(joint)
    n = _clean_point(next_point)
    if p is None or j is None or n is None:
        return math.nan

    v1x, v1y = p[0] - j[0], p[1] - j[1]
    v2x, v2y = n[0] - j[0], n[1] - j[1]
    len1 = math.hypot(v1x, v1y)
    len2 = math.hypot(v2x, v2y)
    if len1 <= 1e-9 or len2 <= 1e-9:
        return math.nan

    cross = abs(v1x * v2y - v1y * v2x)
    dot = v1x * v2x + v1y * v2y
    # atan2 keeps full precision near 0 and 180 degrees, unlike acos.
    return math.degrees(math.atan2(cross, dot))


def compute_angles(points: Sequence[Optional[Sequence[float]]]) -> dict:
    """Compute MCP, PIP and DIP angles from five ordered landmarks.

    A point may be ``None`` or contain NaN to mark a lost tracker. Angles that
    need a lost point are returned as NaN.
    """
    if len(points) != len(LANDMARK_NAMES):
        raise ValueError(
            f"Expected {len(LANDMARK_NAMES)} points in order "
            f"{', '.join(LANDMARK_NAMES)}; got {len(points)}."
        )

    cleaned = [_clean_point(point) for point in points]
    result = {}
    for name, (i, j, k) in zip(JOINT_NAMES, JOINT_LANDMARKS):
        included = included_angle_deg(cleaned[i], cleaned[j], cleaned[k])
        flexion = 180.0 - included if math.isfinite(included) else math.nan
        result[name] = {
            "included_deg": included,
            "flexion_deg": flexion,
        }
    return result
