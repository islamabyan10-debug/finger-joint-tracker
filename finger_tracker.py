#!/usr/bin/env python3
"""Track a finger side profile and measure MCP, PIP and DIP flexion angles.

OpenCV usage:
    python finger_tracker.py --source 0
    python finger_tracker.py --source finger.mp4
    python finger_tracker.py --source finger.png

At startup, the five points (palm reference, MCP, PIP, DIP, fingertip) are
placed automatically from colored markers: red = palm ref, blue = tip,
green = the three joints. They are re-detected every frame. You can also
click the points by hand after pressing R.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import sys
from pathlib import Path

import cv2
import numpy as np

from geometry import JOINT_LANDMARKS, JOINT_NAMES, LANDMARK_NAMES, compute_angles

WINDOW = "Finger tracker"
IMAGE_EXTENSIONS = {
    ".bmp", ".dib", ".jpeg", ".jpg", ".jpe", ".jp2", ".png", ".webp", ".tif", ".tiff"
}
DISPLAY_NAMES = ("palm ref", "MCP", "PIP", "DIP", "tip")
SELECTION_JOINTS = ((0, 1), (1, 2), (2, 3), (3, 4))

GOOD_COLOR = (80, 225, 80)
LOST_COLOR = (70, 70, 235)
LINE_COLOR = (80, 225, 80)
ANGLE_COLOR = (0, 220, 255)
TEXT_COLOR = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX

CSV_FIELDS = ["frame", "time_s"]
for _name in JOINT_NAMES:
    CSV_FIELDS.extend([f"{_name}_flexion_deg", f"{_name}_included_deg"])
for _name in LANDMARK_NAMES:
    CSV_FIELDS.extend([f"{_name}_x", f"{_name}_y", f"{_name}_tracked"])


# ---------------------------------------------------------------------------
# File helpers


def imread_color(path: Path) -> np.ndarray | None:
    """Read an image, including paths that contain non-ASCII characters."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_color(path: Path, image: np.ndarray) -> bool:
    """Write an image, including paths that contain non-ASCII characters."""
    suffix = path.suffix.lower() or ".png"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        return False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        encoded.tofile(str(path))
    except OSError:
        return False
    return True


def _fmt(value: float, digits: int = 2) -> str:
    if not math.isfinite(value):
        return ""
    return f"{value:.{digits}f}"


def make_row(frame_index: int, timestamp: float, points, valid, reading: dict) -> dict:
    row = {"frame": frame_index, "time_s": f"{timestamp:.4f}"}
    for name in JOINT_NAMES:
        row[f"{name}_flexion_deg"] = _fmt(reading[name]["flexion_deg"])
        row[f"{name}_included_deg"] = _fmt(reading[name]["included_deg"])
    for i, name in enumerate(LANDMARK_NAMES):
        x, y = points[i]
        row[f"{name}_x"] = f"{float(x):.2f}"
        row[f"{name}_y"] = f"{float(y):.2f}"
        row[f"{name}_tracked"] = "1" if bool(valid[i]) else "0"
    return row


def _new_csv(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
    writer.writeheader()
    return handle, writer


# ---------------------------------------------------------------------------
# Auto landmark placement (green dots)


def _marker_masks(frame: np.ndarray) -> dict[str, np.ndarray]:
    """Masks for bright red, green and blue markers (OpenCV hue 0..179)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    def make_mask(h_ranges):
        mask = None
        for lo, hi in h_ranges:
            part = cv2.inRange(
                hsv,
                np.array([lo, 90, 80], dtype=np.uint8),
                np.array([hi, 255, 255], dtype=np.uint8),
            )
            mask = part if mask is None else cv2.bitwise_or(mask, part)
        return mask

    return {
        "red": make_mask(((0, 10), (170, 179))),
        "green": make_mask(((35, 85),)),
        "blue": make_mask(((100, 135),)),
    }


def _blob_centroids(mask: np.ndarray, min_area: int = 6) -> list[np.ndarray]:
    """Return centroids of mask blobs, largest first."""
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    blobs = []
    for i in range(1, count):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= min_area:
            blobs.append((area, centroids[i]))
    blobs.sort(key=lambda item: item[0], reverse=True)
    return [centroid for _area, centroid in blobs]


def _order_chain(points: np.ndarray) -> np.ndarray:
    """Order points along the shortest path, palm-side end first (leftmost)."""
    best_perm = None
    best_length = float("inf")
    for perm in itertools.permutations(range(len(points))):
        length = 0.0
        for a, b in zip(perm, perm[1:]):
            length += float(np.linalg.norm(points[a] - points[b]))
        if length < best_length:
            best_length = length
            best_perm = perm
    ordered = points[list(best_perm)]
    start, end = ordered[0], ordered[-1]
    if (float(start[0]), float(start[1])) > (float(end[0]), float(end[1])):
        ordered = ordered[::-1]
    return ordered


def detect_marker_points(frame: np.ndarray, reverse: bool = False) -> np.ndarray | None:
    """Find the colored markers and return five points in finger order.

    Color scheme: red = palm ref, blue = tip, green = the three joints
    (MCP, PIP, DIP). The green dots are ordered along the shortest path from
    red to blue. As a fallback, five green dots are ordered left to right
    (use reverse=True when the palm side is on the right).

    Returns an array of shape (5, 2) in order palm_ref, MCP, PIP, DIP, tip,
    or None when the markers are not visible.
    """
    masks = _marker_masks(frame)
    reds = _blob_centroids(masks["red"])
    blues = _blob_centroids(masks["blue"])
    greens = _blob_centroids(masks["green"])

    if reds and blues and len(greens) >= 3:
        palm = np.asarray(reds[0], dtype=np.float32)
        tip = np.asarray(blues[0], dtype=np.float32)
        joints = [np.asarray(g, dtype=np.float32) for g in greens[:3]]
        best_chain = None
        best_length = float("inf")
        for perm in itertools.permutations(range(len(joints))):
            chain = [palm] + [joints[i] for i in perm] + [tip]
            length = 0.0
            for a, b in zip(chain, chain[1:]):
                length += float(np.linalg.norm(b - a))
            if length < best_length:
                best_length = length
                best_chain = chain
        return np.ascontiguousarray(
            np.array(best_chain, dtype=np.float32)
        )

    if len(greens) >= len(LANDMARK_NAMES):
        pts = np.array(greens[: len(LANDMARK_NAMES)], dtype=np.float32)
        ordered = _order_chain(pts)
        if reverse:
            ordered = ordered[::-1]
        return np.ascontiguousarray(ordered, dtype=np.float32)
    return None


# ---------------------------------------------------------------------------
# Tracking


class LandmarkTracker:
    """Track each landmark with pyramidal Lucas-Kanade optical flow.

    A forward-backward check rejects points that do not return to their
    starting position. A rejected point stays lost for the rest of the run;
    its last position is kept only for drawing.
    """

    def __init__(self, fb_max_error: float = 1.5):
        self.fb_max_error = float(fb_max_error)
        self.prev_gray: np.ndarray | None = None
        self.points = np.zeros((len(LANDMARK_NAMES), 2), dtype=np.float32)
        self.valid = np.zeros(len(LANDMARK_NAMES), dtype=bool)

    def reset(self, gray: np.ndarray, points) -> None:
        self.prev_gray = gray
        self.points = np.asarray(points, dtype=np.float32).reshape(
            len(LANDMARK_NAMES), 2
        ).copy()
        self.valid = np.ones(len(LANDMARK_NAMES), dtype=bool)

    def update(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.prev_gray is None:
            raise RuntimeError("LandmarkTracker.reset() must be called first.")

        tracked = np.flatnonzero(self.valid)
        if tracked.size == 0:
            self.prev_gray = gray
            return self.points.copy(), self.valid.copy()

        params = {
            "winSize": (21, 21),
            "maxLevel": 3,
            "criteria": (
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                30,
                0.01,
            ),
        }
        p0 = self.points[tracked].reshape(-1, 1, 2).astype(np.float32)
        p1, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, p0, None, **params
        )
        if p1 is None or status is None:
            self.valid[tracked] = False
            self.prev_gray = gray
            return self.points.copy(), self.valid.copy()

        back, status_back, _ = cv2.calcOpticalFlowPyrLK(
            gray, self.prev_gray, p1, None, **params
        )
        if back is None or status_back is None:
            self.valid[tracked] = False
            self.prev_gray = gray
            return self.points.copy(), self.valid.copy()

        p0_flat = p0.reshape(-1, 2)
        p1_flat = p1.reshape(-1, 2)
        back_flat = back.reshape(-1, 2)
        status = status.reshape(-1).astype(bool)
        status_back = status_back.reshape(-1).astype(bool)
        fb_error = np.linalg.norm(back_flat - p0_flat, axis=1)

        height, width = gray.shape[:2]
        inside = (
            (p1_flat[:, 0] >= 0.0)
            & (p1_flat[:, 0] <= width - 1.0)
            & (p1_flat[:, 1] >= 0.0)
            & (p1_flat[:, 1] <= height - 1.0)
        )
        good = (
            status
            & status_back
            & np.isfinite(fb_error)
            & (fb_error <= self.fb_max_error)
            & inside
        )

        self.points[tracked[good]] = p1_flat[good].astype(np.float32)
        self.valid[tracked] = good
        self.prev_gray = gray
        return self.points.copy(), self.valid.copy()


# ---------------------------------------------------------------------------
# Drawing


def _text(image, text, org, scale=0.55, color=TEXT_COLOR, thickness=1) -> None:
    org = (int(round(org[0])), int(round(org[1])))
    cv2.putText(
        image, text, org, FONT, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA
    )
    cv2.putText(image, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def _draw_panel(image, lines, origin=(10, 10), scale=0.55) -> None:
    if not lines:
        return
    x0, y0 = origin
    line_height = 24
    widths = [cv2.getTextSize(text, FONT, scale, 1)[0][0] for text in lines]
    panel_width = max(widths) + 20
    panel_height = len(lines) * line_height + 14
    x1 = min(image.shape[1] - 2, x0 + panel_width)
    y1 = min(image.shape[0] - 2, y0 + panel_height)
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return

    overlay = image.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (25, 25, 25), -1)
    cv2.addWeighted(overlay, 0.68, image, 0.32, 0, image)
    for i, text in enumerate(lines):
        _text(image, text, (x0 + 10, y0 + 24 + i * line_height), scale=scale)


def _label_point(image, point, text, color, offset=(8, -9)) -> None:
    height, width = image.shape[:2]
    x, y = float(point[0]), float(point[1])
    (text_width, text_height), _ = cv2.getTextSize(text, FONT, 0.5, 1)
    tx = x + offset[0]
    ty = y + offset[1]
    if tx + text_width > width - 4:
        tx = x - offset[0] - text_width
    if ty - text_height - 2 < 2:
        ty = y - offset[1] + text_height
    tx = max(4.0, min(float(width - text_width - 4), tx))
    ty = max(text_height + 4.0, min(float(height - 4), ty))
    _text(image, text, (tx, ty), scale=0.5, color=color)


def _draw_points(image, points, valid, labels=True) -> None:
    for i, point in enumerate(points):
        if point is None:
            continue
        x, y = float(point[0]), float(point[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        is_valid = bool(valid[i])
        color = GOOD_COLOR if is_valid else LOST_COLOR
        center = (int(round(x)), int(round(y)))
        cv2.circle(image, center, 8, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(image, center, 5, color, -1, cv2.LINE_AA)
        if labels:
            suffix = "" if is_valid else " (lost)"
            _label_point(
                image,
                (x, y),
                f"{i + 1} {DISPLAY_NAMES[i]}{suffix}",
                color,
            )


def _draw_point_links(image, points) -> None:
    for a, b in SELECTION_JOINTS:
        if a >= len(points) or b >= len(points):
            continue
        p1 = (int(round(points[a][0])), int(round(points[a][1])))
        p2 = (int(round(points[b][0])), int(round(points[b][1])))
        cv2.line(image, p1, p2, LINE_COLOR, 2, cv2.LINE_AA)


def _draw_joint_arc(image, previous, joint, next_point, radius, text, color) -> None:
    px, py = float(previous[0]), float(previous[1])
    jx, jy = float(joint[0]), float(joint[1])
    nx, ny = float(next_point[0]), float(next_point[1])
    v1x, v1y = px - jx, py - jy
    v2x, v2y = nx - jx, ny - jy
    len1 = math.hypot(v1x, v1y)
    len2 = math.hypot(v2x, v2y)
    if len1 <= 1e-6 or len2 <= 1e-6:
        return

    angle1 = math.degrees(math.atan2(v1y, v1x)) % 360.0
    angle2 = math.degrees(math.atan2(v2y, v2x)) % 360.0
    delta = (angle2 - angle1) % 360.0
    if delta <= 180.0:
        start, end = angle1, angle1 + delta
    else:
        start, end = angle2, angle2 + (360.0 - delta)

    cv2.ellipse(
        image,
        (int(round(jx)), int(round(jy))),
        (int(radius), int(radius)),
        0.0,
        start,
        end,
        color,
        2,
        cv2.LINE_AA,
    )

    # Place the label on the bisector of the two rays. For a straight finger
    # the rays are opposite, so use an upward normal instead.
    bx = v1x / len1 + v2x / len2
    by = v1y / len1 + v2y / len2
    b_len = math.hypot(bx, by)
    if b_len < 1e-3:
        bx, by = -v2y / len2, v2x / len2
        if by > 0.0:
            bx, by = -bx, -by
        b_len = 1.0
    bx /= b_len
    by /= b_len

    distance = radius + 14.0
    tx = jx + bx * distance
    ty = jy + by * distance
    (text_width, text_height), _ = cv2.getTextSize(text, FONT, 0.55, 1)
    if bx > 0.35:
        tx += 4.0
    elif bx < -0.35:
        tx -= text_width + 4.0
    else:
        tx -= text_width / 2.0
    if by > 0.35:
        ty += text_height + 2.0
    else:
        ty += 4.0

    tx = max(4.0, min(float(image.shape[1] - text_width - 4), tx))
    ty = max(text_height + 4.0, min(float(image.shape[0] - 4), ty))
    _text(image, text, (tx, ty), scale=0.55, color=color)


def annotate(
    frame: np.ndarray,
    points,
    valid,
    reading: dict,
    frame_label: str | None = None,
) -> np.ndarray:
    image = frame.copy()

    for a, b in SELECTION_JOINTS:
        if bool(valid[a]) and bool(valid[b]):
            p1 = (int(round(float(points[a][0]))), int(round(float(points[a][1]))))
            p2 = (int(round(float(points[b][0]))), int(round(float(points[b][1]))))
            cv2.line(image, p1, p2, LINE_COLOR, 2, cv2.LINE_AA)

    for name, (i, j, k) in zip(JOINT_NAMES, JOINT_LANDMARKS):
        if not (bool(valid[i]) and bool(valid[j]) and bool(valid[k])):
            continue
        included = reading[name]["included_deg"]
        flexion = reading[name]["flexion_deg"]
        if not math.isfinite(included):
            continue
        prev_p = (float(points[i][0]), float(points[i][1]))
        joint_p = (float(points[j][0]), float(points[j][1]))
        next_p = (float(points[k][0]), float(points[k][1]))
        segment1 = math.hypot(prev_p[0] - joint_p[0], prev_p[1] - joint_p[1])
        segment2 = math.hypot(next_p[0] - joint_p[0], next_p[1] - joint_p[1])
        radius = int(max(14.0, min(36.0, 0.30 * min(segment1, segment2))))
        _draw_joint_arc(
            image,
            prev_p,
            joint_p,
            next_p,
            radius,
            f"{name} {flexion:.1f} deg",
            ANGLE_COLOR,
        )

    _draw_points(image, points, valid)

    lines = ["Flexion: 0 deg = straight"]
    for name in JOINT_NAMES:
        flexion = reading[name]["flexion_deg"]
        if math.isfinite(flexion):
            lines.append(f"{name}: {flexion:.1f} deg")
        else:
            lines.append(f"{name}: lost")
    if frame_label:
        lines.append(frame_label)
    _draw_panel(image, lines)
    return image


def draw_selection(frame: np.ndarray, points, auto_placed: bool = False) -> np.ndarray:
    image = frame.copy()
    if auto_placed:
        lines = [
            "Auto points placed from the colored markers.",
            "Enter/Space = start   R = clear and click manually   Q/Esc = quit",
        ]
    else:
        lines = [
            "Click points in this order:",
            "1 palm ref (behind MCP), 2 MCP, 3 PIP, 4 DIP, 5 tip",
            "R = clear   Enter/Space = start   Q/Esc = quit",
        ]
    _draw_panel(image, lines)
    _draw_point_links(image, points)
    _draw_points(image, points, [True] * len(points))
    return image


# ---------------------------------------------------------------------------
# Mouse and keyboard input


def select_points(frame: np.ndarray, initial_points=None):
    """Show the first frame and let the user click five landmarks.

    If initial_points has five points (auto placement), they are shown for
    confirmation and the user can clear them with R to click manually.
    """
    if initial_points is None:
        initial_points = []
    points: list[tuple[float, float]] = [
        (float(x), float(y)) for x, y in initial_points
    ]
    auto_placed = len(points) == len(LANDMARK_NAMES)

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < len(LANDMARK_NAMES):
            points.append((float(x), float(y)))

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        while True:
            cv2.imshow(WINDOW, draw_selection(frame, points, auto_placed))
            key = cv2.waitKey(30) & 0xFF
            if key in (13, 10, 32):
                if len(points) == len(LANDMARK_NAMES):
                    return points
            elif key in (ord("r"), ord("R")):
                points.clear()
                auto_placed = False
            elif key in (27, ord("q"), ord("Q")):
                return None
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return None
    finally:
        cv2.destroyAllWindows()


def capture_live_frame(cap):
    """Show the live camera until the user freezes a frame."""
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("No frames could be read from the camera.")
            preview = frame.copy()
            _draw_panel(
                preview,
                [
                    "Get your hand in position.",
                    "Space/Enter = freeze this frame and choose points",
                    "Q/Esc = quit",
                ],
            )
            cv2.imshow(WINDOW, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (13, 10, 32):
                return frame
            if key in (27, ord("q"), ord("Q")):
                return None
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return None
    finally:
        cv2.destroyAllWindows()


def show_result(image: np.ndarray) -> None:
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.imshow(WINDOW, image)
    try:
        while True:
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q"), ord("Q"), 13, 10, 32):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cv2.destroyAllWindows()


def _validate_inside(points, frame: np.ndarray) -> None:
    height, width = frame.shape[:2]
    for i, (x, y) in enumerate(points):
        if not (0.0 <= x < width and 0.0 <= y < height):
            raise RuntimeError(
                f"Initial point {i + 1} ({x:.1f}, {y:.1f}) is outside the "
                f"first frame ({width}x{height})."
            )


def get_initial_points(frame: np.ndarray, args):
    if args.points is not None:
        points = list(args.points)
        _validate_inside(points, frame)
        return points
    reverse = bool(getattr(args, "reverse_dots", False))
    auto_points = detect_marker_points(frame, reverse=reverse)
    if args.no_display:
        if auto_points is None:
            raise RuntimeError(
                "No markers found. Use --points when --no-display is set."
            )
        points = [(float(x), float(y)) for x, y in auto_points]
        _validate_inside(points, frame)
        return points
    if auto_points is not None:
        print(
            "Auto placed 5 points from the colored markers. "
            "Press Enter/Space to start, or R to clear and click manually."
        )
    else:
        print("No markers found automatically. Click the 5 points.")
    points = select_points(frame, auto_points)
    if points is not None:
        _validate_inside(points, frame)
    return points


# ---------------------------------------------------------------------------
# Main processing


def _points_for_angles(points, valid):
    return [
        (float(points[i][0]), float(points[i][1])) if bool(valid[i]) else None
        for i in range(len(LANDMARK_NAMES))
    ]


def _print_angles(reading: dict) -> None:
    for name in JOINT_NAMES:
        flexion = reading[name]["flexion_deg"]
        if math.isfinite(flexion):
            print(f"  {name}: {flexion:.1f} deg flexion")
        else:
            print(f"  {name}: lost")


def process_image(source: Path, args, output: Path, csv_path: Path) -> int:
    frame = imread_color(source)
    if frame is None:
        raise RuntimeError(f"Could not read image: {source}")

    points = get_initial_points(frame, args)
    if points is None:
        print("Cancelled.")
        return 0

    points_array = np.asarray(points, dtype=np.float32)
    valid = np.ones(len(LANDMARK_NAMES), dtype=bool)
    reading = compute_angles(points)
    annotated = annotate(frame, points_array, valid, reading)

    if not imwrite_color(output, annotated):
        raise RuntimeError(f"Could not write image: {output}")

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerow(make_row(0, 0.0, points_array, valid, reading))

    print(f"Wrote image: {output}")
    print(f"Wrote angles: {csv_path}")
    _print_angles(reading)
    if not args.no_display:
        show_result(annotated)
    return 0


def process_video(source: str, args, output: Path, csv_path: Path) -> int:
    capture_source = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(capture_source)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video source: {source}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0.0:
            fps = 30.0

        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            raise RuntimeError(f"No frames could be read from source: {source}")

        # For a live camera without preset points, let the user see the live
        # picture and freeze a frame when ready before clicking points.
        if (
            isinstance(capture_source, int)
            and args.points is None
            and not args.no_display
        ):
            first_frame = capture_live_frame(cap)
            if first_frame is None:
                print("Cancelled.")
                return 0

        points = get_initial_points(first_frame, args)
        if points is None:
            print("Cancelled.")
            return 0

        height, width = first_frame.shape[:2]
        output.parent.mkdir(parents=True, exist_ok=True)
        codec = "MJPG" if output.suffix.lower() == ".avi" else "mp4v"
        writer = cv2.VideoWriter(
            str(output),
            cv2.VideoWriter_fourcc(*codec),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            writer.release()
            raise RuntimeError(
                f"Could not open output video: {output}. Try an .mp4 or .avi path."
            )

        tracker = LandmarkTracker(fb_max_error=args.fb_error)
        tracker.reset(cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY), points)

        csv_handle, csv_writer = _new_csv(csv_path)
        processed = 0
        frame_index = 0
        current_frame = first_frame
        next_frame = None

        try:
            if not args.no_display:
                cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

            while True:
                if frame_index > 0:
                    current_frame = next_frame
                    gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
                    tracker.update(gray)
                    # Re-detect the colored markers so fast finger motion or
                    # a lost point is recovered on the next frame.
                    detected = detect_marker_points(
                        current_frame, reverse=bool(getattr(args, "reverse_dots", False))
                    )
                    if detected is not None:
                        tracker.reset(gray, detected)
                points_now = tracker.points
                valid_now = tracker.valid
                timestamp = frame_index / fps
                reading = compute_angles(_points_for_angles(points_now, valid_now))
                annotated = annotate(
                    current_frame,
                    points_now,
                    valid_now,
                    reading,
                    frame_label=f"frame {frame_index}   t={timestamp:.2f} s",
                )
                writer.write(annotated)
                csv_writer.writerow(
                    make_row(frame_index, timestamp, points_now, valid_now, reading)
                )
                processed += 1

                if not args.no_display:
                    cv2.imshow(WINDOW, annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q"), ord("Q")):
                        break
                    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        break

                ok, next_frame = cap.read()
                if not ok or next_frame is None:
                    break
                if next_frame.shape[1] != width or next_frame.shape[0] != height:
                    next_frame = cv2.resize(next_frame, (width, height))
                frame_index += 1

            # If the user quits from the display, the already-read next frame
            # is simply dropped.
        finally:
            csv_handle.close()
            writer.release()
            if not args.no_display:
                cv2.destroyAllWindows()

        print(f"Wrote video: {output}")
        print(f"Wrote angles: {csv_path}")
        print(f"Processed frames: {processed}")
        return 0
    finally:
        cap.release()


def _default_paths(source: str, is_image: bool) -> tuple[Path, Path]:
    src = Path(source)
    if is_image:
        return (
            src.with_name(f"{src.stem}_tracked{src.suffix}"),
            src.with_name(f"{src.stem}_angles.csv"),
        )
    if src.exists() and src.is_file():
        return (
            src.with_name(f"{src.stem}_tracked.mp4"),
            src.with_name(f"{src.stem}_angles.csv"),
        )
    return Path("finger_tracked.mp4"), Path("finger_angles.csv")


def parse_points(text: str) -> list[tuple[float, float]]:
    chunks = [chunk.strip() for chunk in text.split(";") if chunk.strip()]
    if len(chunks) != len(LANDMARK_NAMES):
        raise argparse.ArgumentTypeError(
            "--points needs five pairs: x,y;x,y;x,y;x,y;x,y"
        )
    points = []
    for chunk in chunks:
        parts = chunk.split(",")
        if len(parts) != 2:
            raise argparse.ArgumentTypeError(f"Invalid point {chunk!r}; use x,y")
        try:
            points.append((float(parts[0]), float(parts[1])))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"Invalid point {chunk!r}; use numbers x,y"
            ) from exc
    return points


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Track five side-profile finger landmarks and measure MCP, PIP "
            "and DIP flexion angles."
        )
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Image path, video path, or camera index. Default: 0 (webcam).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Annotated image or video path. Default: next to the source file.",
    )
    parser.add_argument(
        "--csv",
        dest="csv_path",
        type=Path,
        default=None,
        help="Angle CSV path. Default: next to the source file.",
    )
    parser.add_argument(
        "--points",
        type=parse_points,
        default=None,
        metavar="PTS",
        help=(
            "Skip mouse clicks and use five points in order: "
            '"x,y;x,y;x,y;x,y;x,y" (palm ref, MCP, PIP, DIP, tip).'
        ),
    )
    parser.add_argument(
        "--fb-error",
        type=float,
        default=1.5,
        help="Forward-backward tracking error limit in pixels. Default: 1.5.",
    )
    parser.add_argument(
        "--reverse-dots",
        action="store_true",
        help=(
            "All-green fallback only: the palm-side green dot is on the right "
            "of the frame instead of the left."
        ),
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help=(
            "Do not open any window. Needs --points or visible markers."
        ),
    )
    return parser


def run(args) -> int:
    source_text = str(args.source)
    is_image = Path(source_text).suffix.lower() in IMAGE_EXTENSIONS
    default_output, default_csv = _default_paths(source_text, is_image)
    output = args.output if args.output is not None else default_output
    csv_path = args.csv_path if args.csv_path is not None else default_csv

    if is_image:
        return process_image(Path(source_text), args, output, csv_path)
    return process_video(source_text, args, output, csv_path)


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not math.isfinite(args.fb_error) or args.fb_error <= 0.0:
        parser.error("--fb-error must be a positive number.")
    try:
        return run(args)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
