"""Judge point hits against the target boxes in one annotated interval."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any, Literal

Result = Literal["pass", "spatial_pass", "fail"]
Point = tuple[float, float]
BBox = tuple[float, float, float, float]

_POINT_RE = re.compile(
    r"^\s*\(\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*,\s*"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*\)\s*$"
)
_POINT_FIND_RE = re.compile(
    r"\(\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*,\s*"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*\)"
)


def _number(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def parse_point(value: Any) -> Point:
    """Parse a returned point from ``(x, y)``, ``[x, y]``, or ``{'x','y'}``."""
    if isinstance(value, str):
        match = _POINT_RE.match(value)
        if not match:
            raise ValueError("point string must have the form '(x,y)'")
        return _number(float(match.group(1)), name="x"), _number(
            float(match.group(2)), name="y"
        )
    if isinstance(value, Mapping):
        if "x" not in value or "y" not in value:
            raise ValueError("point mapping must contain x and y")
        return _number(value["x"], name="x"), _number(value["y"], name="y")
    if (
        isinstance(value, Sequence)
        and not isinstance(value, (bytes, bytearray, str))
        and len(value) == 2
    ):
        return _number(value[0], name="x"), _number(value[1], name="y")
    raise ValueError("point must be '(x,y)', [x,y], (x,y), or {'x': x, 'y': y}")


def _points_from_annotation_value(value: Any) -> list[Point]:
    """Flatten SSEB point strings, including ``(x,y),(x2,y2)`` strings."""
    if isinstance(value, str):
        matches = list(_POINT_FIND_RE.finditer(value))
        if not matches:
            raise ValueError("invalid annotation point string")
        return [(float(m.group(1)), float(m.group(2))) for m in matches]
    if isinstance(value, Mapping):
        # Sliding annotations contain timestamp/label dictionaries and are
        # intentionally handled by a separate judge.
        raise ValueError("mapping-based sliding annotation is unsupported")
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        points: list[Point] = []
        for item in value:
            points.extend(_points_from_annotation_value(item))
        return points
    raise ValueError("invalid annotation grounding points")


def parse_annotation_bboxes(annotation: Mapping[str, Any]) -> list[BBox]:
    """Read one or more simultaneous SSEB bboxes from grounding_points."""
    points = annotation.get("grounding_points")
    flat = _points_from_annotation_value(points)
    if len(flat) == 0 or len(flat) % 2:
        raise ValueError("annotation grounding points must form pairs")
    return [
        (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        for (x1, y1), (x2, y2) in zip(flat[::2], flat[1::2])
    ]


def parse_annotation_bbox(annotation: Mapping[str, Any]) -> BBox:
    """Backward-compatible single-bbox accessor."""
    boxes = parse_annotation_bboxes(annotation)
    if len(boxes) != 1:
        raise ValueError("annotation contains multiple bboxes")
    return boxes[0]


def _answer_points(value: Any) -> list[Point]:
    """Parse one point or a sequence of returned points."""
    try:
        return [parse_point(value)]
    except (TypeError, ValueError):
        if isinstance(value, Sequence) and not isinstance(
            value, (str, bytes, bytearray)
        ):
            if not value:
                raise ValueError("empty returned point list")
            return [parse_point(item) for item in value]
        raise


def _points_hit_distinct_boxes(points: list[Point], boxes: list[BBox]) -> bool:
    """Require every returned point to hit a distinct bbox."""
    if len(points) != len(boxes):
        return False
    edges = []
    for x, y in points:
        edges.append(
            [i for i, (l, t, r, b) in enumerate(boxes) if l <= x <= r and t <= y <= b]
        )
    matched: dict[int, int] = {}

    def visit(point_i: int, seen: set[int]) -> bool:
        for box_i in edges[point_i]:
            if box_i in seen:
                continue
            seen.add(box_i)
            if box_i not in matched or visit(matched[box_i], seen):
                matched[box_i] = point_i
                return True
        return False

    return all(visit(i, set()) for i in range(len(points)))


def judge_grounding(
    annotation: Mapping[str, Any],
    answer_point: Any,
    answer_time_ms: Any,
) -> Result:
    """Classify one or more returned points and one timestamp.

    Returns:
      * ``pass`` when points hit the simultaneous bboxes and ``start_time <= t <= end_time``;
      * ``spatial_pass`` when spatial matching succeeds but the timestamp is outside;
      * ``fail`` when the point is outside (regardless of timestamp).

    Invalid answers or malformed annotations return ``fail``. Bbox edges
    are inclusive for spatial matching; both window endpoints are included.

    Multi-target annotations (more than one bbox) require the answer count
    to equal the bbox count and every point to hit a distinct bbox; a single
    lucky point no longer passes a multi-box sample.
    """
    try:
        returned = _answer_points(answer_point)
        boxes = parse_annotation_bboxes(annotation)
        timestamp = _number(answer_time_ms, name="answer_time_ms")
        # Legacy datasets use start_time/end_time; batch_4 dense annotations
        # use the explicit millisecond keys while keeping the same semantics.
        start_key = "start_time" if "start_time" in annotation else "start_time_ms"
        end_key = "end_time" if "end_time" in annotation else "end_time_ms"
        start = _number(annotation[start_key], name=start_key)
        end = _number(annotation[end_key], name=end_key)
        if end < start:
            return "fail"
    except (KeyError, TypeError, ValueError):
        return "fail"

    inside = (
        any(
            l <= returned[0][0] <= r and t <= returned[0][1] <= b
            for l, t, r, b in boxes
        )
        if len(boxes) == 1 and len(returned) == 1
        else _points_hit_distinct_boxes(returned, boxes)
    )
    if not inside:
        return "fail"
    return "pass" if start <= timestamp <= end else "spatial_pass"
