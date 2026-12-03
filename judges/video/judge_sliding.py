"""Judge a swipe's geometry and its validity at answer completion."""

from __future__ import annotations

import math
import re
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any, Literal

Result = Literal["pass", "spatial_pass", "fail"]
Point = tuple[float, float]
BBox = tuple[float, float, float, float]
_POINT_RE = re.compile(
    r"^\s*\(\s*([-+]?\d+(?:\.\d*)?|\.\d+)\s*,\s*([-+]?\d+(?:\.\d*)?|\.\d+)\s*\)\s*$"
)


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be finite")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def parse_point(value: Any) -> Point:
    if isinstance(value, str):
        match = _POINT_RE.fullmatch(value)
        if not match:
            raise ValueError("invalid point string")
        return tuple(_number(float(value), "coordinate") for value in match.groups())
    if isinstance(value, Mapping):
        return _number(value["x"], "x"), _number(value["y"], "y")
    if (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        and len(value) == 2
    ):
        return _number(value[0], "x"), _number(value[1], "y")
    raise ValueError("invalid point")


def _bbox(value: Any) -> BBox:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes, bytearray))
        or len(value) != 2
    ):
        raise ValueError("bbox must contain two corners")
    x1, y1 = parse_point(value[0])
    x2, y2 = parse_point(value[1])
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)


def _orientation(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: Point, b: Point, p: Point) -> bool:
    eps = 1e-9
    return (
        min(a[0], b[0]) - eps <= p[0] <= max(a[0], b[0]) + eps
        and min(a[1], b[1]) - eps <= p[1] <= max(a[1], b[1]) + eps
    )


def _segments_intersect(a: Point, b: Point, c: Point, d: Point) -> bool:
    eps = 1e-9
    o1, o2, o3, o4 = (
        _orientation(a, b, c),
        _orientation(a, b, d),
        _orientation(c, d, a),
        _orientation(c, d, b),
    )
    if ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
        (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
    ):
        return True
    return (
        (abs(o1) <= eps and _on_segment(a, b, c))
        or (abs(o2) <= eps and _on_segment(a, b, d))
        or (abs(o3) <= eps and _on_segment(c, d, a))
        or (abs(o4) <= eps and _on_segment(c, d, b))
    )


def segment_intersects_bbox(start: Point, end: Point, bbox: BBox) -> bool:
    """Return true when a closed segment touches or crosses a closed bbox."""
    left, top, right, bottom = bbox
    if left <= start[0] <= right and top <= start[1] <= bottom:
        return True
    if left <= end[0] <= right and top <= end[1] <= bottom:
        return True
    corners = [(left, top), (right, top), (right, bottom), (left, bottom)]
    return any(
        _segments_intersect(start, end, corners[i], corners[(i + 1) % 4])
        for i in range(4)
    )


def _hits_frame(start, end, frame):
    return any(
        segment_intersects_bbox(start, end, _bbox(item["bbox"]))
        for item in frame["grounding_points"]
    )


def judge_sliding(
    annotation: Mapping[str, Any], timestamp_ms: Any, segment: Any
) -> Result:
    """Judge one timestamp and one returned line segment."""
    try:
        if (
            not isinstance(segment, Sequence)
            or isinstance(segment, (str, bytes, bytearray))
            or len(segment) != 2
        ):
            return "fail"
        start, end = parse_point(segment[0]), parse_point(segment[1])
        if start == end:
            return "fail"
        done_ms = _number(timestamp_ms, "timestamp_ms")
        frames = annotation["grounding_points"]
        if not frames:
            return "fail"
        stamps = [_number(frame["timestamp"], "frame timestamp") for frame in frames]
        valid_from = _number(annotation.get("start_time", stamps[0]), "start_time")
        valid_until = _number(annotation.get("end_time", stamps[-1]), "end_time")
        # A frame becomes eligible when its timestamp is reached.
        current = bisect_right(stamps, done_ms) - 1
        if current >= 0 and valid_from <= done_ms <= valid_until:
            if _hits_frame(start, end, frames[current]):
                return "pass"
        # Acc-S checks geometric hits across annotated states.
        return (
            "spatial_pass"
            if any(_hits_frame(start, end, f) for f in frames)
            else "fail"
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return "fail"


__all__ = ["judge_sliding", "parse_point", "segment_intersects_bbox"]
