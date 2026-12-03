"""Judge the two ordered corners of a crop in video pixels."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any, Literal

Result = Literal["pass", "spatial_pass", "fail"]
_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_POINT = re.compile(rf"\s*\(\s*({_NUMBER})\s*,\s*({_NUMBER})\s*\)\s*")


def _finite(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("Expected a finite number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return value


def _sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    )


def _point(value: Any) -> tuple[float, float]:
    if isinstance(value, str):
        match = _POINT.fullmatch(value)
        if match is None:
            raise ValueError("Expected (x,y)")
        return _finite(float(match[1])), _finite(float(match[2]))
    if isinstance(value, Mapping):
        return _finite(value["x"]), _finite(value["y"])
    if _sequence(value) and len(value) == 2:
        return _finite(value[0]), _finite(value[1])
    raise ValueError("Expected a coordinate pair")


def judge_ordered_points(
    annotation: Mapping[str, Any],
    answer_points: Any,
    answer_times_ms: Any,
    *,
    expected_count: int | None,
    tol_px: float = 10.0,
) -> Result:
    """Internal evaluator; use judge_bbox_points / judge_polygon_points publicly.

    Spatial tolerance is an inclusive axis-aligned square at EACH reference
    point: [x-tol,x+tol] x [y-tol,y+tol], not one enlarged object bbox.
    Each axis uses an inclusive 10-pixel tolerance by default.
    Time is inclusive: start_time <= timestamp <= end_time (milliseconds).
    A scalar time applies to all points; a list provides one time per point.
    Answers must match the reference count AND order. No sorting, cyclic
    shifts, point-set matching, bbox conversion or geometric reconstruction.

    All spatial matches + all valid times -> pass.
    All spatial matches + any out-of-interval time -> spatial_pass.
    Any spatial mismatch, invalid input or count mismatch -> fail.
    """
    try:
        tol = _finite(tol_px)
        if tol < 0:
            return "fail"
        if (
            not isinstance(annotation, Mapping)
            or annotation.get("grounding_type") != "points"
        ):
            return "fail"
        references = annotation["grounding_points"]
        if not _sequence(references) or not _sequence(answer_points):
            return "fail"
        n = len(references)
        if (expected_count is not None and n != expected_count) or (
            expected_count is None and n < 3
        ):
            return "fail"
        if len(answer_points) != n:
            return "fail"
        truth = [_point(p) for p in references]
        returned = [_point(p) for p in answer_points]
        if expected_count == 2:
            (left, top), (right, bottom) = returned
            if left >= right or top >= bottom:
                return "fail"
        start, end = _finite(annotation["start_time"]), _finite(annotation["end_time"])
        if start < 0 or end < start:
            return "fail"
        if _sequence(answer_times_ms):
            if len(answer_times_ms) != n:
                return "fail"
            times = [_finite(t) for t in answer_times_ms]
        else:
            times = [_finite(answer_times_ms)] * n
        for (x, y), (tx, ty) in zip(returned, truth):
            if not (tx - tol <= x <= tx + tol and ty - tol <= y <= ty + tol):
                return "fail"
        return "pass" if all(start <= t <= end for t in times) else "spatial_pass"
    except (KeyError, TypeError, ValueError, OverflowError):
        return "fail"


def judge_bbox_points(
    annotation: Mapping[str, Any],
    answer_points: Any,
    answer_times_ms: Any,
    *,
    tol_px: float = 10.0,
) -> Result:
    """Judge [top-left, bottom-right], each against its own +/-tol_px square.

    annotation: loaded sample JSON (grounding_points, start_time, end_time,
        grounding_type='points'). Existing instructions remain unchanged.
    answer_points: exactly two points in annotation order; each accepts
        '(x,y)', [x,y], (x,y), or {'x': x, 'y': y}.
    answer_times_ms: finite scalar shared by both points, or [t1,t2].
    tol_px: per-axis inclusive spatial tolerance in pixels.

    Inclusive spatial/time bounds. All coordinates correct and all times in
    range -> 'pass'; all coordinates correct but any time out of range ->
    'spatial_pass'; otherwise -> 'fail'. Invalid inputs return 'fail'.
    The returned corners must describe a rectangle with positive area.
    """
    return judge_ordered_points(
        annotation, answer_points, answer_times_ms, expected_count=2, tol_px=tol_px
    )
