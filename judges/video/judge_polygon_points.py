"""Judge contours by shared area in the original video coordinate system."""

from __future__ import annotations
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

if __package__:
    from .judge_sliding import _segments_intersect
else:
    from judge_sliding import _segments_intersect

Result = str
_POINT = re.compile(
    r"\s*\(\s*([-+]?\d+(?:\.\d*)?|\.\d+)\s*,\s*([-+]?\d+(?:\.\d*)?|\.\d+)\s*\)\s*"
)


def _point(value: Any) -> tuple[float, float]:
    if isinstance(value, str):
        m = _POINT.fullmatch(value)
        if not m:
            raise ValueError("invalid point string")
        return float(m[1]), float(m[2])
    if isinstance(value, Mapping):
        return float(value["x"]), float(value["y"])
    if (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        and len(value) == 2
    ):
        return float(value[0]), float(value[1])
    raise ValueError("invalid point")


def _area(poly: list[tuple[float, float]]) -> float:
    return (
        abs(
            sum(
                x * poly[(i + 1) % len(poly)][1] - y * poly[(i + 1) % len(poly)][0]
                for i, (x, y) in enumerate(poly)
            )
        )
        / 2
    )


def _ccw(poly: list[tuple[float, float]]) -> list[tuple[float, float]]:
    signed = (
        sum(
            x * poly[(i + 1) % len(poly)][1] - y * poly[(i + 1) % len(poly)][0]
            for i, (x, y) in enumerate(poly)
        )
        / 2
    )
    return poly if signed >= 0 else list(reversed(poly))


def _convex(poly: list[tuple[float, float]]) -> bool:
    signs = []
    for i, p in enumerate(poly):
        q, r = poly[(i + 1) % len(poly)], poly[(i + 2) % len(poly)]
        cross = (q[0] - p[0]) * (r[1] - q[1]) - (q[1] - p[1]) * (r[0] - q[0])
        if abs(cross) > 1e-9:
            signs.append(cross > 0)
    return bool(signs) and all(s == signs[0] for s in signs)


def _intersection_convex(
    subject: list[tuple[float, float]], clip: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    subject = _ccw(subject)
    clip = _ccw(clip)
    for i, b in enumerate(clip):
        a = clip[i - 1]
        output = []
        for j, e in enumerate(subject):
            s = subject[j - 1]
            ein = (b[0] - a[0]) * (e[1] - a[1]) - (b[1] - a[1]) * (e[0] - a[0]) >= -1e-9
            sin = (b[0] - a[0]) * (s[1] - a[1]) - (b[1] - a[1]) * (s[0] - a[0]) >= -1e-9
            if ein != sin:
                dx, dy = e[0] - s[0], e[1] - s[1]
                ex, ey = b[0] - a[0], b[1] - a[1]
                den = dx * ey - dy * ex
                if abs(den) > 1e-12:
                    t = ((a[0] - s[0]) * ey - (a[1] - s[1]) * ex) / den
                    output.append((s[0] + t * dx, s[1] + t * dy))
            if ein:
                output.append(e)
        subject = output
        if not subject:
            break
    return subject


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _is_simple(poly):
    n = len(poly)
    if (
        n < 3
        or len(set(poly)) != n
        or not all(math.isfinite(v) for p in poly for v in p)
    ):
        return False
    for i, start in enumerate(poly):
        end = poly[(i + 1) % n]
        for j in range(i + 2, n):
            next_j = (j + 1) % n
            if next_j != i and _segments_intersect(start, end, poly[j], poly[next_j]):
                return False
    return True


def _triangulate(poly: list[tuple[float, float]]) -> list[list[tuple[float, float]]]:
    """Ear-clip a simple polygon; returned triangles have disjoint interiors."""
    ccw = _ccw(poly)
    remaining = list(range(len(ccw)))
    triangles = []
    guard = 0
    while len(remaining) > 3 and guard < len(poly) * len(poly):
        guard += 1
        clipped = False
        for pos, i in enumerate(remaining):
            prev_i, next_i = remaining[pos - 1], remaining[(pos + 1) % len(remaining)]
            a, b, c = ccw[prev_i], ccw[i], ccw[next_i]
            if _cross(a, b, c) <= 1e-9:
                continue
            if any(
                j not in (prev_i, i, next_i) and _point_in_triangle(ccw[j], a, b, c)
                for j in remaining
            ):
                continue
            triangles.append([a, b, c])
            remaining.pop(pos)
            clipped = True
            break
        if not clipped:
            raise ValueError("returned polygon is self-intersecting or malformed")
    if len(remaining) != 3:
        raise ValueError("returned polygon triangulation failed")
    triangles.append([ccw[i] for i in remaining])
    return triangles


def _point_in_triangle(p, a, b, c):
    return (
        _cross(a, b, p) >= -1e-9
        and _cross(b, c, p) >= -1e-9
        and _cross(c, a, p) >= -1e-9
    )


def judge_polygon_area(
    annotation: Mapping[str, Any],
    answer_points: Any,
    answer_times_ms: Any,
) -> Result:
    """Compare whole polygons by mutual intersection-area coverage.

    The reference and returned polygons are closed implicitly.  A coordinate
    match passes when ``intersection/reference_area > .5`` AND
    ``intersection/answer_area > .5``.  This prevents a huge answer
    from passing merely because it contains the reference.  Polygon vertices
    are not matched one by one. Concave polygons are divided into triangles
    for area calculation. Self-intersecting contours return ``fail``.
    """
    try:
        if (
            not isinstance(annotation, Mapping)
            or annotation.get("grounding_type") != "points"
        ):
            return "fail"
        ref = [_point(p) for p in annotation["grounding_points"]]
        pred = [_point(p) for p in answer_points]
        if not _is_simple(ref) or not _is_simple(pred):
            return "fail"
        ra, pa = _area(ref), _area(pred)
        if ra <= 0 or pa <= 0:
            return "fail"
        ref_parts = [ref] if _convex(ref) else _triangulate(ref)
        answer_parts = [pred] if _convex(pred) else _triangulate(pred)
        inter = sum(
            _area(_intersection_convex(a, b)) for a in ref_parts for b in answer_parts
        )
        spatial = inter / ra > 0.5 and inter / pa > 0.5
        if not spatial:
            return "fail"
        start, end = float(annotation["start_time"]), float(annotation["end_time"])
        if isinstance(answer_times_ms, Sequence) and not isinstance(
            answer_times_ms, (str, bytes, bytearray)
        ):
            times = [float(t) for t in answer_times_ms]
        else:
            times = [float(answer_times_ms)]
        temporal = all(start <= t <= end for t in times)
        return "pass" if temporal else "spatial_pass"
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return "fail"


def judge_polygon_points(
    annotation: Mapping[str, Any], answer_points: Any, answer_times_ms: Any
) -> Result:
    """Backward-compatible alias for :func:`judge_polygon_area`."""
    return judge_polygon_area(annotation, answer_points, answer_times_ms)
