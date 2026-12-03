"""SSEB extension annotation normalization and geometry/time judge.

This module never imports a model, parses model prose, or constructs model
inputs. Coordinates and time windows here are evaluator-only information.
"""

from __future__ import annotations
import ast
import math
from dataclasses import dataclass
from numbers import Real

PROTOCOL_VERSION = "sseb-extension-20261114-v2"
CORNER_TOLERANCE_PX = 10.0  # Same per-axis tolerance as the existing corners2 judge.


class AnnotationError(ValueError):
    pass


def finite(value):
    return (
        isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    )


def number(value):
    if not finite(value):
        raise AnnotationError("Expected a finite numeric value")
    return float(value)


def literal(value):
    if not isinstance(value, str):
        return value
    if len(value) > 10000:
        raise AnnotationError("Annotation literal too long")
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError, RecursionError) as e:
        raise AnnotationError("Invalid annotation literal") from e


def point(value):
    value = literal(value)
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise AnnotationError("Expected a coordinate pair")
    return tuple(number(x) for x in value)


def box(value):
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise AnnotationError("Expected two box corners")
    (x1, y1), (x2, y2) = map(point, value)
    if x1 >= x2 or y1 >= y2:
        raise AnnotationError("Invalid or reversed annotation box")
    if min(x1, y1) < 0:
        raise AnnotationError("Negative annotation coordinate")
    return (x1, y1, x2, y2)


def times(value):
    value = literal(value)
    return (
        tuple(number(v) for v in value)
        if isinstance(value, (list, tuple))
        else (number(value),)
    )


@dataclass(frozen=True)
class Segment:
    start_ms: float
    end_ms: float
    boxes: tuple[tuple[float, float, float, float], ...]


@dataclass(frozen=True)
class Task:
    behavior: str
    segments: tuple[Segment, ...]
    expected_points: int

    def segment_at(self, done_ms):
        # Adjacent segments share a timestamp. The new state owns that instant.
        # A gap is never interpolated; the final end remains inclusive, as before.
        candidates = [
            (i, s)
            for i, s in enumerate(self.segments)
            if s.start_ms <= done_ms <= s.end_ms
        ]
        return candidates[-1] if candidates else (None, None)


def normalize(annotation, rule):
    if annotation.get("grounding_type") != "bbox":
        raise AnnotationError("Extension input must explicitly be bbox")
    starts, ends = times(annotation["start_time"]), times(annotation["end_time"])
    if len(starts) != len(ends) or not starts:
        raise AnnotationError("Mismatched segment boundaries")
    gp = annotation["grounding_points"]
    dynamic = isinstance(gp, str)
    if dynamic:
        raw = literal(gp)
        if not isinstance(raw, (list, tuple)) or len(raw) != len(starts):
            raise AnnotationError("Mismatched dynamic boxes and windows")
        boxes_by_segment = [(box(v),) for v in raw]
    else:
        if len(starts) != 1:
            raise AnnotationError(
                "Multiple time windows require explicit per-window geometry"
            )
        if not isinstance(gp, list) or not gp:
            raise AnnotationError("Missing geometry")
        coordinates = [literal(value) for value in gp]
        if all(
            isinstance(value, (list, tuple))
            and len(value) == 2
            and all(finite(v) for v in value)
            for value in coordinates
        ):
            boxes = (box(coordinates),)
        else:
            boxes = tuple(box(value) for value in coordinates)
        boxes_by_segment = [boxes]
    behavior = rule
    if rule == "repeated_clicks":
        if dynamic or len(boxes_by_segment[0]) != 1:
            raise AnnotationError("Unexpected deletion schema")
        # Each removal moves the next entry into the same row.
        boxes_by_segment = [boxes_by_segment[0] * 3]
        behavior = "ordered_clicks"
    elif rule == "drag_pair":
        if dynamic or len(boxes_by_segment[0]) != 2:
            raise AnnotationError("Drag needs exactly two ordered target boxes")
    elif rule == "window_point":
        if len(boxes_by_segment[0]) != 1:
            raise AnnotationError("Each time window needs one target box")
        behavior = "point"
    if dynamic and behavior != "point":
        raise AnnotationError("Unspecified dynamic multi-action semantics")
    segments = []
    for a, b, bs in zip(starts, ends, boxes_by_segment):
        if a < 0 or b < a:
            raise AnnotationError("Invalid time interval")
        if segments and a < segments[-1].end_ms:
            raise AnnotationError("Overlapping time intervals")
        segments.append(Segment(a, b, bs))
    count = len(segments[0].boxes) * (2 if behavior == "boxes" else 1)
    return Task(behavior, tuple(segments), count)


def contains(p, b):
    return b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]


def perfect_match(edges, n):
    """One-to-one matching; never count duplicate answers twice for one target."""
    assigned = {}

    def assign(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in assigned or assign(assigned[j], seen):
                assigned[j] = i
                return True
        return False

    return len(edges) == n and all(assign(i, set()) for i in range(n))


def geometry(task, points_abs, boxes):
    if len(points_abs) != task.expected_points:
        return False
    if task.behavior in ("point", "ordered_clicks", "drag_pair"):
        return all(contains(p, b) for p, b in zip(points_abs, boxes))
    if task.behavior == "multi_point":
        return perfect_match(
            [[j for j, b in enumerate(boxes) if contains(p, b)] for p in points_abs],
            len(boxes),
        )
    if task.behavior == "boxes":
        answers = []
        for i in range(0, len(points_abs), 2):
            (x1, y1), (x2, y2) = points_abs[i : i + 2]
            if x1 >= x2 or y1 >= y2:
                return False
            answers.append((x1, y1, x2, y2))
        edges = [
            [
                j
                for j, b in enumerate(boxes)
                if all(abs(a - c) <= CORNER_TOLERANCE_PX for a, c in zip(p, b))
            ]
            for p in answers
        ]
        return perfect_match(edges, len(boxes))
    raise AnnotationError("Unknown behavior")


def judge(task, points_rel, done_ms, width, height, *, parse_ok=True, no_action=False):
    if not all(finite(x) and x > 0 for x in (width, height)):
        raise AnnotationError("Invalid source video dimensions")
    if not finite(done_ms) or done_ms < 0:
        raise AnnotationError("Invalid actual completion time")
    for segment in task.segments:
        if any(b[2] > width or b[3] > height for b in segment.boxes):
            raise AnnotationError("Annotation outside original video bounds")
    result = {
        "protocol": PROTOCOL_VERSION,
        "behavior": task.behavior,
        "done_ms": done_ms,
        "verdict": "fail",
        "spatial_success": False,
        "full_success": False,
        "segment_index": None,
    }
    if not parse_ok or no_action:
        return dict(
            result,
            reason="no_action_is_observe_not_task_success"
            if no_action
            else "parse_failure",
        )
    if not isinstance(points_rel, (list, tuple)) or any(
        not isinstance(p, (list, tuple))
        or len(p) != 2
        or any(not finite(v) or not 0 <= v <= 1 for v in p)
        for p in points_rel
    ):
        return dict(result, reason="invalid_answer")
    points_abs = [(p[0] * width, p[1] * height) for p in points_rel]
    index, segment = task.segment_at(done_ms)
    # Spatial accuracy accepts a complete match in any one annotated state.
    full = segment is not None and geometry(task, points_abs, segment.boxes)
    spatial = full or any(geometry(task, points_abs, s.boxes) for s in task.segments)
    return dict(
        result,
        segment_index=index,
        spatial_success=spatial,
        full_success=full,
        verdict="pass" if full else "spatial_pass" if spatial else "fail",
    )
