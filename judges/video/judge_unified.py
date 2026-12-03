"""Routing judge for the SSEB real-time pipeline.

The pipeline reports answers as a list of 0~1 relative points plus one
completion timestamp (done_ms, the video clock when the response returned).
The evaluator selects the behavior by sample ID. This module converts the
points to video pixels (coords.rels_to_abs) and runs the corresponding
geometry judge.

Verdicts: ``pass`` for a spatially and temporally valid answer,
``spatial_pass`` for a geometric match outside its applicable state or window,
and ``fail`` for an incorrect answer.

Annotation format variants handled (see data/SSEB/annotations):
  * bbox:     ["(x1,y1)", "(x2,y2)"]                carousel / simple / game
  * bbox:     ["(x1,y1),(x2,y2)"]                   temporal (combined string)
  * bbox:     [["(x1,y1)", "(x2,y2)"], ...]         game (multiple bboxes)
  * bbox:     "(x,y)"  + metadata.bbox_pixel=[x,y,w,h]   dense
  * points:   ["(x,y)", ...]                        Relational (2 = corners, >=3 = polygon)
  * sliding:  [{"timestamp": ms, "grounding_points": [{"bbox": [...]}]}]
Time keys may be start_time/end_time or start_time_ms/end_time_ms. When
metadata.screenshot_size differs from the video resolution, reference
geometry is scaled into video space before comparison.
"""

import re
from typing import Any, List, Mapping, Optional, Sequence, Tuple

try:
    from .coords import rels_to_abs
    from . import judge_bbox_points, judge_carousel, judge_polygon_points, judge_sliding
except ImportError:  # allow running with sys.path pointed at judge_code/
    from coords import rels_to_abs
    import judge_bbox_points, judge_carousel, judge_polygon_points, judge_sliding

BBox = Tuple[float, float, float, float]
Result = str

DEFAULT_CORNER_TOL_PX = 10.0

_POINT_RE = re.compile(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)")


def _parse_points(text: str) -> List[Tuple[float, float]]:
    """Extract all (x, y) pairs from strings like "(290,422)" or "(24,1393),(1163,1511)"."""
    return [(float(m.group(1)), float(m.group(2))) for m in _POINT_RE.finditer(text)]


def _bbox_from_points(points: Sequence[Tuple[float, float]]) -> BBox:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def extract_bboxes(annotation: Mapping[str, Any]) -> List[BBox]:
    """Collect all reference bboxes (x1, y1, x2, y2) in annotation pixel space."""
    gp = annotation.get("grounding_points")
    gtype = annotation.get("grounding_type")

    if gtype == "sliding":
        boxes: List[BBox] = []
        for frame in gp or []:
            if not isinstance(frame, Mapping):
                continue
            for item in frame.get("grounding_points") or []:
                if isinstance(item, Mapping) and "bbox" in item:
                    pts: List[Tuple[float, float]] = []
                    for corner in item["bbox"]:
                        pts.extend(
                            _parse_points(corner) if isinstance(corner, str) else []
                        )
                    if len(pts) >= 2:
                        boxes.append(_bbox_from_points(pts))
        return boxes

    if isinstance(gp, str):
        # dense: bare point, real bbox lives in metadata.bbox_pixel [x, y, w, h]
        meta = annotation.get("metadata") or {}
        bp = meta.get("bbox_pixel")
        if bp and len(bp) == 4:
            x, y, w, h = (float(v) for v in bp)
            return [(x, y, x + w, y + h)]
        pts = _parse_points(gp)
        return [_bbox_from_points(pts)] if pts else []

    if isinstance(gp, Sequence):
        try:
            return judge_carousel.parse_annotation_bboxes(annotation)
        except ValueError:
            return []
    return []


def _time_window(annotation: Mapping[str, Any]) -> Tuple[float, float]:
    # .get(key, fallback) still returns None when the key exists with a null
    # value, so resolve explicitly and drop nulls before falling back
    start = annotation.get("start_time")
    if start is None:
        start = annotation.get("start_time_ms")
    end = annotation.get("end_time")
    if end is None:
        end = annotation.get("end_time_ms")
    if start is None or end is None:
        raise ValueError("annotation is missing start_time/end_time")
    return float(start), float(end)


def _screenshot_scale(
    annotation: Mapping[str, Any], video_width: float, video_height: float
) -> Optional[Tuple[float, float]]:
    meta = annotation.get("metadata") or {}
    shot = meta.get("screenshot_size")
    if (
        shot
        and len(shot) == 2
        and (float(shot[0]), float(shot[1]))
        != (float(video_width), float(video_height))
    ):
        return video_width / float(shot[0]), video_height / float(shot[1])
    return None


def _scale_boxes(
    annotation: Mapping[str, Any],
    boxes: List[BBox],
    video_width: float,
    video_height: float,
) -> List[BBox]:
    scale = _screenshot_scale(annotation, video_width, video_height)
    if scale is None:
        return boxes
    sx, sy = scale
    return [(x1 * sx, y1 * sy, x2 * sx, y2 * sy) for x1, y1, x2, y2 in boxes]


def _copy_time_keys(annotation: Mapping[str, Any], norm: dict) -> dict:
    for key in ("start_time", "end_time", "start_time_ms", "end_time_ms"):
        if key in annotation:
            norm[key] = annotation[key]
    return norm


def _boxes_annotation(annotation: Mapping[str, Any], boxes: List[BBox]) -> dict:
    """Rebuild a judge_carousel-compatible annotation from scaled boxes."""
    corners: List[str] = []
    for x1, y1, x2, y2 in boxes:
        corners.extend((f"({x1},{y1})", f"({x2},{y2})"))
    return _copy_time_keys(annotation, {"grounding_points": corners})


def _scaled_points_annotation(
    annotation: Mapping[str, Any], video_width: float, video_height: float
) -> Optional[dict]:
    """judge_bbox_points / judge_polygon_area-compatible annotation, with the
    reference point strings scaled into video space when needed."""
    scale = _screenshot_scale(annotation, video_width, video_height)
    if scale is None:
        return dict(annotation)
    sx, sy = scale
    gp = annotation.get("grounding_points")
    if not isinstance(gp, Sequence) or isinstance(gp, str):
        return None
    scaled: List[str] = []
    for item in gp:
        pts = _parse_points(item) if isinstance(item, str) else []
        if not pts:
            return None
        scaled.append(",".join(f"({x * sx},{y * sy})" for x, y in pts))
    return _copy_time_keys(
        annotation, {"grounding_type": "points", "grounding_points": scaled}
    )


def _apply_window(
    result: Result, annotation: Mapping[str, Any], done_ms: float
) -> Result:
    """Unify the temporal verdict: spatially-correct results become ``pass``
    iff start_time <= done_ms <= end_time (both bounds inclusive), else
    ``spatial_pass``."""
    if result == "fail":
        return "fail"
    try:
        start, end = _time_window(annotation)
    except ValueError:
        return "fail"
    return "pass" if start <= done_ms <= end else "spatial_pass"


def judge_sample(
    annotation: Mapping[str, Any],
    points_rel: Optional[Sequence[Sequence[float]]],
    done_ms: Any,
    video_width: float,
    video_height: float,
    corner_tol_px: float = DEFAULT_CORNER_TOL_PX,
    *,
    behavior: str,
) -> Result:
    """Judge one answer: a list of 0~1 relative points + completion time.

    points_rel layout depends on the behavior type: one point (point), N
    points one per target box (multi_point), two ordered corners (corners2),
    polygon vertices in order (polygon), or two segment endpoints (swipe).
    """
    if not points_rel:
        return "fail"
    try:
        preds = rels_to_abs(points_rel, video_width, video_height)
        t = float(done_ms)
    except (TypeError, ValueError):
        return "fail"

    if behavior == "swipe":
        return judge_sliding.judge_sliding(annotation, t, preds)

    if behavior == "corners2":
        norm = _scaled_points_annotation(annotation, video_width, video_height)
        if norm is None:
            return "fail"
        res = judge_bbox_points.judge_bbox_points(norm, preds, t, tol_px=corner_tol_px)
        return _apply_window(res, annotation, t)

    if behavior == "polygon":
        norm = _scaled_points_annotation(annotation, video_width, video_height)
        if norm is None:
            return "fail"
        res = judge_polygon_points.judge_polygon_area(norm, preds, t)
        return _apply_window(res, annotation, t)

    boxes = extract_bboxes(annotation)
    if not boxes:
        return "fail"
    boxes = _scale_boxes(annotation, boxes, video_width, video_height)
    res = judge_carousel.judge_grounding(_boxes_annotation(annotation, boxes), preds, t)
    return _apply_window(res, annotation, t)
