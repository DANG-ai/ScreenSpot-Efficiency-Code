from typing import Any, Dict, Mapping, Optional, Sequence


def _contains(box: Sequence[float], x: float, y: float) -> bool:
    """Closed-boundary containment, matching eval_element_point_ground's
    left<=x<=right and top<=y<=bottom. Degenerate (zero-area) boxes can only
    be hit by a point exactly on them, same as the official point rule."""
    x1, y1, x2, y2 = (float(v) for v in box)
    return x1 <= x <= x2 and y1 <= y <= y2


def _area(box: Sequence[float]) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(
        0.0, float(box[3]) - float(box[1])
    )


def point_to_candidate(
    point_rel: Sequence[float], options: Sequence[Sequence[float]]
) -> int:
    """Map a 0~1 relative point to a candidate index: the smallest-area
    candidate bbox containing it; -1 when no candidate contains the point.
    (Candidate boxes in this dataset essentially never overlap — 1 pair in
    the first 50 element_ground samples — so the tie-break rarely fires; the
    smallest box is the most specific match, consistent with how a human
    would read overlapping labels.)"""
    x, y = float(point_rel[0]), float(point_rel[1])
    hits = [i for i, box in enumerate(options) if _contains(box, x, y)]
    if not hits:
        return -1
    return min(hits, key=lambda i: _area(options[i]))


def judge_sample(
    sample: Mapping[str, Any], points_rel: Optional[Sequence[Sequence[float]]]
) -> Dict[str, Any]:
    """Judge one answer for one sample.

    sample: one entry of data/derived/<subtask>/annotations.json ("options"
    are 0~1 normalized xyxy in the annotated image, "answer" the gold index).
    points_rel: parsed model output (0~1 relative); only the FIRST point is
    used, mirroring the SSEB pipeline's first-actionable-result rule.

    Returns a detail dict; "verdict" is "pass" iff the mapped candidate
    equals the gold index.
    """
    options = sample["options"]
    gold = int(sample["answer"])
    detail: Dict[str, Any] = {
        "gold_index": gold,
        "gold_letter": chr(ord("A") + gold) if 0 <= gold < 26 else "?",
        "n_options": len(options),
        "pred_index": -1,
        "pred_letter": None,
        "point_rel": None,
        "point_in_gold": False,
        "verdict": "fail",
    }
    if not points_rel:
        return detail
    pt = (float(points_rel[0][0]), float(points_rel[0][1]))
    detail["point_rel"] = [pt[0], pt[1]]
    if _contains(options[gold], pt[0], pt[1]):
        detail["point_in_gold"] = True
    pred = point_to_candidate(pt, options)
    detail["pred_index"] = pred
    if 0 <= pred < 26:
        detail["pred_letter"] = chr(ord("A") + pred)
    detail["verdict"] = "pass" if pred == gold else "fail"
    return detail
