from typing import Any, Mapping, Optional, Sequence, Tuple


def eval_point(sample: Mapping[str, Any], point_rel: Optional[Sequence[float]]) -> str:
    """eval_sample_positive_gt: is the 0~1 click inside the GT bbox (inclusive)?"""
    if point_rel is None:
        return "wrong_format"
    bbox = sample["bbox"]
    w, h = sample["img_size"]
    nb = (bbox[0] / w, bbox[1] / h, bbox[2] / w, bbox[3] / h)
    if nb[0] <= point_rel[0] <= nb[2] and nb[1] <= point_rel[1] <= nb[3]:
        return "correct"
    return "wrong"


def judge_sample(
    sample: Mapping[str, Any],
    points_rel: Sequence[Tuple[float, float]],
    parse_ok: bool = True,
    no_action: bool = False,
) -> str:
    """Score one sample from pipeline output. Only the first point counts
    (behavior="point"); a null action or parse failure maps to wrong_format,
    matching the official `point is None -> wrong_format`."""
    if not parse_ok or no_action or not points_rel:
        return "wrong_format"
    return eval_point(sample, points_rel[0])
