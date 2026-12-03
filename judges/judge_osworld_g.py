from typing import Any, Mapping, Optional, Sequence

BOX_TYPES = {"bbox", "polygon", "refusal"}


def is_point_in_rectangle(point: Sequence[float], rect: Sequence[float]) -> bool:
    return rect[0] <= point[0] <= rect[2] and rect[1] <= point[1] <= rect[3]


def is_point_in_polygon(point: Sequence[float], polygon: Sequence[float]) -> bool:
    """Ray-casting even-odd rule; `polygon` is a flat [x1,y1,x2,y2,...] list.
    Identical to the official _is_point_in_polygon."""
    x, y = point
    n = len(polygon) // 2
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i * 2], polygon[i * 2 + 1]
        xj, yj = polygon[j * 2], polygon[j * 2 + 1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def official_eval(
    coordinate: Sequence[float],
    boxes_type: str,
    boxes_size: Sequence[float],
    boxes_coordinate: Sequence[float],
    image_size: Sequence[float],
) -> bool:
    """Verbatim port of GroundingEval._eval (absolute-or-relative 4-tuple in,
    bool out). Kept for cross-checking; the pipeline uses judge_sample."""
    coordinate = list(coordinate)
    if all(0 <= c <= 1 for c in coordinate):
        coordinate = [c * image_size[i % 2] for i, c in enumerate(coordinate)]
    center = [(coordinate[0] + coordinate[2]) / 2, (coordinate[1] + coordinate[3]) / 2]
    if boxes_type == "bbox":
        rect = [
            boxes_coordinate[0],
            boxes_coordinate[1],
            boxes_coordinate[0] + boxes_size[0],
            boxes_coordinate[1] + boxes_size[1],
        ]
        return is_point_in_rectangle(center, rect)
    if boxes_type == "polygon":
        return is_point_in_polygon(center, boxes_coordinate)
    if boxes_type == "refusal":
        return all(c < 0 for c in center)
    raise ValueError(f"Unknown box type: {boxes_type}")


def judge_sample(
    annotation: Mapping[str, Any],
    points_rel: Optional[Sequence[Sequence[float]]],
    no_action: bool,
    parse_ok: bool = True,
) -> str:
    """Judge one single-step answer -> "pass" / "fail".

    points_rel: 0~1 relative points as returned by GUIAgent.std_output; only
    the first point is scored (OSWorld-G is single-click; multi-point output
    means the model answered its own first click, extra points are ignored —
    officially only one action is parsed per response too).
    no_action: the model's explicit null action == official `wait` -> the
    refusal criterion (negative center).
    """
    box_type = annotation.get("box_type")
    if box_type not in BOX_TYPES:
        raise ValueError(f"Unknown box type: {box_type}")

    if box_type == "refusal":
        # official: correct iff center is negative in both axes; `wait` maps to
        # [-1,-1,-1,-1]. Our no_action is exactly that signal. A parsed point is
        # a (wrong) click; unparseable output officially falls back to [0,0,0,0].
        return "pass" if (no_action and parse_ok) else "fail"

    if no_action or not parse_ok or not points_rel:
        return "fail"

    image_w, image_h = (float(v) for v in annotation["image_size"])
    px, py = (float(points_rel[0][0]) * image_w, float(points_rel[0][1]) * image_h)
    coords = [float(c) for c in annotation["box_coordinates"]]

    if box_type == "bbox":
        rect = [coords[0], coords[1], coords[0] + coords[2], coords[1] + coords[3]]
        return "pass" if is_point_in_rectangle((px, py), rect) else "fail"
    return "pass" if is_point_in_polygon((px, py), coords) else "fail"
