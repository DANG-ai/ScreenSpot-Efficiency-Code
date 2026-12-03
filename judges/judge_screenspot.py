def point_in_bbox(bbox, x, y):
    """bbox = [x, y, w, h] absolute pixels; (x, y) absolute pixels; inclusive."""
    bx, by, bw, bh = (float(v) for v in bbox)
    return bx <= x <= bx + bw and by <= y <= by + bh


def judge_point(bbox, point_rel, img_width, img_height):
    """One 0~1 relative point vs the GT bbox. Returns True iff inside."""
    if point_rel is None:
        return False
    x = float(point_rel[0]) * img_width
    y = float(point_rel[1]) * img_height
    return point_in_bbox(bbox, x, y)


def judge_sample(annotation, points_rel, img_width, img_height):
    """Score one answer: 'pass' or 'fail'.

    A single click is expected; when the model emitted several points the
    FIRST one decides (the official parsers likewise take the first match).
    An empty/unparseable answer fails.
    """
    if not points_rel:
        return "fail"
    return (
        "pass"
        if judge_point(annotation["bbox"], points_rel[0], img_width, img_height)
        else "fail"
    )
