import re
from .adapter import smart_resize

_NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def parse_first_native_point(text, width, height, diagnostics=None):
    """Official model-card regex order and integer original-pixel conversion.

    Missing matches are explicit failures instead of dereferencing None.
    Do not execute the action text or add alternate multi-point/box formats.
    """
    events = []
    match = re.search(r"\((\d+),\s*(\d+)\)", text.strip())
    events.append({"step": "integer_pair_search", "matched": bool(match)})
    if not match:
        match = re.search(
            r"\((?:x=)?([-+]?\d*\.\d+|\d+)(?:,\s*(?:y=)?([-+]?\d*\.\d+|\d+))?\)",
            text.strip(),
        )
        events.append({"step": "decimal_or_labeled_fallback", "matched": bool(match)})
    if diagnostics is not None:
        diagnostics.update(
            events=events,
            candidates=[]
            if not match
            else [
                {
                    "span": list(match.span()),
                    "text": match.group(0),
                    "groups": list(match.groups()),
                }
            ],
            transformations=[],
        )
    if not match or match.group(2) is None:
        return [], False, False
    resized_h, resized_w = smart_resize(height, width)
    x = int(float(match.group(1)) / resized_w * width)
    y = int(float(match.group(2)) / resized_h * height)
    if diagnostics is not None:
        diagnostics["transformations"].append(
            {
                "kind": "official_resized_pixel_conversion",
                "native_pair": [float(match.group(1)), float(match.group(2))],
                "resized_wh": [resized_w, resized_h],
                "original_wh": [width, height],
                "pixel_result": [x, y],
                "rounding": "int truncation toward zero",
                "server_resize_verified": False,
            }
        )
    return [(x / width, y / height)], True, False
