"""Safe native action parsing and official resized-pixel to original-pixel mapping.

ScaleCUA's official helper keeps only the first point and turns <box> into a
center. Here the same coordinate convention is retained, while every requested
corner/vertex/segment is preserved. Action strings are parsed, never executed.
"""

import math

MIN_PIXELS = 3136
MAX_PIXELS = 2109744
GEOMETRY_NOTE = (
    "\n\nGrounding output requirement for this screenshot: preserve the complete geometry "
    "requested by the task. Return every requested point, region corner, or polygon vertex "
    "in the requested order using the native <action> coordinate-bearing calls. "
    "For a region, give its requested corners rather than its center. For a sliding "
    "segment, use swipe with explicit from_coord and to_coord. Coordinates are pixels "
    "of the model's resized screenshot. Do not omit requested coordinates."
)


def smart_resize(
    height, width, factor=28, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
):
    """Same algorithm/defaults as ScaleCUA playground/agents/utils.py."""
    if min(height, width) <= 0 or max(height, width) / min(height, width) > 200:
        raise ValueError("Invalid image aspect ratio")
    h, w = (
        max(factor, round(height / factor) * factor),
        max(factor, round(width / factor) * factor),
    )
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h, w = (
            math.floor(height / beta / factor) * factor,
            math.floor(width / beta / factor) * factor,
        )
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h, w = (
            math.ceil(height * beta / factor) * factor,
            math.ceil(width * beta / factor) * factor,
        )
    return h, w
