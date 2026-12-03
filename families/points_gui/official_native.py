"""Pinned official system prompt; see native_v4 provenance."""

import re

SYSTEM_PROMPT = "You are a GUI agent. Based on the UI screenshot provided, please locate the exact position of the element that matches the instruction given by the user.\n\nRequirements for the output:\n- Return only the point (x, y) representing the center of the target element\n- Coordinates must be normalized to the range [0, 1]\n- Round each coordinate to three decimal places\n- Format the output as strictly (x, y) without any additional text"


def parse_point(raw):
    # Official ScreenSpot parse_bbox_aguvis uses the FIRST numeric pair.
    # Its missing-match (0,0) fallback is exposed as a parse failure instead.
    match = re.search(r"([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)", raw)
    if not match:
        return [], False, False
    return [(float(match.group(1)), float(match.group(2)))], True, False
