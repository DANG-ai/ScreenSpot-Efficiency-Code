"""Official Holo2 localization wording with minimal SSEB task extensions."""

import json
import re
from base import load_sibling

protocol = load_sibling(__file__, "protocol.py")
_BEHAVIOR_ASKS = {
    "point": "Localize an element on the GUI image according to the provided target and output a click position.",
    "corners2": "Localize the requested region and output exactly two corners: top-left first, then bottom-right.",
    "polygon": "Outline the requested object with the complete ordered polygon vertices. Use at least three vertices. Do not repeat the first vertex as a closing signal.",
    "multi_point": "Localize every requested target. Return the complete list with one position per target in this image. Do not return only the next target.",
    "swipe": "Localize one complete slice path on this image. Return exactly two positions: the start, then the end of the same slice.",
}


def normalize_instruction(instruction):
    """Replace the known output-unit clause, preserving the target description."""
    # The dataset's last Return clause is an output instruction, not a target
    # label. Replacing only that clause avoids rewriting quoted object names.
    return re.sub(
        r"(?i)(Return (?:the )?vertex coordinates(?: in clockwise order)? )in the original screenshot coordinate system",
        r"\1using coordinates normalized to 0-1000 relative to the displayed image",
        instruction,
    )


def build_prompt(instruction, behavior="point"):
    if behavior not in _BEHAVIOR_ASKS:
        raise ValueError("unsupported behavior: " + str(behavior))
    schema = protocol.primary_schema(behavior)
    schema_text = (
        str(schema)
        if behavior == "point"
        else json.dumps(schema, separators=(",", ":"))
    )
    lines = [
        _BEHAVIOR_ASKS[behavior],
        "     * You must output a valid JSON following the format: " + schema_text,
    ]
    if behavior != "point":
        lines.append(
            "Coordinates are normalized to 0-1000 relative to the displayed image."
        )
    lines += [
        'If the target is not visible, output {"no_action":true}.',
        "     Your target is:",
        normalize_instruction(instruction),
    ]
    return "\n".join(lines)
