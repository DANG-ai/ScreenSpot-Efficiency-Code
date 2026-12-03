"""Qwen3.5-4B grounding prompts (Qwen3-VL conventions).

Qwen3.5 is natively multimodal; its grounding convention follows Qwen3-VL:
JSON with 0-1000 normalized coordinates. Qwen3-VL natively supports
multi-target grounding (JSON arrays of point_2d/bbox_2d entries, see the
official 2d_grounding cookbook), so the multi-point behaviors below are
native formats, not prompt hacks. The model has no official null-action
convention, so the prompt adds one: [-1, -1] when no target. Thinking is
disabled for evaluation (chat_template_kwargs in model.py).
"""

POINT_PROMPT = (
    "Locate the element described by the instruction in this GUI frame and output its center point.\n"
    'Output a JSON object only, in the format {{"point_2d": [x, y]}} where x and y are integers '
    "normalized to the range [0, 1000] relative to the image width and height.\n"
    'If no element matching the instruction is visible in the image, output {{"point_2d": [-1, -1]}} '
    "instead. Do not output anything else.\n"
    "Instruction: {instruction}"
)

CORNERS2_PROMPT = (
    "Locate the region described by the instruction in this GUI frame and output its bounding box.\n"
    'Output a JSON object only, in the format {{"bbox_2d": [x1, y1, x2, y2]}} where (x1, y1) is the '
    "top-left corner and (x2, y2) is the bottom-right corner, as integers normalized to the range "
    "[0, 1000] relative to the image width and height.\n"
    'If no region matching the instruction is visible in the image, output {{"bbox_2d": [-1, -1, -1, -1]}} '
    "instead. Do not output anything else.\n"
    "Instruction: {instruction}"
)

MULTI_POINT_PROMPT = (
    "Locate every element described by the instruction in this GUI frame and output one point per element.\n"
    "Output a JSON array only, in the format "
    '[{{"point_2d": [x, y]}}, {{"point_2d": [x, y]}}, ...] where x and y are integers normalized to '
    "the range [0, 1000] relative to the image width and height.\n"
    "If no element matching the instruction is visible in the image, output "
    '[{{"point_2d": [-1, -1]}}] instead. Do not output anything else.\n'
    "Instruction: {instruction}"
)

POLYGON_PROMPT = (
    "Outline the element described by the instruction in this GUI frame and output the polygon "
    "vertices in order.\n"
    "Output a JSON array only, in the format "
    '[{{"point_2d": [x, y]}}, {{"point_2d": [x, y]}}, ...] listing the vertices in order, where x '
    "and y are integers normalized to the range [0, 1000] relative to the image width and height.\n"
    "If no element matching the instruction is visible in the image, output "
    '[{{"point_2d": [-1, -1]}}] instead. Do not output anything else.\n'
    "Instruction: {instruction}"
)

SWIPE_PROMPT = (
    "Plan the slice path described by the instruction in this GUI frame and output its two endpoints.\n"
    'Output a JSON object only, in the format {{"coordinate": [x1, y1], "coordinate2": [x2, y2]}} '
    "where the slice goes from (x1, y1) to (x2, y2), as integers normalized to the range [0, 1000] "
    "relative to the image width and height.\n"
    "If the action is not applicable to the image, output "
    '{{"coordinate": [-1, -1], "coordinate2": [-1, -1]}} instead. Do not output anything else.\n'
    "Instruction: {instruction}"
)

_BEHAVIOR_PROMPTS = {
    "point": POINT_PROMPT,
    "corners2": CORNERS2_PROMPT,
    "multi_point": MULTI_POINT_PROMPT,
    "polygon": POLYGON_PROMPT,
    "swipe": SWIPE_PROMPT,
}


def build_prompt(instruction: str, behavior: str = "point") -> str:
    template = _BEHAVIOR_PROMPTS.get(behavior)
    if template is None:
        raise ValueError(f"unsupported behavior: {behavior}")
    return template.format(instruction=instruction)
