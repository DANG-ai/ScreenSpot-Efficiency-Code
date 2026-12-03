"""Parse explicit VISTA point arrays; never infer or complete geometry from labels."""

import re

ADAPTER_VERSION = "vista_native_points_1000_v2"
OFFICIAL_PROMPT = (
    "Output the center point of the position corresponding to the instruction: "
    "{instruction}. The output should just be the coordinates of a point, in the format [x,y]."
)


def sseb_prompt(instruction, behavior="point"):
    """SSEB adaptation of the official point format, with explicit geometry scope."""
    if behavior in {"corners2", "polygon", "swipe"}:
        instruction = re.sub(
            r"original screenshot coordinate system",
            "normalized 0-1000 coordinate system of the full screenshot",
            instruction,
            flags=re.I,
        )
        instruction = instruction.replace(
            "原始截图坐标系", "完整截图的0-1000归一化坐标系"
        )
        task = {
            "corners2": "corner",
            "polygon": "polygon vertex",
            "swipe": "segment endpoint",
        }[behavior]
        text = (
            f"Geometry exception to center-point grounding: return the specified {task}, "
            "not the center of the object. Follow the current subtask below.\n"
            + instruction
            + "\nReturn exactly one point as [x,y], without commentary."
        )
    else:
        text = (
            "Output the center point of the position corresponding to the instruction: "
            f"{instruction}. Return one point in the format [x,y]."
        )
    return (
        text + "\nOutput coordinates use the full screenshot normalized to 0-1000 "
        "on each axis, with the top-left at [0,0] and bottom-right at [1000,1000]. "
        "If the requested target or point cannot be identified in this observation, "
        "return exactly [-1,-1] to decline this observation. This continues video "
        "observation and does not finish the task. Do not return an empty array or prose."
    )
