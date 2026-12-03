"""SSEB geometry adaptation of UI-TARS-1.5's native Action syntax.

Keeps the original task instruction and smart-resized absolute pixel convention.
The full geometry is one answer on one observation. No annotation geometry or
annotation cardinality is accepted by this builder. Output constraints need a
paired GPU experiment; CPU tests establish only the request contract.
"""

_POINT_ROLE = (
    "You are a GUI agent. You are given a task and your action history, with screenshots. "
    "You need to perform the next action to complete the task."
)
_GEOMETRY_ROLE = (
    "You are a GUI agent. You are given a task with a screenshot. "
    "For this task, return the complete requested geometry for this one screenshot "
    "in a single response, using the native Action syntax. "
    "Each click denotes a coordinate in the answer, not a separate interaction step."
)
_TASK_RULES = {
    "point": "Return one click at the requested target location.",
    "corners2": (
        "Return exactly two clicks in this response: first the top-left corner "
        "of the requested region, then its bottom-right corner. Both corners "
        "refer to this same screenshot."
    ),
    "polygon": (
        "Return one click per vertex of the complete requested outline, in boundary "
        "order, with at least three vertices. The last vertex connects to the first "
        "implicitly. Do not repeat the first vertex as a closing signal."
    ),
    "multi_point": (
        "Return one click per requested distinct target visible in this screenshot. "
        "Include all requested targets in this response, each exactly once."
    ),
    "swipe": (
        "Return one drag containing both its start and end coordinates. These two "
        "endpoints describe one complete gesture on this same screenshot."
    ),
}


def build_prompt(
    instruction: str, behavior: str = "point", *, resized_size=None
) -> str:
    if behavior not in _TASK_RULES:
        raise ValueError(f"unsupported behavior: {behavior}")
    if not isinstance(instruction, str):
        raise ValueError("instruction must be text")
    coordinates = "Use absolute pixel coordinates in the model-processed screenshot."
    if resized_size is not None:
        width, height = resized_size
        if any(
            isinstance(v, bool) or not isinstance(v, int) or v <= 0
            for v in (width, height)
        ):
            raise ValueError("resized_size must contain positive integer dimensions")
        coordinates += (
            f" Its width is {width} pixels and its height is {height} pixels."
        )
    coordinates += (
        " The origin is the top-left corner; x increases rightward and y downward."
    )
    space = (
        "drag(start_point='<point>x1 y1</point>', end_point='<point>x2 y2</point>')"
        if behavior == "swipe"
        else "click(point='<point>x y</point>')"
    )
    role = _POINT_ROLE if behavior == "point" else _GEOMETRY_ROLE
    return (
        role + "\n\n## Output Format\nAction: ...\n"
        "Put each complete action on its own line, prefixed with Action:.\n\n"
        "## Action Space\n" + space + "\nwait()\n\n"
        "## Coordinate Convention\n" + coordinates + "\n\n"
        "## Answer Scope\n" + _TASK_RULES[behavior] + "\n"
        "If the requested target is absent or cannot be localized in the current screenshot, "
        "return only Action: wait(). This means no action on this observation; "
        "the video stream will continue to a later observation. "
        "For a coordinate answer, include the complete geometry now and end the response "
        "without a wait or finished action.\n\n"
        "## User Instruction\n" + instruction
    )
