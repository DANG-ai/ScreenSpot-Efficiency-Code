"""UI-Venus-1.5 grounding prompts (inclusionAI/UI-Venus, UI-Venus-1.5 branch).

Single point behavior keeps the official grounding recipe verbatim: user-only
turn, output a point [x, y] normalized to 0-1000, [-1,-1] for infeasible.

SSEB multi-point behaviors extend the bracket syntax and retain every point.
The official single-point parser instead centers a two-corner bbox. Swipe uses the
SSEB drag action `Drag(start=(x1,y1), end=(x2,y2))` from the paper's
action space (Appendix A.1), coordinates normalized to 0-1000 as everywhere
else in the grounding path.
"""

GROUNDING_PROMPT = """Output the center point of the position corresponding to the following instruction: 
{instruction}. 

The output should just be the coordinates of a point, in the format [x,y]. Additionally, if the task is infeasible (e.g., the task is not related to the image), the output should be [-1,-1]."""

MULTI_POINT_PROMPT = """Output one point per target element corresponding to the following instruction: 
{instruction}. 

The output should just be the coordinates of the points, in the format [x1,y1],[x2,y2],... (one [x,y] pair per target). Additionally, if the task is infeasible (e.g., the task is not related to the image), the output should be [-1,-1]."""

CORNERS2_PROMPT = """Output the top-left and bottom-right corners of the region corresponding to the following instruction: 
{instruction}. 

The output should just be the coordinates of the two corners, in either format [x1,y1],[x2,y2] or [x1,y1,x2,y2] (top-left first, then bottom-right). Coordinates are normalized between 0 and 1000. Additionally, if the task is infeasible (e.g., the task is not related to the image), the output should be [-1,-1]."""

POLYGON_PROMPT = """Output the polygon vertices of the outline of the target corresponding to the following instruction: 
{instruction}. 

The output should just be the coordinates of the vertices in order, in the format [x1,y1],[x2,y2],[x3,y3],... Additionally, if the task is infeasible (e.g., the task is not related to the image), the output should be [-1,-1]."""

SWIPE_PROMPT = """Output the slice path corresponding to the following instruction: 
{instruction}. 

The output should be a drag action with the slice start and end points, in the format Drag(start=(x1,y1), end=(x2,y2)), with coordinates normalized between 0 and 1000. Additionally, if the task is infeasible (e.g., the task is not related to the image), the output should be [-1,-1]."""

_BEHAVIOR_PROMPTS = {
    "point": GROUNDING_PROMPT,
    "multi_point": MULTI_POINT_PROMPT,
    "corners2": CORNERS2_PROMPT,
    "polygon": POLYGON_PROMPT,
    "swipe": SWIPE_PROMPT,
}


def build_prompt(instruction: str, behavior: str = "point") -> str:
    template = _BEHAVIOR_PROMPTS.get(behavior)
    if template is None:
        raise ValueError(f"unsupported behavior: {behavior}")
    return template.format(instruction=instruction)
