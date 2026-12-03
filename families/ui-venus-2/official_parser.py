import re


def extract_coordinates_qwen35(response):
    """
    Extract [x, y] coordinates from Qwen3.5-style model response.

    Handles:
      - "[x,y]"              → point
      - "[x1,y1,x2,y2]"      → center of bbox
      - "[x1,y1], [x2,y2]"   → center of two-point bbox
      - "[-1,-1]"            → infeasible (returns None)

    Returns:
        (list[float, float], str) or (None, None)
    """
    text = response.strip()

    # Pattern: [x1,y1,x2,y2] (4 numbers in one bracket pair)
    m = re.search(r"\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]", text)
    if m:
        x1, y1, x2, y2 = (
            float(m.group(1)),
            float(m.group(2)),
            float(m.group(3)),
            float(m.group(4)),
        )
        # If all zeros or [-1,-1,...], treat as infeasible
        if x1 == -1 and y1 == -1:
            return None, "infeasible"
        return [(x1 + x2) / 2, (y1 + y2) / 2], "bbox4_center"

    # Pattern: [x1,y1], [x2,y2] (two bracket pairs)
    m = re.search(
        r"\[\s*(\d+)\s*,\s*(\d+)\s*\]\s*,\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]", text
    )
    if m:
        x1, y1, x2, y2 = (
            float(m.group(1)),
            float(m.group(2)),
            float(m.group(3)),
            float(m.group(4)),
        )
        if x1 == -1 and y1 == -1:
            return None, "infeasible"
        return [(x1 + x2) / 2, (y1 + y2) / 2], "two_point_center"

    # Pattern: [x, y] (2 numbers in one bracket pair)
    m = re.search(r"\[\s*(-?\d+)\s*,\s*(-?\d+)\s*\]", text)
    if m:
        x, y = float(m.group(1)), float(m.group(2))
        if x == -1 and y == -1:
            return None, "infeasible"
        return [x, y], "point2d"

    # Fallback: try pred_2_point logic (extract all numbers)
    floats = re.findall(r"-?\d+\.?\d*", text)
    floats = [float(num) for num in floats]
    if len(floats) == 2:
        if floats[0] == -1 and floats[1] == -1:
            return None, "infeasible"
        return floats, "fallback_2nums"
    elif len(floats) >= 4:
        if floats[0] == -1 and floats[1] == -1:
            return None, "infeasible"
        return [
            (floats[0] + floats[2]) / 2,
            (floats[1] + floats[3]) / 2,
        ], "fallback_4nums"

    return None, None


DEFAULT_USER_PROMPT = (
    "Output the center point of the position corresponding to the following instruction: \n"
    "{instruction}. \n\n"
    "The output should just be the coordinates of a point, in the format [x,y]. "
    "Additionally, if the task is infeasible (e.g., the task is not related to the image), "
    "the output should be [-1,-1]."
)
