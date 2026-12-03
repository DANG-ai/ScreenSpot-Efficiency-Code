"""Coordinate conversion helpers.

The pipeline protocol uses 0~1 relative coordinates as the intermediate
representation: each model's std_output() converts its native output space
([0,1] / 0-1000 / resized absolute pixels) into relative (x, y). The eval
side knows the original video resolution and converts back to absolute
video pixels here, which is the space all annotations live in.
"""

from typing import List, Sequence, Tuple

Point = Tuple[float, float]


def rel_to_abs(point: Sequence[float], width: float, height: float) -> Point:
    """Convert one relative (0~1) point to absolute video pixels."""
    if len(point) != 2:
        raise ValueError(f"expected a 2-element point, got {point!r}")
    x, y = float(point[0]), float(point[1])
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise ValueError(f"relative point out of [0,1]: {point!r}")
    return x * width, y * height


def rels_to_abs(
    points: Sequence[Sequence[float]], width: float, height: float
) -> List[Point]:
    return [rel_to_abs(p, width, height) for p in points]
