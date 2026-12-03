"""SE-GUI native protocol; no annotation, timing, or scoring logic here."""

import json
import math
from pathlib import Path
import re
from time import perf_counter_ns

OFFICIAL = Path(__file__).resolve().parent / "official"


def official_system_template():
    return (OFFICIAL / "system_template.txt").read_text(encoding="utf-8")


def geometry(processor, width, height):
    # Same function and parameters as the selected repository reference.
    from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import smart_resize

    p = processor.image_processor
    rh, rw = smart_resize(
        height,
        width,
        factor=p.patch_size * p.merge_size,
        min_pixels=p.min_pixels,
        max_pixels=p.max_pixels,
    )
    return {
        "original_wh": [width, height],
        "processed_wh": [rw, rh],
        "min_pixels": p.min_pixels,
        "max_pixels": p.max_pixels,
        "factor": p.patch_size * p.merge_size,
    }


def system_prompt(shape):
    rw, rh = shape["processed_wh"]
    return (
        official_system_template()
        .replace("{{screen_width}}", str(rw))
        .replace("{{screen_height}}", str(rh))
    )


def parse_native(raw, shape):
    """First tool call only, matching selected repository reference's point-action whitelist.

    Retain the native pixel pair; divide by processed W/H for SSEB's 0..1
    protocol. Never clamp invalid/out-of-range values into valid answers.
    """
    match = re.search(r"<tool_call>(.*?)</tool_call>", raw, re.DOTALL)
    result = {
        "parse_ok": False,
        "no_action": False,
        "points_rel": [],
        "native_points_px": [],
        "original_points_px": [],
        "error": None,
        "events": [],
        "transformations": [],
        "rejected": [],
    }
    try:
        if not match:
            raise ValueError("No tool_call block")
        call = json.loads(match.group(1))
        result["first_tool_call"] = call
        result["events"].append(dict(step="first_tool_decoded", candidate=call))
        args = call["arguments"]
        if call["name"] != "computer_use":
            raise ValueError("Unexpected tool name")
        if args["action"] in ("wait", "terminate"):
            result.update(parse_ok=True, no_action=True)
            return result
        if args["action"] not in (
            "mouse_move",
            "left_click",
            "right_click",
            "double_click",
        ):
            raise ValueError(
                "Not a point action supported by selected repository reference parser"
            )
        point = args.get("coordinate")
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError("Expected exactly two coordinate values")
        if any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            for v in point
        ):
            raise ValueError("Coordinates must be finite numbers")
        x, y = point
        rw, rh = shape["processed_wh"]
        ow, oh = shape["original_wh"]
        if not (0 <= x <= rw and 0 <= y <= rh):
            raise ValueError("Coordinates outside processed image")
        result.update(
            parse_ok=True,
            native_points_px=[[x, y]],
            points_rel=[[x / rw, y / rh]],
            original_points_px=[[x * ow / rw, y * oh / rh]],
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        result["error"] = str(exc)
        result["rejected"].append(dict(reason=str(exc)))
    if result["points_rel"]:
        result["transformations"].append(
            dict(
                operation="processor_pixels_to_relative_and_original",
                input=result["native_points_px"],
                processed_wh=shape["processed_wh"],
                original_wh=shape["original_wh"],
                output=result["points_rel"],
            )
        )
    return result


BEHAVIORS = ("point", "multi_point", "corners2", "polygon", "swipe")
PROMPT_VERSION = "segui_sseb_native_tools_v1"
POLYGON_COUNT_PROMPT_VERSION = "se-gui_sseb_contour_count_v2"


def benchmark_instruction(instruction, shape, behavior, required_vertices=None):
    """Adapt only task/response protocol. No target boxes, correct coordinates or time windows; an explicit contour count is allowed."""
    if behavior not in BEHAVIORS:
        raise ValueError("Unsupported behavior: " + behavior)
    rw, rh = shape["processed_wh"]
    rules = {
        "point": "Return exactly one computer_use left_click tool call at the center of the requested target.",
        "multi_point": "Return all requested visible targets in ONE answer: one computer_use left_click tool call per distinct target. Do not duplicate targets. Determine the number from the screenshot, not an assumed count.",
        "corners2": "Return exactly TWO computer_use mouse_move tool calls in ONE answer: first the top-left crop corner, then the bottom-right crop corner. These are localization coordinates, not two separate attempts.",
        "polygon": "Return a tight polygon in ONE answer: one computer_use mouse_move tool call per vertex in clockwise order, at least three vertices. Do not repeat the first vertex at the end.",
        "swipe": "Return exactly TWO computer_use tool calls in ONE answer: mouse_move with the start coordinate, then left_click_drag with the end coordinate, so the segment crosses the requested visible target.",
    }
    if required_vertices is not None:
        if (
            behavior != "polygon"
            or isinstance(required_vertices, bool)
            or not isinstance(required_vertices, int)
            or required_vertices < 3
        ):
            raise ValueError("Contour task requires an integer vertex count >= 3")
        rules["polygon"] = (
            f"Return exactly {required_vertices} contour vertices in ONE answer, "
            "one computer_use mouse_move tool call per vertex in clockwise order. "
            "Do not repeat the first vertex at the end. This is one complete contour answer."
        )
    extension = (
        "\n\nSSEB response protocol ("
        + (
            POLYGON_COUNT_PROMPT_VERSION
            if required_vertices is not None
            else PROMPT_VERSION
        )
        + "):\n"
        "This screenshot is one observation in a changing video. Do not guess a location for an absent target. "
        "If the requested target is not currently visible or cannot be identified, return only "
        '<tool_call>{"name":"computer_use","arguments":{"action":"wait","time":1}}</tool_call> '
        "with no coordinate. Do not click another object instead.\n"
        + rules[behavior]
        + "\n"
        f"Use the tool display coordinate system, width {rw}, height {rh}, for ALL returned coordinates, "
        "including when the original instruction mentions original screenshot pixels. "
        "Keep each tool call in its own <tool_call> JSON block. Do not actually execute any desktop action."
    )
    return instruction + extension


def _parse_benchmark_coordinates(raw, shape, behavior):
    """Parse one complete benchmark answer; preserve count/order and wrong coordinates.

    Point keeps the selected repository reference's first-call policy. Multi-coordinate tasks
    collect all calls of this ONE answer, never across later video requests.
    Numeric out-of-range answers remain actionable and are failed by the
    unchanged judge, rather than silently allowing another attempt.
    """
    result = {
        "parse_ok": False,
        "no_action": False,
        "points_rel": [],
        "native_points_px": [],
        "original_points_px": [],
        "error": None,
        "behavior": behavior,
        "coordinates_in_bounds": True,
        "tool_call_parsing_ns": [],
        "events": [],
        "transformations": [],
        "rejected": [],
    }
    start = perf_counter_ns()
    try:
        if behavior not in BEHAVIORS:
            raise ValueError("Unsupported behavior")
        matches = list(re.finditer(r"<tool_call>(.*?)</tool_call>", raw, re.DOTALL))
        result["n_tool_blocks"] = len(matches)
        result["events"].append(dict(step="find_tool_blocks", count=len(matches)))
        if not matches or raw.count("<tool_call>") != raw.count("</tool_call>"):
            raise ValueError("Missing or incomplete tool_call block")
        calls = []
        chosen = matches[:1] if behavior == "point" else matches
        result["events"].append(
            dict(step="select_tool_blocks", behavior=behavior, count=len(chosen))
        )
        for match in chosen:
            tick = perf_counter_ns()
            try:
                call = json.loads(match.group(1))
                result["events"].append(dict(step="decode_tool", candidate=call))
            finally:
                result["tool_call_parsing_ns"].append(perf_counter_ns() - tick)
            if not isinstance(call, dict) or call.get("name") != "computer_use":
                raise ValueError("Unexpected tool call")
            args = call.get("arguments")
            if not isinstance(args, dict):
                raise ValueError("Expected argument object")
            calls.append(call)
            result["tool_calls"] = calls
            if args.get("action") in ("wait", "terminate"):
                if len(calls) != 1 or (behavior != "point" and len(chosen) != 1):
                    raise ValueError("Mixed no-action and coordinates in one answer")
                result["events"].append(
                    dict(step="native_no_action", action=args.get("action"))
                )
                result.update(parse_ok=True, no_action=True, tool_calls=calls)
                return result
            permitted = ("mouse_move", "left_click", "right_click", "double_click")
            if behavior == "swipe":
                permitted += ("left_click_drag",)
            if args.get("action") not in permitted:
                raise ValueError("Unsupported action for this task")
            point = args.get("coordinate")
            if not isinstance(point, list) or len(point) != 2:
                raise ValueError("Expected exactly two coordinate numbers")
            if any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                for v in point
            ):
                raise ValueError("Coordinates must be finite numbers")
            result["native_points_px"].append(point)
        rw, rh = shape["processed_wh"]
        ow, oh = shape["original_wh"]
        result.update(
            parse_ok=True,
            tool_calls=calls,
            coordinates_in_bounds=all(
                0 <= x <= rw and 0 <= y <= rh for x, y in result["native_points_px"]
            ),
            points_rel=[[x / rw, y / rh] for x, y in result["native_points_px"]],
            original_points_px=[
                [x * ow / rw, y * oh / rh] for x, y in result["native_points_px"]
            ],
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        result["rejected"].append(dict(reason=str(exc)))
        result.update(
            parse_ok=False, points_rel=[], original_points_px=[], error=str(exc)
        )
    finally:
        result["parsing_total_ns"] = perf_counter_ns() - start
    if result["points_rel"]:
        result["transformations"].append(
            dict(
                operation="processor_pixels_to_relative_and_original",
                input=result["native_points_px"],
                processed_wh=shape["processed_wh"],
                original_wh=shape["original_wh"],
                output=result["points_rel"],
            )
        )
    return result


def parse_benchmark(raw, shape, behavior):
    from action_audit import track_operations

    return track_operations(
        raw, _parse_benchmark_coordinates(raw, shape, behavior), behavior
    )
