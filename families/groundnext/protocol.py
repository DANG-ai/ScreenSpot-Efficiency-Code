"""GroundNext native tools and SSEB task extensions; no GT geometry or judge input."""

import json
import math
from pathlib import Path
import re
from time import monotonic_ns as perf_counter_ns

from resources.prompt import messages

SOURCE = Path(__file__).resolve().parent / "resources"
PROMPT_VERSION = "groundnext_sseb_native_tools_v1"
POLYGON_COUNT_PROMPT_VERSION = "groundnext_sseb_contour_count_v1"
BEHAVIORS = ("point", "multi_point", "corners2", "polygon", "swipe")


def official_messages(instruction, width, height):
    return messages({"instruction": instruction}, width, height, False)


def official_helper_messages(instruction, width, height):
    prompt = (
        (SOURCE / "helper_prompt.txt").read_text().format(width=width, height=height)
    )
    return [
        dict(role="system", content=prompt),
        dict(role="user", content="<image>" + instruction),
    ]


def format_official(messages):
    """Equivalent to official Qwen2VL._format_prompt, with one already-placed image."""
    result = ""
    for message in messages:
        role = message["role"]
        content = message["content"]
        if role not in ("system", "user", "assistant"):
            raise ValueError("Unsupported conversation role")
        if not isinstance(content, str):
            content = "".join(
                "<|vision_start|><|image_pad|><|vision_end|>"
                if item["type"] == "image_url"
                else item["text"]
                for item in content
            )
        else:
            content = content.replace(
                "<image>", "<|vision_start|><|image_pad|><|vision_end|>"
            )
        result += f"<|im_start|>{role}\n{content}<|im_end|>\n"
    return result + "<|im_start|>assistant\n"


def benchmark_instruction(instruction, shape, behavior, required_vertices=None):
    if behavior not in BEHAVIORS:
        raise ValueError("Unsupported behavior")
    rules = {
        "point": "Return exactly one computer_use left_click tool call for the requested target.",
        "multi_point": "Return all requested visible targets in ONE reply: one computer_use left_click tool call per distinct target. Determine the count from the task and image. Do not duplicate targets.",
        "corners2": "Return exactly TWO computer_use mouse_move tool calls in ONE reply: top-left crop corner, then bottom-right crop corner. These form one complete localization answer.",
        "polygon": "Return a tight clockwise contour in ONE reply: one computer_use mouse_move tool call per vertex, at least three vertices, without repeating the first vertex.",
        "swipe": "Return exactly TWO computer_use tool calls in ONE reply: mouse_move with the START coordinate, then left_click_drag with the END coordinate. These describe one segment crossing the requested target.",
    }
    if required_vertices is not None:
        if (
            behavior != "polygon"
            or isinstance(required_vertices, bool)
            or not isinstance(required_vertices, int)
            or required_vertices < 3
        ):
            raise ValueError("Expected a contour vertex count >=3")
        rules["polygon"] = (
            f"Return exactly {required_vertices} contour vertices in clockwise order in ONE reply, one computer_use mouse_move tool call per vertex. Do not repeat the first vertex."
        )
    w, h = shape["processed_wh"]
    return (
        instruction
        + "\n\nSSEB response protocol ("
        + PROMPT_VERSION
        + "):\n"
        + (
            "This is one observation in a changing video. If the requested target is absent or cannot be identified, "
            'return only <tool_call>{"name":"computer_use","arguments":{"action":"wait","time":1}}</tool_call>. '
            "Do not click another target instead. "
            + rules[behavior]
            + f" Use absolute pixels on the displayed {w} by {h} image. "
            "Put each call in its own <tool_call> JSON block. Do not execute desktop actions."
        )
    )


def _parse_benchmark_coordinates(raw, shape, behavior):
    """Strict JSON, retained order/floats/signs. No regex digit recovery or GT-driven retry."""
    start = perf_counter_ns()
    out = dict(
        parse_ok=False,
        no_action=False,
        refused=False,
        points_rel=[],
        native_points_px=[],
        original_points_px=[],
        events=[],
        rejected=[],
        tool_call_parsing_ns=[],
        per_action_parsing_ns=[],
        error=None,
        behavior=behavior,
        coordinates_in_bounds=True,
    )
    try:
        if behavior not in BEHAVIORS:
            raise ValueError("Unsupported behavior")
        matches = list(re.finditer(r"<tool_call>(.*?)</tool_call>", raw, re.S))
        out["events"].append(dict(step="find_tool_blocks", count=len(matches)))
        if not matches:
            raise ValueError("Missing/incomplete tool JSON")
        out["incomplete_tool_blocks"] = max(
            raw.count("<tool_call>"), raw.count("</tool_call>")
        ) - len(matches)
        if behavior != "point" and out["incomplete_tool_blocks"]:
            raise ValueError("Missing/incomplete tool JSON")
        calls = []
        for match in matches:
            tick = perf_counter_ns()
            try:
                calls.append(json.loads(match.group(1)))
            except (ValueError, TypeError) as exc:
                calls.append(dict(decode_error=str(exc)))
            finally:
                out["tool_call_parsing_ns"].append(perf_counter_ns() - tick)
        out.update(all_tool_calls=calls, n_tool_blocks=len(calls), tool_calls=calls)
        chosen = calls[:1] if behavior == "point" else calls
        out["selection"] = (
            "first native tool action"
            if behavior == "point"
            else "all calls in this one reply, in original order"
        )
        out["events"].append(
            dict(
                step="select_calls",
                rule=out["selection"],
                selected_indices=list(range(len(chosen))),
            )
        )
        for index, call in enumerate(chosen):
            out["events"].append(dict(step="validate_call", index=index, call=call))
            if not isinstance(call, dict) or call.get("name") != "computer_use":
                raise ValueError("Unexpected tool")
            args = call.get("arguments")
            if not isinstance(args, dict):
                raise ValueError("Missing arguments")
            action = args.get("action")
            if action in ("wait", "terminate"):
                if len(chosen) != 1:
                    raise ValueError("Mixed no-action and coordinate calls")
                out["events"].append(dict(step="explicit_no_action", action=action))
                out.update(parse_ok=True, no_action=True, no_action_kind=action)
                return out
            allowed = (
                "mouse_move",
                "left_click",
                "right_click",
                "middle_click",
                "double_click",
            )
            if behavior == "swipe":
                allowed += ("left_click_drag",)
            if action not in allowed:
                raise ValueError("Unsupported localization action: " + str(action))
            point = args.get("coordinate")
            if not isinstance(point, list) or len(point) != 2:
                raise ValueError("Expected a coordinate pair")
            if any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                for v in point
            ):
                raise ValueError("Expected finite numeric coordinates")
            out["native_points_px"].append(list(point))
        # Preserve invalid counts/positions so a first wrong answer cannot be retried away.
        if behavior == "swipe":
            actions = [c["arguments"]["action"] for c in chosen]
            out["action_sequence_valid"] = actions == ["mouse_move", "left_click_drag"]
            out["action_sequence"] = actions
        tick = perf_counter_ns()
        w, h = shape["processed_wh"]
        ow, oh = shape["original_wh"]
        if any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            or v <= 0
            for v in (w, h, ow, oh)
        ):
            raise ValueError("Invalid coordinate dimensions")
        pts = out["native_points_px"]
        out["events"].append(
            dict(
                step="coordinate_conversion",
                processed_wh=[w, h],
                original_wh=[ow, oh],
                points=pts,
            )
        )
        out.update(
            parse_ok=True,
            points_rel=[[x / w, y / h] for x, y in pts],
            original_points_px=[[x * ow / w, y * oh / h] for x, y in pts],
            coordinates_in_bounds=all(0 <= x <= w and 0 <= y <= h for x, y in pts),
            coordinate_conversion_ns=perf_counter_ns() - tick,
        )
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        out["events"].append(dict(step="reject", reason=str(exc)))
        out["rejected"].append(dict(reason=str(exc)))
        out.update(error=str(exc), parse_ok=False, points_rel=[], original_points_px=[])
    finally:
        out["per_action_parsing_ns"] = list(out["tool_call_parsing_ns"])
        out["parsing_total_ns"] = perf_counter_ns() - start
    return out


def parse_native(raw, shape):
    return parse_benchmark(raw, shape, "point")


def parse_benchmark(raw, shape, behavior):
    from action_audit import track_operations

    return track_operations(
        raw, _parse_benchmark_coordinates(raw, shape, behavior), behavior
    )
