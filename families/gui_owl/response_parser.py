"""Parse native GUI-Owl tool-call JSON without changing model inputs.

The official prompt and 0-1000 coordinate convention are unchanged. Use the
last coordinate-bearing call, as the reference grounder does, but validate
the enclosing JSON instead of searching arbitrary text for integer pairs.
"""

import json
import math
import re

PARSER_VERSION = "gui_owl_tool_call_json_v1"
_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_TAG = re.compile(r"<\s*/?\s*tool_call\b")
_COORDINATE_ACTIONS = {"left_click", "mouse_move"}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("Non-finite JSON constant")


def parse_point(raw, trace=None):
    """Return (relative points, parse_ok, no_action), without repairing text.

    Integers and decimals (including integer-valued decimals) are accepted;
    real fractional coordinates retain their precision. Explanatory prose
    outside complete tool calls is ignored, never used as coordinates.
    Invalid wrappers,
    JSON, tool/action names, booleans, strings, and out-of-range coordinates
    fail closed. No origin point, rounding, clipping, or eval fallback.
    """
    failed = ([], False, False)
    if trace is None:
        trace = {}
    trace.update(
        branch=PARSER_VERSION,
        events=[],
        raw_parsed_object=[],
        candidates=[],
        rejected=[],
        transformations=[],
    )

    def reject(reason):
        trace["failure_reason"] = reason
        trace["events"].append({"event": "reject", "reason": reason})
        trace["rejected"].append(
            {"reason": reason, "candidates_retained": len(trace["candidates"])}
        )
        trace.update(points_rel=[], parse_ok=False, no_action=False)
        return failed

    if not isinstance(raw, str) or not raw.strip() or len(raw) > 128 * 1024:
        return reject("empty_non_string_or_oversize")
    cursor = 0
    last_point = None
    call_count = 0
    try:
        for match in _CALL.finditer(raw):
            if _TAG.search(raw[cursor : match.start()]):
                return reject("unmatched_wrapper_before_call")
            cursor = match.end()
            call_count += 1
            trace["events"].append(
                {
                    "event": "tool_call_matched",
                    "index": call_count - 1,
                    "span": list(match.span()),
                    "raw_json": match.group(1),
                }
            )
            call = json.loads(
                match.group(1),
                object_pairs_hook=_unique_object,
                parse_constant=_reject_constant,
            )
            trace["raw_parsed_object"].append(call)
            if not isinstance(call, dict) or call.get("name") != "computer_use":
                return reject("wrong_tool_or_object_shape")
            arguments = call.get("arguments")
            if not isinstance(arguments, dict):
                return reject("arguments_not_object")
            action = arguments.get("action")
            trace["events"].append(
                {"event": "action_dispatch", "action": action, "index": call_count - 1}
            )
            if action == "terminate":
                # The official prompt explicitly permits terminating an
                # infeasible task. It supplies no geometric point.
                if "coordinate" in arguments:
                    return reject("terminate_has_coordinate")
                continue
            if action not in _COORDINATE_ACTIONS:
                return reject("unsupported_action")
            coordinate = arguments.get("coordinate")
            trace["candidates"].append(
                {"index": call_count - 1, "coordinate": coordinate}
            )
            if not isinstance(coordinate, list) or len(coordinate) != 2:
                return reject("coordinate_not_pair")
            if any(
                type(v) not in (int, float)
                or not math.isfinite(v)
                or not 0 <= v <= 1000
                for v in coordinate
            ):
                return reject("invalid_coordinate_type_range_or_finiteness")
            last_point = (coordinate[0] / 1000, coordinate[1] / 1000)
            trace["transformations"].append(
                {
                    "operation": "divide_by_1000",
                    "input": coordinate,
                    "output": list(last_point),
                    "selected_policy": "last coordinate-bearing valid tool call",
                }
            )
        if not call_count or _TAG.search(raw[cursor:]):
            return reject("missing_call_or_unmatched_trailing_wrapper")
    except (ValueError, TypeError, OverflowError, RecursionError):
        return reject("invalid_json_or_duplicate_key_or_recursion")
    trace["events"].append(
        {
            "event": "return_last_point"
            if last_point is not None
            else "return_terminate_only"
        }
    )
    trace.update(
        parse_ok=True,
        points_rel=[list(last_point)] if last_point is not None else [],
        no_action=last_point is None,
        no_action_reason="explicit_terminate" if last_point is None else None,
        failure_reason=None,
    )
    return ([last_point], True, False) if last_point is not None else ([], True, True)
