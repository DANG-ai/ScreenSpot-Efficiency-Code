"""Holo2 SSEB complete-answer contract. No annotation, model, or I/O dependency.

Coordinates always use the documented 0..1000 domain. Counts below come only
from the task definition (one click, two corners/endpoints, >=3 vertices).
Multi-target answers have no reference-derived count or stopping rule.
"""

import copy
import json
import math
import re
from decimal import Decimal, InvalidOperation

VERSION = "holo2-sseb-complete-answer/3.2"
BEHAVIORS = ("point", "corners2", "polygon", "multi_point", "swipe")


class AnswerError(ValueError):
    pass


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise AnswerError("duplicate_json_key:" + key)
        result[key] = value
    return result


def _invalid_constant(value):
    raise AnswerError("nonfinite_json_number:" + value)


def _coordinate(value, *, integer=False):
    # Match official Pydantic numeric conversion only in coordinate slots.
    if isinstance(value, str):
        try:
            numeric = Decimal(value.strip())
        except InvalidOperation as exc:
            raise AnswerError("coordinate_must_be_finite_number") from exc
        if not numeric.is_finite() or not 0 <= numeric <= 1000:
            raise AnswerError("coordinate_outside_0_1000")
        if integer and numeric != numeric.to_integral_value():
            raise AnswerError("point_coordinate_must_be_integer")
        value = (
            int(numeric) if numeric == numeric.to_integral_value() else float(numeric)
        )
    if type(value) not in (int, float) or not math.isfinite(value):
        raise AnswerError("coordinate_must_be_finite_number")
    if integer and value != int(value):
        raise AnswerError("point_coordinate_must_be_integer")
    if not 0 <= value <= 1000:
        raise AnswerError("coordinate_outside_0_1000")
    return value


def _count_bounds(behavior):
    if behavior not in BEHAVIORS:
        raise AnswerError("unsupported_behavior:" + str(behavior))
    if behavior == "point":
        return 1, 1
    if behavior in ("corners2", "swipe"):
        return 2, 2
    return (3, None) if behavior == "polygon" else (1, None)


def _object(properties, required):
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def primary_schema(behavior):
    """Schema for the requested answer."""
    minimum, maximum = _count_bounds(behavior)
    if behavior == "point":
        return {
            "properties": {
                "x": {
                    "description": "The x coordinate, normalized between 0 and 1000.",
                    "maximum": 1000,
                    "minimum": 0,
                    "title": "X",
                    "type": "integer",
                },
                "y": {
                    "description": "The y coordinate, normalized between 0 and 1000.",
                    "maximum": 1000,
                    "minimum": 0,
                    "title": "Y",
                    "type": "integer",
                },
            },
            "required": ["x", "y"],
            "title": "ClickCoordinates",
            "type": "object",
        }
    pair = {
        "type": "array",
        "items": {"type": "number", "minimum": 0, "maximum": 1000},
        "minItems": 2,
        "maxItems": 2,
    }
    points = {"type": "array", "items": pair, "minItems": minimum}
    if maximum is not None:
        points["maxItems"] = maximum
    return _object({"points": points}, ["points"])


def _pair(value, behavior):
    if not isinstance(value, list) or len(value) != 2:
        raise AnswerError("expected_two_coordinate_array")
    return [_coordinate(v, integer=behavior == "point") for v in value]


def _point_object(value, behavior):
    if not isinstance(value, dict):
        raise AnswerError("expected_point_object")
    if {"x", "y"} <= set(value):
        # As in the official coordinate model, metadata does not change x/y.
        if set(value) & {"points", "point_2d", "no_action"}:
            raise AnswerError("conflicting_coordinate_or_control_fields")
        if behavior != "point" and any(re.fullmatch(r"[xy][0-9]+", k) for k in value):
            raise AnswerError("additional_numbered_coordinates_not_metadata")
        return _pair([value["x"], value["y"]], behavior)
    if set(value) in ({"point_2d"}, {"point_2d", "label"}):
        if "label" in value and not isinstance(value["label"], str):
            raise AnswerError("label_must_be_text")
        return _pair(value["point_2d"], behavior)
    raise AnswerError("unsupported_point_object_fields")


def _point_list(value, behavior, *, explicit_points=False):
    if not isinstance(value, list):
        raise AnswerError("points_must_be_array")
    # SSEB task adaptation: an entire flat points array has an unambiguous
    # x,y,x,y order. Preserve every value and its order; never complete an odd
    # array, infer missing vertices, or use the annotation's answer count.
    if (
        explicit_points
        and behavior != "point"
        and value
        and all(type(v) in (int, float, str) for v in value)
    ):
        if len(value) % 2:
            raise AnswerError("flat_points_must_have_even_coordinate_count")
        return [_pair(value[i : i + 2], behavior) for i in range(0, len(value), 2)]
    if all(isinstance(p, list) for p in value):
        return [_pair(p, behavior) for p in value]
    if all(isinstance(p, dict) for p in value):
        if all({"x", "y"} <= set(p) for p in value) or all(
            set(p) <= {"point_2d", "label"} for p in value
        ):
            return [_point_object(p, behavior) for p in value]
    raise AnswerError("homogeneous_nested_coordinate_pairs_required")


def _validate(value, behavior):
    minimum, maximum = _count_bounds(behavior)
    if isinstance(value, dict) and set(value) == {"no_action"}:
        if value["no_action"] is not True:
            raise AnswerError("no_action_must_be_true")
        return [], True
    if isinstance(value, dict):
        if set(value) == {"points"}:
            points = _point_list(value["points"], behavior, explicit_points=True)
        elif behavior == "point" and {"x", "y"} <= set(value):
            points = [_point_object(value, behavior)]
        else:
            raise AnswerError("expected_points_object")
    elif isinstance(value, list):
        if (
            len(value) == 1
            and isinstance(value[0], dict)
            and set(value[0]) == {"points"}
        ):
            return _validate(value[0], behavior)
        points = _point_list(value, behavior)
    else:
        raise AnswerError("expected_complete_coordinate_object_or_array")
    if len(points) < minimum or (maximum is not None and len(points) > maximum):
        raise AnswerError("point_count_invalid_for_task_definition")
    return points, False


def decode_answer(text, behavior, *, allow_fence=True):
    """Decode the entire value. No substring salvage or inference from prose."""
    if not isinstance(text, str) or not text.strip():
        raise AnswerError("empty_answer")
    candidate = text.strip()
    if allow_fence:
        fence = re.fullmatch(r"```(?:json)?[ \t]*\r?\n([\s\S]*?)\r?\n```", candidate)
        if fence:
            candidate = fence.group(1)
    try:
        value = json.loads(
            candidate,
            object_pairs_hook=_unique_object,
            parse_constant=_invalid_constant,
        )
        points, no_action = _validate(value, behavior)
    except AnswerError:
        raise
    except (ValueError, TypeError, RecursionError, OverflowError) as exc:
        raise AnswerError(
            "invalid_complete_json_or_structure:" + type(exc).__name__
        ) from exc
    return points, no_action, value


def _text(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(
        isinstance(p, dict)
        and p.get("type") == "text"
        and isinstance(p.get("text"), str)
        for p in value
    ):
        return "".join(p["text"] for p in value)
    raise AnswerError("nontext_answer_channel")


def parse_model_output(agent, response, family="holo2"):
    """GUIAgent return contract, with explicit channel and failure diagnostics."""
    p = {
        "policy_version": VERSION,
        "branch": None,
        "events": [],
        "raw_parsed_object": None,
        "candidates": [],
        "rejected": [],
        "transformations": [],
        "points_rel": [],
        "parse_ok": False,
        "no_action": False,
        "no_action_reason": None,
        "failure_reason": None,
        "answer_channel": None,
    }
    agent._parser_trace = p
    raw = ""
    try:
        if family != "holo2":
            raise AnswerError("holo2_only_parser")
        choices = response.get("choices") if isinstance(response, dict) else None
        if (
            not isinstance(choices, list)
            or len(choices) != 1
            or not isinstance(choices[0], dict)
        ):
            raise AnswerError("expected_one_response_choice")
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict):
            raise AnswerError("missing_message")
        content = _text(message.get("content"))
        reasons = [_text(message.get(k)) for k in ("reasoning", "reasoning_content")]
        nonempty_reasons = [r for r in reasons if r.strip()]
        raw = (
            content
            if content.strip()
            else (nonempty_reasons[0] if nonempty_reasons else "")
        )
        if choice.get("finish_reason") != "stop":
            raise AnswerError(
                "output_token_limit"
                if choice.get("finish_reason") == "length"
                else "response_not_normally_finished"
            )
        if (
            message.get("refusal")
            or message.get("tool_calls")
            or message.get("function_call")
        ):
            raise AnswerError("refusal_or_tool_call_is_not_coordinate_answer")
        if (
            not content.strip()
            and len(nonempty_reasons) == 2
            and nonempty_reasons[0].strip() != nonempty_reasons[1].strip()
        ):
            raise AnswerError("conflicting_reasoning_fields")
        reason = nonempty_reasons[0] if nonempty_reasons else ""
        context = getattr(agent, "_active_parser_context", None) or {}
        behavior = context.get("behavior", getattr(agent, "_behavior", "point"))
        if content.strip():
            points, no_action, value = decode_answer(content, behavior)
            p["answer_channel"] = "content"
            # Official localization consumes message.content. A thought may
            # contain draft coordinates that the final answer later revises.
            # Never let those drafts reject or replace a complete final answer.
            if reason.strip():
                p["events"].append(
                    {"branch": "final_content_authoritative_reasoning_not_scored"}
                )
        else:
            points, no_action, value = decode_answer(
                reason, behavior, allow_fence=False
            )
            p["answer_channel"] = "reasoning_answer_only"
        p["raw_parsed_object"] = copy.deepcopy(value)
        if (
            isinstance(value, dict)
            and isinstance(value.get("points"), list)
            and value["points"]
            and not isinstance(value["points"][0], (list, dict))
        ):
            p["transformations"].append(
                {
                    "operation": "reshape_complete_flat_points_xy_pairs",
                    "input": value["points"],
                    "output": points,
                }
            )
        p["candidates"] = [{"index": i, "value": pair} for i, pair in enumerate(points)]
        normalized = [(x / 1000, y / 1000) for x, y in points]
        p["transformations"].append(
            {
                "operation": "normalize",
                "divisors": [1000, 1000],
                "input": points,
                "output": normalized,
                "space": "normalized_0_1000",
            }
        )
        p.update(
            branch="explicit_no_action" if no_action else "complete_coordinate_answer",
            points_rel=normalized,
            parse_ok=True,
            no_action=no_action,
            no_action_reason="target_not_visible_continue_stream"
            if no_action
            else None,
        )
        p["events"].append(
            {"branch": p["branch"], "answer_channel": p["answer_channel"]}
        )
        return normalized, raw, True, no_action
    except AnswerError as exc:
        p.update(branch="rejected_complete_answer", failure_reason=str(exc))
        p["rejected"].append({"reason": str(exc)})
        p["events"].append({"branch": p["branch"], "reason": str(exc)})
        return [], raw, False, False
