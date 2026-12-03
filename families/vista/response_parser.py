"""Strict VISTA parsing plus separately labelled, conservative recovery.

No changes to prompts, sampling, token limits or coordinate values. Recovery
only reads a complete leading JSON point; it never searches prose for a point,
takes two values from a larger array, clamps, rounds, or repairs broken JSON.
"""

import json
import math
import re

PARSER_VERSION = "vista_strict_and_leading_point_v1"
POLICIES = {"strict", "tolerant"}


def _reject_constant(value):
    raise ValueError("Nonstandard JSON numeric constant")


_DECODER = json.JSONDecoder(parse_constant=_reject_constant)


def _failure(reason):
    return {"parse_ok": False, "native_point": None, "points_rel": [], "reason": reason}


def _point_result(value):
    if not isinstance(value, list) or len(value) != 2:
        return _failure("expected_exactly_two_coordinates")
    if any(type(v) not in (int, float) for v in value):
        return _failure("coordinates_must_be_numbers")
    if value == [-1, -1]:
        return {
            "parse_ok": True,
            "native_point": value,
            "points_rel": [],
            "no_action": True,
            "reason": None,
        }
    if any(not 0 <= v <= 1000 for v in value):
        return _failure("coordinate_out_of_range_or_nonfinite")
    if any(not math.isfinite(v) for v in value):
        return _failure("coordinate_out_of_range_or_nonfinite")
    return {
        "parse_ok": True,
        "native_point": value,
        "points_rel": [[value[0] / 1000, value[1] / 1000]],
        "reason": None,
    }


def _ambiguous_suffix(text):
    # Extra coordinate candidates/JSON delimiters are not explanatory text.
    if any(c in text for c in "[]{}") or re.search(r"\(\s*[-+]?\d[^()]*,", text):
        return True
    try:
        _DECODER.raw_decode(text.lstrip())
        return True  # A second JSON value, including a number/null/string.
    except (ValueError, TypeError, OverflowError, RecursionError):
        return False


def analyze_output(raw):
    report = {
        "parser_version": PARSER_VERSION,
        "strict": _failure("invalid_text"),
        "tolerant": _failure("invalid_text"),
        "recovered": False,
        "format_anomaly": False,
        "trailing_text": "",
        "json_prefix_end": None,
    }
    if not isinstance(raw, str) or not raw.strip() or len(raw) > 128 * 1024:
        return report
    text = raw.strip()
    try:
        report["strict"] = _point_result(_DECODER.decode(text))
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        report["strict"] = _failure("invalid_json")
        report["strict"]["detail"] = str(exc)
    if report["strict"]["parse_ok"]:
        report["tolerant"] = dict(report["strict"])
        return report
    try:
        value, end = _DECODER.raw_decode(text)
        tail = text[end:]
        report.update(
            json_prefix_end=end, trailing_text=tail, format_anomaly=bool(tail.strip())
        )
        candidate = _point_result(value)
        if candidate["parse_ok"] and tail.strip() and _ambiguous_suffix(tail):
            candidate = _failure("ambiguous_or_structural_trailing_data")
        report["tolerant"] = candidate
        report["recovered"] = candidate["parse_ok"]
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        report["tolerant"] = _failure("no_complete_leading_json_point")
        report["tolerant"]["detail"] = str(exc)
    return report


def select_result(report, policy="strict"):
    if policy not in POLICIES:
        raise ValueError("Unknown VISTA output parse policy")
    result = report[policy]
    return (
        [tuple(p) for p in result["points_rel"]],
        result["parse_ok"],
        result.get("no_action", False),
    )
