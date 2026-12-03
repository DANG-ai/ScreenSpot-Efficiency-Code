"""UI-TARS-1.5 coordinate actions, parsed as data and never executed.

Parameter aliases follow bytedance/UI-TARS action_parser.py at commit
582f3a7ea5d285ee8ed9e2e84048d1ab01453c49. Unlike its high-level action splitter,
this parser preserves every explicit Action line. It accepts only constant
coordinate strings and the existing SSEB click/drag/wait/finished vocabulary.
Geometric cardinality and correctness remain the unchanged judge's job.
"""

import ast
import io
import math
import re
import tokenize

from common_trace import content_text, empty_parser

POLICY_VERSION = "ui-tars-restricted-ast/1.0"
_MARKER = re.compile(r"(?m)^[ \t]*Action:[ \t]*")
_CLICK_ALIASES = frozenset(("point", "start_point", "start_box"))
_START_ALIASES = frozenset(("start_point", "start_box"))
_END_ALIASES = frozenset(("end_point", "end_box"))
_NULL_ACTIONS = frozenset(("wait", "finished"))


def _coordinate(value):
    if not isinstance(value, str):
        raise ValueError("Coordinate must be an explicit string literal")
    value = value.strip()
    if value.startswith("<point>") and value.endswith("</point>"):
        values = value[len("<point>") : -len("</point>")].split()
        if len(values) != 2:
            raise ValueError("Point tag must contain exactly two numbers")
        values = [float(v) for v in values]
    else:
        # literal_eval accepts numeric tuples only here, not calls or expressions.
        values = ast.literal_eval(value)
        if not isinstance(values, tuple) or len(values) != 2:
            raise ValueError("Coordinate must be a numeric pair, not a box or array")
    if any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
        for v in values
    ):
        raise ValueError("Coordinate must contain finite numbers")
    return [float(v) for v in values]


def _one_alias(kwargs, aliases, description):
    matches = aliases.intersection(kwargs)
    if len(matches) != 1:
        raise ValueError("Expected one unambiguous " + description)
    return _coordinate(kwargs[next(iter(matches))])


def parse_actions(text):
    """Return all action data in order. No eval, exec, GUI calls or GT inputs."""
    if not isinstance(text, str) or not text.strip() or len(text) > 100000:
        raise ValueError("Missing or excessively long action text")
    markers = list(_MARKER.finditer(text))
    if markers:
        excluded_prefix = text[: markers[0].start()]
        body = _MARKER.sub("", text[markers[0].start() :]).strip()
    else:
        excluded_prefix = ""
        body = text.strip()
        # Legacy bare nulls are explicit control signals. Other bare prose is not.
        if not re.fullmatch(r"(?:wait|finished)\s*\(\s*\)", body):
            raise ValueError("Coordinate actions require an explicit Action: section")
    if any(
        t.type == tokenize.COMMENT
        for t in tokenize.generate_tokens(io.StringIO(body).readline)
    ):
        raise ValueError("Comments in an action section are not accepted")
    tree = ast.parse(body, mode="exec")
    if not tree.body or len(tree.body) > 512:
        raise ValueError("Missing or excessive action list")
    actions = []
    for statement in tree.body:
        if not isinstance(statement, ast.Expr) or not isinstance(
            statement.value, ast.Call
        ):
            raise ValueError("Only explicit action calls are accepted")
        call = statement.value
        if not isinstance(call.func, ast.Name) or call.args:
            raise ValueError("Action must be a simple name with keyword arguments only")
        name = call.func.id
        if name not in {"click", "drag", "wait", "finished"}:
            raise ValueError(
                "Native action outside supported SSEB click/drag/null protocol"
            )
        kwargs = {}
        for kw in call.keywords:
            if kw.arg is None or kw.arg in kwargs:
                raise ValueError("Duplicate keyword or keyword expansion is ambiguous")
            if not isinstance(kw.value, ast.Constant) or not isinstance(
                kw.value.value, str
            ):
                raise ValueError(
                    "Dynamic or non-string action parameters are forbidden"
                )
            kwargs[kw.arg] = kw.value.value
        if name in _NULL_ACTIONS:
            if kwargs:
                raise ValueError("Null actions take no arguments")
            points = []
        elif name == "click":
            if set(kwargs) - _CLICK_ALIASES:
                raise ValueError("Unsupported click parameter")
            points = [_one_alias(kwargs, _CLICK_ALIASES, "click coordinate")]
        else:
            if set(kwargs) - (_START_ALIASES | _END_ALIASES):
                raise ValueError("Unsupported drag parameter")
            points = [
                _one_alias(kwargs, _START_ALIASES, "drag start"),
                _one_alias(kwargs, _END_ALIASES, "drag end"),
            ]
        actions.append(
            {"action_type": name, "action_inputs": kwargs, "points_px": points}
        )
    if any(a["action_type"] in _NULL_ACTIONS for a in actions) and any(
        a["points_px"] for a in actions
    ):
        raise ValueError("Null actions cannot be mixed with coordinate actions")
    return actions, excluded_prefix


def parse_model_output(agent, response):
    trace = empty_parser()
    trace.update(policy_version=POLICY_VERSION, branch="tars_restricted_ast")
    agent._parser_trace = trace
    text = content_text(response)
    try:
        actions, excluded_prefix = parse_actions(text)
        trace["raw_parsed_object"] = actions
        trace["events"].append(
            {
                "branch": "tars_restricted_ast",
                "excluded_prefix": excluded_prefix,
                "action_count": len(actions),
            }
        )
        points = [point for action in actions for point in action["points_px"]]
        if not points:
            trace.update(
                parse_ok=True,
                no_action=True,
                no_action_reason="explicit "
                + ",".join(a["action_type"] + "()" for a in actions),
            )
            return [], text, True, True
        context = getattr(agent, "_active_parser_context", None) or {}
        dimensions = context.get("resized", getattr(agent, "_resized", (0, 0)))
        if (
            not isinstance(dimensions, (list, tuple))
            or len(dimensions) != 2
            or any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or v <= 0
                for v in dimensions
            )
        ):
            raise ValueError(
                "Missing or invalid request-local normalization dimensions"
            )
        width, height = dimensions
        for i, (x, y) in enumerate(points):
            trace["candidates"].append(
                {"path": f"$[{i}]", "value": [x, y], "numeric": [x, y]}
            )
            if not (0 <= x <= width and 0 <= y <= height):
                trace["rejected"].append(
                    {
                        "candidate_index": i,
                        "value": [x, y],
                        "reason": "outside coordinate domain",
                        "domain": dimensions,
                    }
                )
        if trace["rejected"]:
            raise ValueError(
                "At least one coordinate outside domain; entire action rejected"
            )
        normalized = [(x / width, y / height) for x, y in points]
        trace["transformations"].append(
            {
                "operation": "normalize",
                "input": points,
                "divisors": list(dimensions),
                "output": normalized,
                "space": "smart_resized_pixels",
                "server_resize_verified": False,
            }
        )
        trace.update(points_rel=normalized, parse_ok=True)
        return normalized, text, True, False
    except (
        ValueError,
        TypeError,
        SyntaxError,
        tokenize.TokenError,
        OverflowError,
        RecursionError,
    ) as exc:
        trace["failure_reason"] = str(exc)
        if not trace["rejected"]:
            trace["rejected"].append({"reason": str(exc), "value": text})
        return [], text, False, False
