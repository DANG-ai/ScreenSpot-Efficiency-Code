"""Pinned OpenCUA grounding prompt and non-executing pyautogui AST parser."""

import ast, math, re
from pathlib import Path
from time import perf_counter_ns

SOURCE = Path(__file__).resolve().parent / "resources"
PROMPT_VERSION = "opencua_sseb_pyautogui_v1"
PARSER_VERSION = "opencua_pyautogui_ast_v3_actual_operation_tracking"
POLYGON_COUNT_PROMPT_VERSION = "opencua_sseb_contour_count_v1"
BEHAVIORS = ("point", "corners2", "multi_point", "polygon", "swipe")
CLICK_ACTIONS = ("click", "doubleClick", "rightClick", "leftClick", "middleClick")
POINT_ACTIONS = CLICK_ACTIONS + ("moveTo",)
ALLOWED = POINT_ACTIONS + (
    "dragTo",
    "mouseDown",
    "mouseUp",
    "sleep",
    "wait",
    "scroll",
    "hscroll",
    "vscroll",
    "press",
    "hotkey",
    "write",
    "typewrite",
)


def official_messages(instruction, width=None, height=None):
    return [
        dict(role="system", content=(SOURCE / "system.txt").read_text()),
        dict(
            role="user",
            content=[
                dict(
                    type="image_url", image_url=dict(url="<image supplied separately>")
                ),
                dict(type="text", text=instruction),
            ],
        ),
    ]


def format_official(messages):
    from jinja2 import Environment, StrictUndefined

    template = Environment(undefined=StrictUndefined).from_string(
        (SOURCE / "chat_template.jinja").read_text()
    )
    return template.render(messages=messages, add_generation_prompt=True)


def benchmark_instruction(instruction, shape, behavior, required_vertices=None):
    if behavior not in BEHAVIORS:
        raise ValueError("Unknown behavior")
    rules = {
        "point": "Return exactly one pyautogui.click(x=..., y=...) for the requested target.",
        "corners2": "Return exactly TWO pyautogui.moveTo(x=..., y=...) calls in one reply: top-left crop corner, then bottom-right crop corner.",
        "multi_point": "Return all requested visible targets in ONE reply, one pyautogui.click(x=..., y=...) per distinct target. Determine the count from the task and screenshot. Do not duplicate targets.",
        "polygon": "Return the tight clockwise contour in one reply using pyautogui.moveTo(x=..., y=...), one call per vertex; do not repeat the first vertex.",
        "swipe": 'Return pyautogui.moveTo(x=START_X, y=START_Y) followed by pyautogui.dragTo(x=END_X, y=END_Y, duration=1, button="left") in the SAME reply. This is one complete segment crossing the requested target.',
    }
    if required_vertices is not None:
        if (
            behavior != "polygon"
            or isinstance(required_vertices, bool)
            or not isinstance(required_vertices, int)
            or required_vertices < 3
        ):
            raise ValueError("Invalid contour count")
        rules["polygon"] = (
            f"Return exactly {required_vertices} clockwise contour vertices in one reply, one pyautogui.moveTo call per vertex; do not repeat the first vertex."
        )
    w, h = shape["processed_wh"]
    return (
        instruction
        + "\n\nSSEB response protocol ("
        + PROMPT_VERSION
        + "):\n"
        + (
            "This is one observation in a changing video. If the requested target is absent or cannot be identified, "
            "return only pyautogui.sleep(1); do not act on another target. "
            + rules[behavior]
            + f" Coordinates are absolute pixels in the {w} by {h} smart-resized image. "
            "Use a Python code block with literal numbers; no variables, calculations or loops. Do not execute desktop actions."
        )
    )


def number(node):
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        v = node.value
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = number(node.operand)
        v = -v if isinstance(node.op, ast.USub) else v
    else:
        raise ValueError("Expected literal finite numeric parameter")
    if not math.isfinite(v):
        raise ValueError("Nonfinite number")
    return v


def literal(node):
    if isinstance(node, ast.Constant) and isinstance(
        node.value, (str, int, float, bool, type(None))
    ):
        return node.value
    if isinstance(node, ast.UnaryOp):
        return number(node)
    if isinstance(node, (ast.List, ast.Tuple)):
        return [literal(n) for n in node.elts]
    raise ValueError("Dynamic expression is not supported; reply is never executed")


def parse_benchmark(raw, shape, behavior, *, first_actual=True):
    started = perf_counter_ns()
    out = dict(
        parse_ok=False,
        no_action=False,
        refused=False,
        points_rel=[],
        native_points_px=[],
        original_points_px=[],
        native_actions=[],
        all_actions=[],
        per_action_parsing_ns=[],
        ast_entry_parsing_ns=[],
        ast_block_parsing_ns=[],
        tool_call_parsing_ns=[],
        coordinate_conversion_ns=None,
        error=None,
        behavior=behavior,
        coordinates_in_bounds=True,
        selection="first action for point; same-reply actions otherwise",
        parser_version=PARSER_VERSION,
    )
    out["selection"] = (
        "first actual non-wait action"
        if behavior == "point" and first_actual
        else "first click, otherwise first supported action"
        if behavior == "point"
        else "same-reply actions"
    )
    try:
        if behavior not in BEHAVIORS or not isinstance(raw, str):
            raise ValueError("Invalid parser input")
        fences = list(re.finditer(r"```(?:python|py)?\s*\n(.*?)```", raw, re.S | re.I))
        if raw.count("```") % 2:
            raise ValueError("Unclosed code fence")
        blocks = [m.group(1) for m in fences] if fences else [raw.strip()]
        aliases = {"pyautogui": "pyautogui", "time": "time"}
        for block_index, code in enumerate(blocks):
            block_tick = perf_counter_ns()
            try:
                tree = ast.parse(code)
            except SyntaxError as exc:
                out["all_actions"].append(
                    dict(
                        kind="block_error",
                        error="Invalid Python syntax",
                        block=block_index,
                    )
                )
                if behavior == "point" and out["native_actions"]:
                    continue
                raise ValueError("Invalid Python syntax") from exc
            finally:
                out["ast_block_parsing_ns"].append(perf_counter_ns() - block_tick)
            for node in tree.body:
                tick = perf_counter_ns()
                record = None
                candidate_action = None
                try:
                    if isinstance(node, ast.Import) and all(
                        a.name in ("pyautogui", "time") for a in node.names
                    ):
                        for a in node.names:
                            aliases[a.asname or a.name] = a.name
                        record = dict(
                            kind="declaration",
                            source=ast.get_source_segment(code, node),
                        )
                        continue
                    if not isinstance(node, ast.Expr) or not isinstance(
                        node.value, ast.Call
                    ):
                        raise ValueError("Only literal action calls are supported")
                    call = node.value
                    if not isinstance(call.func, ast.Attribute) or not isinstance(
                        call.func.value, ast.Name
                    ):
                        raise ValueError("Expected module.action call")
                    module = aliases.get(call.func.value.id)
                    name = call.func.attr
                    if not (
                        (module == "pyautogui" and name in ALLOWED)
                        or (module == "time" and name == "sleep")
                    ):
                        raise ValueError("Unsupported action")
                    candidate_action = name
                    if any(k.arg is None for k in call.keywords):
                        raise ValueError("Expanded arguments are unsupported")
                    keys = [k.arg for k in call.keywords]
                    if len(keys) != len(set(keys)):
                        raise ValueError("Duplicate keyword argument")
                    args = [literal(n) for n in call.args]
                    kwargs = {k.arg: literal(k.value) for k in call.keywords}
                    record = dict(
                        kind="action",
                        module=module,
                        action=name,
                        args=args,
                        kwargs=kwargs,
                        source=ast.get_source_segment(code, node),
                        block=block_index,
                    )
                    if name in POINT_ACTIONS + ("dragTo", "mouseDown", "mouseUp"):
                        if (
                            len(args) > 0
                            and "x" in kwargs
                            or len(args) > 1
                            and "y" in kwargs
                        ):
                            raise ValueError("Duplicate positional/keyword coordinate")
                        xnode = (
                            call.args[0]
                            if call.args
                            else next(
                                (k.value for k in call.keywords if k.arg == "x"), None
                            )
                        )
                        ynode = (
                            call.args[1]
                            if len(call.args) > 1
                            else next(
                                (k.value for k in call.keywords if k.arg == "y"), None
                            )
                        )
                        if xnode is not None and ynode is not None:
                            record["coordinate"] = [number(xnode), number(ynode)]
                        elif name not in ("mouseDown", "mouseUp"):
                            raise ValueError(
                                "Both explicit x/y coordinates are required"
                            )
                    out["native_actions"].append(record)
                except (ValueError, TypeError, OverflowError) as exc:
                    record = dict(
                        kind="error",
                        error=str(exc),
                        source=ast.get_source_segment(code, node),
                        block=block_index,
                        attempted_action=candidate_action,
                    )
                    if behavior != "point" or not out["native_actions"]:
                        raise
                finally:
                    elapsed = perf_counter_ns() - tick
                    out["ast_entry_parsing_ns"].append(elapsed)
                    if record:
                        record["parsing_ns"] = elapsed
                        if record["kind"] == "action":
                            out["per_action_parsing_ns"].append(elapsed)
                        out["all_actions"].append(record)
        actions = out["native_actions"]
        if not actions:
            raise ValueError("No supported action call")
        if behavior == "point":
            # Waiting/moving does not hide a real click later in the same emitted answer.
            click = next((a for a in actions if a["action"] in CLICK_ACTIONS), None)
            chosen = (
                [
                    next(
                        (a for a in actions if a["action"] not in ("sleep", "wait")),
                        actions[0],
                    )
                ]
                if first_actual
                else ([click] if click is not None else actions[:1])
            )
        else:
            chosen = actions
        out["selected_actions"] = chosen
        out["selected_action_indices"] = [actions.index(a) for a in chosen]
        out["selection_events"] = [
            dict(
                action_index=i,
                selected=a in chosen,
                reason="selected by " + out["selection"]
                if a in chosen
                else "not selected by " + out["selection"],
            )
            for i, a in enumerate(actions)
        ]
        names = [a["action"] for a in chosen]
        if len(chosen) == 1 and names[0] in ("sleep", "wait"):
            out.update(parse_ok=True, no_action=True, no_action_kind=names[0])
            return out
        if any(n in ("sleep", "wait") for n in names):
            raise ValueError("Mixed wait and action reply")
        if behavior == "point":
            if names[0] in CLICK_ACTIONS:
                points = [chosen[0]["coordinate"]]
            else:
                out.update(parse_ok=True, non_localization_action=names[0])
                return out
        elif behavior in ("corners2", "polygon", "multi_point"):
            allowed = CLICK_ACTIONS if behavior == "multi_point" else POINT_ACTIONS
            if behavior == "corners2" and names == ["moveTo", "dragTo"]:
                points = [a["coordinate"] for a in chosen]
                out["answer_mapping"] = (
                    "ordered corners from explicit same-reply moveTo origin and dragTo endpoint; no GUI execution"
                )
            else:
                if any(a["action"] not in allowed for a in chosen):
                    raise ValueError("Wrong action kind for task")
                points = [a["coordinate"] for a in chosen]
        else:
            # A complete drag has an explicitly positioned origin in this same reply.
            valid = names == ["moveTo", "dragTo"]
            if names == ["moveTo", "mouseDown", "moveTo", "mouseUp"]:
                points = [chosen[0]["coordinate"], chosen[2]["coordinate"]]
                # Explicit press/release coordinates must agree with the traced positions.
                valid = (
                    chosen[1].get("coordinate", points[0]) == points[0]
                    and chosen[3].get("coordinate", points[1]) == points[1]
                )
            else:
                points = [a["coordinate"] for a in chosen if "coordinate" in a]
            out.update(action_sequence=names, action_sequence_valid=valid)
        out["native_points_px"] = points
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
        out.update(
            points_rel=[[x / w, y / h] for x, y in points],
            original_points_px=[[x * ow / w, y * oh / h] for x, y in points],
            coordinates_in_bounds=all(0 <= x <= w and 0 <= y <= h for x, y in points),
            parse_ok=True,
            coordinate_conversion_ns=perf_counter_ns() - tick,
        )
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        out.update(parse_ok=False, error=str(exc), points_rel=[], original_points_px=[])
    finally:
        out["has_actual_action"] = any(
            a.get("action", a.get("attempted_action")) not in (None, "sleep", "wait")
            for a in out["all_actions"]
        )
        if out["has_actual_action"]:
            out["no_action"] = False
        out["tool_call_parsing_ns"] = list(out["per_action_parsing_ns"])
        out["parsing_total_ns"] = perf_counter_ns() - started
    return out


def parse_native(raw, shape):
    return parse_benchmark(raw, shape, "point", first_actual=False)


OSWORLD_RESPONSE_PROTOCOL_VERSION = "opencua_osworld_strict_coordinate_response_v2"


def osworld_instruction(instruction):
    return (
        instruction
        + "\n\nOSWorld-G point response protocol ("
        + OSWORLD_RESPONSE_PROTOCOL_VERSION
        + "):\nReturn one pyautogui.click(x=..., y=...) with literal pixel coordinates for the requested target. If the requested target does not exist in the screenshot, return pyautogui.click(x=-1, y=-1), the no-target coordinate sentinel; it is recorded only and never executed. Do not select a different target. A wait/sleep response is not a coordinate answer."
    )
