"""ScaleCUA SSEB RAM: one explicit locating action per round, never executed."""

import ast
import math
import re
from pathlib import Path

ROOT = Path(__file__).parent
SYSTEM = (ROOT / "reasoning_system.txt").read_text()
CAP = 4096
POINT_ACTIONS = ("click", "doubleClick", "rightClick", "moveTo")


def sseb_system(*, platform_neutral=False):
    text = SYSTEM
    # Preserve the official mode structure and reasoning/action tags. This SSEB
    # contract deliberately narrows the action set to one location or no action.
    action_space = """## Action Space
Only these non-executed locating commands are accepted in SSEB:
click(x: float, y: float)
doubleClick(x: float, y: float)
rightClick(x: float, y: float)
moveTo(x: float, y: float)
wait(seconds: int = 3)
terminate(status: str = "failure", info: str | None = None)

Exactly one command in exactly one <action> block is required per response.
Coordinates identify the one point requested in the current subtask. No command
is executed on the desktop. wait() or terminate(status="failure") means that
no point can be reported and observation must continue. Do not output an action
sequence, dragTo, swipe, typing, scrolling, or a navigation command.

"""
    start = text.index("## Action Space")
    end = text.index("## Input Specification")
    text = text[:start] + action_space + text[end:]
    text = text.replace(
        "[A set of executable action command]",
        "[Exactly one supported locating command or explicit no-action command]",
    )
    text = text.replace(
        "perform appropriate UI actions to complete assigned tasks",
        "report the requested locations in screenshots",
    )
    if platform_neutral:
        text = text.replace(
            "operating on the **Linux (Ubuntu)** platform",
            "grounding targets on the platform visible in the screenshot",
        )
    return text


def user(instruction, history=None):
    return (
        "Identify the one location requested by the current screenshot subtask. "
        "Report coordinates rather than plan desktop operations.\n\nTask:\n"
        + instruction
    )


def _call(text):
    node = ast.parse(text, mode="eval").body
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        raise ValueError("Expected one literal native call")
    names = [x.arg for x in node.keywords]
    if None in names or len(set(names)) != len(names):
        raise ValueError("Expanded or duplicate action arguments")
    args = [ast.literal_eval(x) for x in node.args]
    kw = {x.arg: ast.literal_eval(x.value) for x in node.keywords}
    return node.func.id, args, kw


def _no_action(name, args, kw):
    if name == "wait":
        if len(args) > 1 or set(kw) - {"seconds"} or (args and "seconds" in kw):
            raise ValueError("Ambiguous wait arguments")
        seconds = kw.get("seconds", args[0] if args else 3)
        if (
            type(seconds) not in (int, float)
            or not math.isfinite(seconds)
            or seconds < 0
        ):
            raise ValueError("Invalid wait duration")
        return True
    if name == "terminate":
        if len(args) > 1 or set(kw) - {"status", "info"} or (args and "status" in kw):
            raise ValueError("Ambiguous termination arguments")
        if kw.get("status", args[0] if args else None) != "failure":
            raise ValueError("Only explicit failure is a no-action answer")
        if kw.get("info") is not None and not isinstance(kw["info"], str):
            raise ValueError("Invalid termination info")
        return True
    return False


def explicit_native_no_action(text):
    # Only the complete standalone native action can authorize rejection.
    match = re.fullmatch(r"\s*<action>\s*(.*?)\s*</action>\s*", text, re.S)
    if not match:
        return False
    try:
        return _no_action(*_call(match.group(1)))
    except (ValueError, SyntaxError, TypeError, IndexError, OverflowError):
        return False


def parse(text, width, height, smart_resize):
    trace = {
        "protocol": "ScaleCUA SSEB RAM single-locator/v2",
        "thought_ignored_for_coordinates": True,
        "points_rel": [],
        "parse_ok": False,
        "no_action": False,
    }

    def fail(reason):
        trace.update(failure=reason, failure_reason=reason)
        return [], False, False, trace

    # Reasoning is never a coordinate source. Tag imbalance is an incomplete reply.
    action_text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "<think>" in action_text or "</think>" in action_text:
        return fail("Unclosed thought block cannot authorize an action")
    blocks = re.findall(r"<action>\s*(.*?)\s*</action>", action_text, re.S)
    trace["action_blocks"] = blocks
    if (
        action_text.count("<action>") != 1
        or action_text.count("</action>") != 1
        or len(blocks) != 1
    ):
        return fail("Exactly one complete action block required")
    lines = [x.strip() for x in blocks[0].splitlines() if x.strip()]
    if len(lines) != 1:
        return fail("Exactly one native grounding action required")
    try:
        name, args, kw = _call(lines[0])
        trace.update(action=name, args=args, kwargs=kw)
        if _no_action(name, args, kw):
            trace.update(
                parse_ok=True, no_action=True, no_action_reason="explicit_" + name
            )
            return [], True, True, trace
        if name not in POINT_ACTIONS or len(args) > 2:
            return fail("Unsupported SSEB locating action")
        allowed = {"x", "y"} | (
            {"clicks", "button"}
            if name == "click"
            else {"button"}
            if name in ("doubleClick", "rightClick")
            else set()
        )
        if set(kw) - allowed or (args and "x" in kw) or (len(args) > 1 and "y" in kw):
            return fail("Ambiguous or unknown coordinate arguments")
        if "clicks" in kw and (type(kw["clicks"]) is not int or kw["clicks"] < 1):
            return fail("Invalid click count")
        if "button" in kw and kw["button"] not in ("left", "right", "middle"):
            return fail("Invalid mouse button")
        x = kw.get("x", args[0] if args else None)
        y = kw.get("y", args[1] if len(args) > 1 else None)
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in (x, y)):
            return fail("Coordinates must be finite numbers")
        rh, rw = smart_resize(height, width)
        if not (0 <= x <= rw and 0 <= y <= rh):
            return fail("Coordinates outside model-resized screenshot")
        pixel = [float(f"{x / rw * width:.4f}"), float(f"{y / rh * height:.4f}")]
        points = [[pixel[0] / width, pixel[1] / height]]
        trace.update(
            native_xy=[x, y],
            processed_wh=[rw, rh],
            pixel_xy=pixel,
            points_rel=points,
            parse_ok=True,
            no_action=False,
        )
        return points, True, False, trace
    except (ValueError, SyntaxError, TypeError, IndexError, OverflowError) as exc:
        return fail(str(exc) or type(exc).__name__)
