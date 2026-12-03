import json
import math
import re


def _json_constant(value):
    raise ValueError("Nonstandard JSON numeric constant: " + value)


def _json_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON number outside finite float range: " + value)
    return number


class DuplicateJSONKey(ValueError):
    def __init__(self, key):
        self.key = key
        super().__init__("Duplicate JSON object key: " + key)


def unique_json_object(pairs):
    """Reject ambiguity in an object, including nested objects and equal values."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateJSONKey(key)
        result[key] = value
    return result


def strict_json_loads(raw):
    return json.loads(raw, parse_constant=_json_constant, parse_float=_json_float)


def empty_parser():
    return dict(
        policy_version="strict_coordinates/1.0",
        branch=None,
        events=[],
        raw_parsed_object=None,
        candidates=[],
        rejected=[],
        transformations=[],
        points_rel=[],
        parse_ok=False,
        no_action=False,
        no_action_reason=None,
        failure_reason=None,
    )


def finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (ValueError, OverflowError):
        return None


def content_text(response):
    if not isinstance(response, dict):
        return ""
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""
    message = choices[0].get("message")
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            p["text"]
            for p in content
            if isinstance(p, dict) and isinstance(p.get("text"), str)
        )
    return ""


def extract_points(obj, parser):
    """Preserve every candidate and invalid structure; never filter a bad point silently."""
    points = []

    def reject(path, value, reason):
        parser["rejected"].append({"path": path, "value": value, "reason": reason})

    def pair(value, path):
        candidate = {"path": path, "value": value}
        parser["candidates"].append(candidate)
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            reject(path, value, "expected exactly two coordinates")
            return
        xy = tuple(finite_number(v) for v in value)
        if None in xy:
            reject(
                path, value, "coordinates must be finite numbers; booleans disallowed"
            )
        else:
            candidate["numeric"] = list(xy)
            points.append(xy)

    def walk(node, path="$", depth=0):
        if depth > 100:
            reject(path, node, "coordinate structure nesting exceeds 100")
        elif isinstance(node, dict):
            recognized = False
            if "x" in node or "y" in node:
                pair([node.get("x"), node.get("y")], path + ".xy")
                recognized = True
            for key in ("point_2d", "coordinate", "start"):
                if key in node:
                    pair(node[key], path + "." + key)
                    recognized = True
            if "bbox_2d" in node:
                recognized = True
                b = node["bbox_2d"]
                if isinstance(b, (list, tuple)) and len(b) == 4:
                    pair(b[:2], path + ".bbox_2d[:2]")
                    pair(b[2:], path + ".bbox_2d[2:]")
                else:
                    parser["candidates"].append({"path": path + ".bbox_2d", "value": b})
                    reject(
                        path + ".bbox_2d", b, "expected exactly four bbox coordinates"
                    )
            for key in ("points", "coordinate2", "end"):
                if key in node:
                    recognized = True
                    if key == "points":
                        walk(node[key], path + "." + key, depth + 1)
                    else:
                        pair(node[key], path + "." + key)
            if not recognized:
                reject(path, node, "object has no supported coordinate fields")
        elif isinstance(node, (list, tuple)):
            if not node:
                reject(path, node, "empty coordinate list")
            elif all(not isinstance(v, (dict, list, tuple)) for v in node):
                pair(node, path)
            else:
                for i, item in enumerate(node):
                    walk(item, f"{path}[{i}]", depth + 1)
        else:
            reject(path, node, "unsupported coordinate structure")

    walk(obj)
    return points


def parse_model_output(agent, response, family):
    p = empty_parser()
    agent._parser_trace = p
    text = content_text(response)
    raw_text = text

    def fail(reason):
        p["failure_reason"] = reason
        return [], raw_text, False, False

    def event(branch, **evidence):
        p["branch"] = branch
        p["events"].append({"branch": branch, **evidence})

    def null(reason):
        p.update(parse_ok=True, no_action=True, no_action_reason=reason)
        return [], raw_text, True, True

    context = getattr(agent, "_active_parser_context", None) or {}
    points = []
    center_bbox = False
    if not text:
        event("missing_or_nontext_content")
        return fail("No assistant text in first choice message.content")
    if family in ("holo2", "qwen3-5"):
        decoder = json.JSONDecoder(
            parse_constant=_json_constant,
            parse_float=_json_float,
            object_pairs_hook=unique_json_object if family == "qwen3-5" else None,
        )
        obj = None
        prose_spans = [m.span() for m in re.finditer(r"\[[A-Za-z_ ,/:-]+\]", text)]
        for i, ch in enumerate(text):
            if any(a <= i < b for a, b in prose_spans):
                continue
            if ch not in "{[":
                continue
            try:
                obj, end = decoder.raw_decode(text, i)
                event("json_decode", span=[i, end], matched_text=text[i:end])
                # Do not salvage nested coordinates from a malformed outer JSON value.
                if p["rejected"]:
                    p["raw_parsed_object"] = obj
                    return fail(
                        "Malformed preceding JSON candidate; nested salvage rejected"
                    )
                break
            except DuplicateJSONKey as exc:
                event("duplicate_json_key", key=exc.key, span=[i, len(text)])
                p["rejected"].append(
                    {"span": [i, len(text)], "value": text[i:], "reason": str(exc)}
                )
                return fail(str(exc))
            except (ValueError, RecursionError) as exc:
                p["rejected"].append(
                    {"span": [i, len(text)], "value": text[i:], "reason": str(exc)}
                )
        if obj is None:
            event("no_decodable_json")
            return fail("No complete JSON coordinate object/array")
        p["raw_parsed_object"] = obj
        semantic_obj = (
            obj[0]
            if isinstance(obj, list) and len(obj) == 1 and isinstance(obj[0], dict)
            else obj
        )
        points = extract_points(obj, p)
        center_bbox = (
            family == "qwen3-5"
            and context.get("behavior", getattr(agent, "_behavior", "point")) == "point"
            and isinstance(semantic_obj, dict)
            and set(semantic_obj).intersection(
                {
                    "x",
                    "y",
                    "point_2d",
                    "bbox_2d",
                    "points",
                    "coordinate",
                    "coordinate2",
                    "start",
                    "end",
                }
            )
            == {"bbox_2d"}
        )
        # Preserve evidence of additional JSON coordinate objects instead of dropping them.
        suffix = text[end:].strip().strip("`").strip()
        suffix_candidates = re.sub(r"\[[A-Za-z_ ,/:-]+\]", "", suffix)
        if "{" in suffix_candidates or "[" in suffix_candidates:
            p["rejected"].append(
                {"value": suffix, "reason": "additional JSON after first value"}
            )
    elif family in ("ui-venus-1-5", "ui-venus-2"):
        matches = []
        drag_re = re.compile(
            r"Drag\(\s*start\s*=\s*\(([^()]*)\)\s*,\s*end\s*=\s*\(([^()]*)\)\s*\)"
        )
        drags = list(drag_re.finditer(text))
        if len(re.findall(r"\bDrag\s*\(", text)) != len(drags):
            p["rejected"].append({"value": text, "reason": "malformed Drag action"})
        for m in drags:
            event("venus_drag", span=list(m.span()), matched_text=m.group(0))
            matches.append((m.start(), [m.group(1).split(","), m.group(2).split(",")]))
        cursor = 0
        while cursor < len(text):
            start = text.find("[", cursor)
            if start < 0:
                break
            depth = 0
            end = None
            for i in range(start, len(text)):
                if text[i] == "[":
                    depth += 1
                elif text[i] == "]":
                    depth -= 1
                    if depth == 0:
                        end = i + 1
                        break
            if end is None:
                p["rejected"].append(
                    {"value": text[start:], "reason": "unbalanced coordinate brackets"}
                )
                break
            fragment = text[start:end]
            event("venus_bracket_json", span=[start, end], matched_text=fragment)
            try:
                value = strict_json_loads(fragment)
                matches.append((start, [value]))
            except (ValueError, RecursionError) as exc:
                p["rejected"].append(
                    {
                        "value": fragment,
                        "span": [start, end],
                        "reason": "malformed coordinate JSON: " + str(exc),
                    }
                )
            cursor = end
        if text.count("[") != text.count("]") and not p["rejected"]:
            p["rejected"].append(
                {"value": text, "reason": "unbalanced coordinate brackets"}
            )
        values = [
            pair
            for _, pairs in sorted(matches, key=lambda item: item[0])
            for pair in pairs
        ]
        p["raw_parsed_object"] = values
        if values:
            points = extract_points(values, p)
        else:
            event("venus_no_coordinate_match")
    else:
        # UI-TARS only matches executed regex paths; reasoning text is never substituted.
        action_markers = list(re.finditer(r"(?m)^\s*Action:", text))
        if action_markers:
            offset = action_markers[0].start()
            if offset:
                event(
                    "tars_action_section",
                    excluded_prefix=text[:offset],
                    source_offset=offset,
                )
                text = text[offset:]
        else:
            offset = 0
        nulls = list(re.finditer(r"Action:\s*(wait|finished)\s*\(\s*\)", text))
        actions = list(re.finditer(r"Action:\s*(\w+)", text))
        unsupported = [
            m.group(1)
            for m in actions
            if m.group(1) not in ("click", "drag", "wait", "finished")
        ]
        if unsupported:
            event("tars_unsupported_action", action_names=unsupported)
            return fail(
                "Native action outside supported SSEB click/drag/null output protocol"
            )
        bare_null = re.fullmatch(r"\s*(wait|finished)\s*\(\s*\)\s*", text)
        if bare_null:
            event("tars_bare_null_action", matched_text=text)
            return null("explicit " + bare_null.group(1) + "()")
        if nulls:
            event(
                "tars_null_action",
                matches=[{"span": list(m.span()), "text": m.group(0)} for m in nulls],
            )
            if (
                len(actions) == len(nulls)
                and "<point>" not in text
                and not re.search(r"(?:point|start_box)\s*=", text)
            ):
                return null("explicit " + ",".join(m.group(1) + "()" for m in nulls))
            return fail("Null action mixed with coordinate/non-null action")
        tags = list(re.finditer(r"<point>(.*?)</point>", text, re.S))
        legacy = list(
            re.finditer(
                r"(?:start_box|point)\s*=\s*(['\"])\s*\(?\s*([^'\"<>]*?)\s*\)?\s*\1",
                text,
            )
        )
        if text.count("<point>") != len(tags) or text.count("</point>") != len(tags):
            p["rejected"].append({"value": text, "reason": "unbalanced point tags"})
        matches = []
        for m in tags:
            event("tars_point_tag", span=list(m.span()), matched_text=m.group(0))
            matches.append((m.start(), m.group(1).split()))
        for m in legacy:
            event("tars_legacy_pair", span=list(m.span()), matched_text=m.group(0))
            matches.append((m.start(), m.group(2).strip().strip("()").split(",")))
        # All point assignments must be represented, including malformed secondary points.
        assignments = list(
            re.finditer(r"\b(?:start_point|end_point|start_box|point)\s*=", text)
        )
        if len(assignments) > len(tags) + len(legacy):
            p["rejected"].append(
                {"value": text, "reason": "unparsed coordinate assignment"}
            )
        drag_pattern = r"drag\(\s*start_point\s*=\s*'<point>[^<>]*</point>'\s*,\s*end_point\s*=\s*'<point>[^<>]*</point>'\s*\)"
        if len(re.findall(r"\bdrag\s*\(", text)) != len(re.findall(drag_pattern, text)):
            p["rejected"].append({"value": text, "reason": "malformed drag endpoints"})
        for m in re.finditer(drag_pattern, text):
            event("tars_drag_endpoints", span=list(m.span()), matched_text=m.group(0))
        values = [pair for _, pair in sorted(matches, key=lambda item: item[0])]
        p["raw_parsed_object"] = values
        if values:
            points = extract_points(values, p)
        else:
            event("tars_no_coordinate_match")
    if not points or p["rejected"]:
        return fail("Missing or malformed coordinate candidates")
    if family in ("qwen3-5", "ui-venus-1-5", "ui-venus-2") and all(
        x == -1 and y == -1 for x, y in points
    ):
        event("negative_one_null_sentinel")
        return null("all coordinate pairs are [-1, -1]")
    rw, rh = (
        context.get("resized", getattr(agent, "_resized", (0, 0)))
        if family == "ui-tars-1-5"
        else (1000, 1000)
    )
    if not all(finite_number(v) is not None and v > 0 for v in (rw, rh)):
        return fail("Missing or invalid coordinate normalization dimensions")
    for index, (x, y) in enumerate(points):
        if not (0 <= x <= rw and 0 <= y <= rh):
            p["rejected"].append(
                {
                    "candidate_index": index,
                    "value": [x, y],
                    "reason": "outside coordinate domain",
                    "domain": [rw, rh],
                }
            )
    if p["rejected"]:
        return fail("At least one coordinate outside domain; entire action rejected")
    if center_bbox:
        if len(points) != 2:
            return fail("bbox center requires two complete corners")
        centered = [
            (points[0][0] / 2 + points[1][0] / 2, points[0][1] / 2 + points[1][1] / 2)
        ]
        event("qwen_bbox_center_for_point")
        p["transformations"].append(
            {"operation": "bbox_center", "input": points, "output": centered}
        )
        points = centered
    if (
        family == "qwen3-5"
        and context.get("behavior", getattr(agent, "_behavior", "point")) == "point"
        and len(points) != 1
    ):
        return fail(
            "Ambiguous multiple coordinates for point behavior; no candidate selection"
        )
    normalized = [(x / rw, y / rh) for x, y in points]
    p["transformations"].append(
        {
            "operation": "normalize",
            "input": points,
            "divisors": [rw, rh],
            "output": normalized,
            "server_resize_verified": False if family == "ui-tars-1-5" else None,
            "space": "smart_resized_pixels"
            if family == "ui-tars-1-5"
            else "normalized_0_1000",
        }
    )
    p.update(points_rel=normalized, parse_ok=True)
    return normalized, raw_text, True, False
