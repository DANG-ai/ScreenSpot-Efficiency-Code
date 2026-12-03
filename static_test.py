"""Evaluate one annotated screenshot."""

import base64
import io
import math
import time

from judges import (
    judge_osworld_g,
    judge_screenspot,
    judge_screenspot_pro,
    judge_visualweb,
)
from judges.visualweb_instruction import build_instruction


def evaluate_static(sample, agent, request, config, benchmark):
    from PIL import Image

    image_bytes = sample.media.read_bytes()
    start = time.monotonic_ns()
    annotation = sample.annotation
    with Image.open(io.BytesIO(image_bytes)) as image:
        width, height = image.size
        data = io.BytesIO()
        image.convert("RGB").save(data, format="PNG")
    encoded = base64.b64encode(data.getvalue()).decode()
    if benchmark == "visualwebbench":
        category = annotation.get("category", annotation.get("subtask"))
        instruction = build_instruction(category, annotation)
    else:
        instruction = annotation.get("instruction") or annotation.get("prompt")
        if not instruction:
            raise ValueError(f"Missing instruction for {sample.id}")
    mode = {
        "screenspot-v2": "screenspot_v2",
        "screenspot-pro": "screenspot_pro",
        "osworld-g": "osworld_g",
        "visualwebbench": "visualweb",
    }[benchmark]
    if hasattr(agent, "protocol_mode") and config["family"] in (
        "opencua",
        "groundnext",
    ):
        agent.protocol_mode = mode
    payload = agent.std_input(encoded, width, height, instruction)
    cap = config.get("static_max_tokens", payload.get("max_tokens", 1024))
    caps = config.get("static_output_caps", config.get("output_caps", [cap] * 4))
    attempts = []
    for seed, limit in enumerate(caps):
        payload.update(seed=seed, max_tokens=limit)
        if config["family"] == "molmopoint":
            payload["metadata"] = {"benchmark": mode}
        response = request(payload)
        choice = response["choices"][0]
        points, raw, ok, no_action = agent.std_output(response)
        if choice["message"].get("refusal"):
            points, ok, no_action = [], True, True
        elif points:
            x, y = points[0]
            ok = ok and all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y))
        ok = ok and choice["finish_reason"] == "stop" and (bool(points) != no_action)
        elapsed = (time.monotonic_ns() - start) / 1e6
        attempts.append(
            {"answer": raw, "points": points, "parse_ok": ok, "no_action": no_action}
        )
        if ok:
            break
    if benchmark == "osworld-g":
        correct = (
            judge_osworld_g.judge_sample(annotation, points, no_action, ok) == "pass"
        )
    elif not ok or no_action:
        correct = False
    elif benchmark == "screenspot-v2":
        correct = (
            judge_screenspot.judge_sample(annotation, points, width, height) == "pass"
        )
    elif benchmark == "screenspot-pro":
        correct = judge_screenspot_pro.judge_sample(annotation, points) == "correct"
    else:
        correct = judge_visualweb.judge_sample(annotation, points)["verdict"] == "pass"
    return {
        "sample_id": sample.id,
        "correct": correct,
        "latency_ms": elapsed,
        "requests": attempts,
        "human_mean_ms": annotation.get("human_mean_ms", annotation.get("human_mean")),
    }
