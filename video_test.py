"""Evaluate a single video using its presentation timestamps."""

from bisect import bisect_right
import base64
from functools import lru_cache
import io
import json
import math
from pathlib import Path
import time

from common_trace import content_text
from judges import windows
from judges.video import judge_unified
from response_policy import ResponsePolicy
from family import SEQUENTIAL

FINAL_MARKER = "<FINAL>"
GEOMETRY = {
    "ordered_clicks": "Return the requested click locations in order. Repeat any location that is clicked again.",
    "drag_pair": "Return the drag start inside the source and the drop location inside the destination, in that order.",
    "boxes": "For each requested region, return its top-left corner and then its bottom-right corner.",
}
WINDOW_RULES = {
    "window_point",
    "ordered_clicks",
    "repeated_clicks",
    "drag_pair",
    "boxes",
}


@lru_cache(maxsize=1)
def sample_rules():
    groups = json.loads(Path(__file__).with_name("sse_sample_rules.json").read_text())
    rules = {}
    for rule, sample_ids in groups.items():
        for sample_id in sample_ids:
            if sample_id in rules:
                raise ValueError(f"Multiple judging rules for SS-E sample {sample_id}")
            rules[sample_id] = rule
    return rules


class VideoTask:
    def __init__(self, annotation, *, sample_id=None):
        self.annotation = annotation
        sample_id = str(
            annotation["sample_id"] if sample_id is None else sample_id
        ).zfill(4)
        rule = sample_rules().get(sample_id)
        if rule is None:
            raise ValueError(f"No judging rule for SS-E sample {sample_id}")
        self.duration_ms = windows.number(annotation["duration"])
        if self.duration_ms <= 0:
            raise ValueError("Video duration must be positive")
        self.window_task = None
        if rule in WINDOW_RULES:
            self.window_task = windows.normalize(annotation, rule)
            self.behavior = self.window_task.behavior
            point_count = self.window_task.expected_points
        else:
            self.behavior = rule
            if self.behavior in ("corners2", "polygon"):
                point_count = len(annotation["grounding_points"])
            elif self.behavior == "swipe":
                point_count = 2
            else:
                point_count = len(judge_unified.extract_bboxes(annotation))
        if point_count < 1:
            raise ValueError(f"Invalid target geometry for {sample_id}")

        if self.window_task is not None:
            time_windows = [(s.start_ms, s.end_ms) for s in self.window_task.segments]
        elif self.behavior != "swipe":
            time_windows = [judge_unified._time_window(annotation)]
        else:
            time_windows = []
        self.full_clip_window = False
        self.broad_window = False
        if len(time_windows) == 1:
            start, end = time_windows[0]
            self.full_clip_window = start <= 0 and end >= self.duration_ms
            self.broad_window = end - start >= 0.95 * self.duration_ms

        self.reference = annotation.get("reference_bytes")
        if annotation.get("reference_image_data_url"):
            self.reference = base64.b64decode(
                annotation["reference_image_data_url"].split(",", 1)[1], validate=True
            )

    def score(self, points, elapsed_ms, width, height):
        if not points or not all(
            len(p) == 2 and all(math.isfinite(x) and 0 <= x <= 1 for x in p)
            for p in points
        ):
            return "fail"
        if self.window_task is not None:
            result = windows.judge(self.window_task, points, elapsed_ms, width, height)
            verdict = result["verdict"]
        else:
            verdict = judge_unified.judge_sample(
                self.annotation,
                points,
                elapsed_ms,
                width,
                height,
                behavior=self.behavior,
            )
        return "pass" if verdict == "spatial_pass" and self.broad_window else verdict


def encode_frame(frame, reference):
    from PIL import Image, ImageDraw

    image = frame.to_image()
    if reference is not None:
        width, height = image.size
        ref = Image.open(io.BytesIO(reference)).convert("RGB")
        panel = max(320, round(width * 0.35))
        ref.thumbnail((panel - 24, height - 72), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (width + 24 + panel, height), "white")
        canvas.paste(image, (0, 0))
        canvas.paste(ref, (width + 24 + (panel - ref.width) // 2, 48))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((width, 0, width + 23, height), fill="#666666")
        draw.text((width + 36, 12), "REFERENCE IMAGE (do not click)", fill="black")
        image = canvas
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode(), image.width, image.height


def read_frames(video):
    import av

    from hf_samples import ParquetVideo

    source = video.open() if isinstance(video, ParquetVideo) else str(video)
    with av.open(source) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        frames = list(container.decode(stream))
    if not frames or any(
        f.pts is None or f.time_base is None or f.is_corrupt for f in frames
    ):
        raise ValueError(f"Missing or invalid frames in {video}")
    timestamps = [float(f.pts * f.time_base * 1000) for f in frames]
    if any(a >= b for a, b in zip(timestamps, timestamps[1:])) or timestamps[0] < 0:
        raise ValueError(f"Invalid presentation timestamps in {video}")
    return frames, timestamps


def task_instruction(task, collected, sequential):
    text = (
        task.annotation["instruction"]
        + "\nUse the interface state in the current frame. If the target is absent or its "
        "preconditions are unmet, return the native no-action response and wait for a later frame."
    )
    if task.behavior in GEOMETRY:
        text += "\n" + GEOMETRY[task.behavior]
    if sequential:
        n = len(collected)
        if task.behavior in ("corners2", "boxes"):
            corner = "top-left" if n % 2 == 0 else "bottom-right"
            text += f"\nReturn only the {corner} corner of region {n // 2 + 1}."
        elif task.behavior in ("swipe", "drag_pair"):
            endpoint = "start" if n == 0 else "end"
            text += f"\nReturn only the {endpoint} endpoint."
        elif task.behavior == "polygon":
            text += f"\nReturn only vertex {n + 1}, in clockwise order."
        else:
            text += f"\nReturn only requested location {n + 1}."
        if collected:
            text += (
                "\nEarlier locations as fractions of image width and height: "
                + json.dumps(collected)
            )
    if task.reference:
        text += "\nThe GUI is on the left. Use coordinates of the complete displayed image and choose only a location in the left panel."
    if sequential:
        text += (
            f"\nReturn exactly one point in the native format. If this point completes "
            f"the original task, append {FINAL_MARKER} after the native response. "
            f"Omit {FINAL_MARKER} if more points are needed or if you report no action."
        )
    return text


def split_final_marker(reply):
    text = content_text(reply).rstrip()
    if not text.endswith(FINAL_MARKER):
        return reply, False
    # The completion marker sits outside the native point format.
    choice = reply["choices"][0]
    message = {**choice["message"], "content": text.removesuffix(FINAL_MARKER).rstrip()}
    return {**reply, "choices": [{**choice, "message": message}]}, True


def apply_task_format(payload, task, sequential):
    if sequential or task.behavior not in GEOMETRY:
        return
    for message in payload["messages"]:
        content = message["content"]
        blocks = content if isinstance(content, list) else [{"text": content}]
        for block in blocks:
            text = block.get("text", "")
            if task.annotation["instruction"] not in text:
                continue
            text = (
                text.replace(
                    "Return one click per requested distinct target visible in this screenshot. "
                    "Include all requested targets in this response, each exactly once.",
                    GEOMETRY[task.behavior] + " Use one click per coordinate.",
                )
                .replace("per distinct target", "per requested location")
                .replace("one point per element", "one point per requested location")
                .replace(
                    "one point per target element", "one point per requested location"
                )
                .replace(
                    "one position per target", "one position per requested location"
                )
                .replace(
                    "(one [x,y] pair per target)",
                    "(one [x,y] pair per requested location)",
                )
                .replace(
                    "Do not duplicate targets.",
                    "Repeat locations when the task requires repeated clicks.",
                )
                .replace("Do not return only the next target.", "")
            )
            if isinstance(content, str):
                message["content"] = text
            else:
                block["text"] = text


def evaluate_video(sample, agent, request, config):
    task = VideoTask(sample.annotation, sample_id=sample.id)
    family = config["family"]
    one_point_per_reply = family in SEQUENTIAL
    # VideoTask normalizes window_point to point. Both finish on a native point.
    sequential = one_point_per_reply and task.behavior != "point"
    behavior = task.behavior
    if sequential and behavior == "multi_point":
        behavior = "point"
    if task.behavior in GEOMETRY:
        behavior = "multi_point"
        if task.behavior == "drag_pair" and (sequential or family == "ui-tars-1-5"):
            behavior = "swipe"
        elif sequential:
            behavior = "corners2" if task.behavior == "boxes" else "point"
    frames, pts = read_frames(sample.media)
    width, height = frames[0].width, frames[0].height
    complete_ms = 0.0
    accepted = []
    calls = []
    policy = None
    selected = None
    frame_index = 0
    clock = time.monotonic_ns()

    def elapsed():
        return (time.monotonic_ns() - clock) / 1e6

    while True:
        earliest_frame_ms = (
            pts[frame_index] if frame_index < len(pts) else task.duration_ms
        )
        delay = (min(earliest_frame_ms, task.duration_ms) - elapsed()) / 1000
        if delay > 0:
            time.sleep(delay)
        current_ms = elapsed()
        playback_ended = current_ms >= task.duration_ms
        if frame_index == len(pts) or (playback_ended and not task.full_clip_window):
            complete_ms = current_ms
            break
        # Full-clip tasks keep the last frame available after playback.
        if playback_ended:
            frame_index = len(pts) - 1
        else:
            frame_index = max(frame_index, bisect_right(pts, current_ms) - 1)
        encoded, w, h = encode_frame(frames[frame_index], task.reference)
        instruction = task_instruction(task, accepted, sequential)
        payload = agent.std_input(encoded, w, h, instruction, behavior)
        apply_task_format(payload, task, sequential)
        if policy is None:
            policy = ResponsePolicy(
                config.get("output_caps", [payload.get("max_tokens", 1024)] * 4)
            )
        payload["max_tokens"] = policy.max_tokens
        payload["seed"] = policy.retry_index
        reply = request(payload)
        point_reply, final = split_final_marker(reply) if sequential else (reply, False)
        parsed, raw, ok, no_action = agent.std_output(point_reply)
        if final:
            raw = content_text(reply)
        if task.reference:
            parsed = [(x * w / width, y * h / height) for x, y in parsed]
        if one_point_per_reply:
            ok = ok and (not final if no_action else len(parsed) == 1)
        complete_ms = elapsed()
        choice = reply["choices"][0]
        decision = policy.observe(
            finish_reason=choice.get("finish_reason"),
            parse_ok=ok,
            no_action=no_action,
            points=parsed,
            refusal=bool(choice["message"].get("refusal")),
        )
        calls.append(
            {
                "frame_pts_ms": pts[frame_index],
                "completion_ms": complete_ms,
                "answer": raw,
                "points": parsed,
                "status": decision,
            }
        )
        if decision == "parsed_answer":
            if not sequential:
                selected = parsed
                break
            accepted.append(parsed[0])
            # Both interfaces submit the points actually returned by the model.
            if final:
                selected = accepted
                break
            policy.retry_index = 0
            continue
        if decision == "retry_exhausted":
            break

        if decision == "continue_rejection":
            # A no-action reply asks for another observation.
            frame_index += 1
    verdict = task.score(selected, complete_ms, width, height)
    return {
        "sample_id": sample.id,
        "latency_ms": complete_ms,
        "correct": verdict == "pass",
        "spatial_correct": verdict != "fail",
        "verdict": verdict,
        "requests": calls,
        "human_mean_ms": sample.annotation.get(
            "human_mean_ms", sample.annotation.get("human_mean")
        ),
    }
