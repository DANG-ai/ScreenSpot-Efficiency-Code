"""Exercise the video runner with synthetic frames and native model replies."""

import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from family import make_agent
from samples import Sample
import video_test


def owl(action, **args):
    call = {"name": "computer_use", "arguments": {"action": action, **args}}
    return f"<tool_call>{json.dumps(call)}</tool_call>"


CLICK = owl("left_click", coordinate=[500, 500])


class VideoCompletionTest(unittest.TestCase):
    def evaluate(self, rule, answers, *, family="gui_owl", **overrides):
        annotation = {
            "instruction": "Click the target.",
            "grounding_type": "bbox",
            "grounding_points": ["(250,250)", "(310,310)"],
            "duration": 1000,
            "start_time": 0,
            "end_time": 500,
            **overrides,
        }
        sample = Sample("0001", Path("synthetic.mp4"), annotation)
        config = {"family": family, "mode": "native"}
        agent = make_agent(config, checkpoint=None)
        frame = SimpleNamespace(width=560, height=560)
        prompts = []
        responses = iter(answers)

        def request(payload):
            prompts.append(json.dumps(payload["messages"]))
            clock.monotonic_ns.return_value += 30_000_000  # 30 ms per request
            answer = next(responses, None)
            self.assertIsNotNone(answer, "Unexpected extra inference request")
            choice = {"finish_reason": "stop", "message": {"content": answer}}
            reply = {"choices": [choice]}
            if family == "molmopoint":
                reply["native_parse"] = {
                    "points_rel": [[0.5, 0.5]],
                    "parse_ok": True,
                    "no_action": False,
                }
            return reply

        with (
            patch.object(video_test, "sample_rules", return_value={sample.id: rule}),
            patch.object(video_test, "read_frames", return_value=([frame, frame], [0, 30])),
            patch.object(video_test, "encode_frame", return_value=("image", 560, 560)),
            patch.object(video_test, "time") as clock,
        ):
            clock.monotonic_ns.return_value = 0
            result = video_test.evaluate_video(sample, agent, request, config)
        return result, prompts

    def test_native_point_completes_without_marker(self):
        for family, answer in {
            "gui_owl": CLICK,
            "molmopoint": "point",
            "points_gui": "(0.500, 0.500)",
            "scalecua": "<action>click(280,280)</action>",
            "vista": "[500,500]",
        }.items():
            for rule in ("point", "window_point"):
                with self.subTest(family=family, rule=rule):
                    result, prompts = self.evaluate(rule, [answer], family=family)
                    self.assertEqual(result["verdict"], "pass")
                    self.assertEqual(result["latency_ms"], 30)
                    self.assertEqual(len(prompts), 1)
                    self.assertNotIn("<FINAL>", prompts[0])
                    self.assertNotIn("Return only requested location", prompts[0])

    def test_single_point_still_waits_and_checks_completion_time(self):
        early, _ = self.evaluate("window_point", [CLICK], start_time=45)
        self.assertEqual(early["verdict"], "spatial_pass")
        result, _ = self.evaluate("window_point", [owl("terminate"), CLICK], start_time=45)
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(result["latency_ms"], 60)
        self.assertEqual([r["frame_pts_ms"] for r in result["requests"]], [0, 30])

    def test_invalid_single_point_still_retries(self):
        result, _ = self.evaluate("point", ["{}", CLICK])
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(
            [r["status"] for r in result["requests"]], ["retry", "parsed_answer"]
        )

    def test_multiple_points_still_require_marker(self):
        last = owl("left_click", coordinate=[250, 250]) + "<FINAL>"
        result, prompts = self.evaluate(
            "multi_point",
            [CLICK, last],
            grounding_points=["(250,250)", "(310,310)", "(120,120)", "(160,160)"],
        )
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(len(prompts), 2)
        self.assertTrue(all("<FINAL>" in prompt for prompt in prompts))
        self.assertIn("Earlier locations", prompts[1])
