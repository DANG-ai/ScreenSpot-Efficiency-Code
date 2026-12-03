"""UI-Venus-1.5-2B (inclusionAI, Ant Group) agent. Based on Qwen3-VL.

- vLLM >= 0.11, transformers >= 4.57
- Output: [x, y] normalized to 0-1000 -> relative = /1000.
  [-1, -1] is the official null action -> empty points.
  SSEB multi-point behaviors collect every [x,y] pair in output order.
  Corners also accept one complete [x1,y1,x2,y2] array as two corners.
  The official single-point bbox parser instead takes the center; swipe parses
  Drag(start=(x1,y1), end=(x2,y2)) action.
- Official grounding recipe: user-only turn, greedy decoding.
"""

import re
import os
import sys
from typing import Any, Dict, List, Tuple

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pipeline")
)
from base import parse_model_output, GUIAgent, image_message, load_sibling  # noqa: E402

build_prompt = load_sibling(__file__, "prompt.py").build_prompt

_POINT_RE = re.compile(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]")
_DRAG_RE = re.compile(
    r"Drag\(\s*start\s*=\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)"
    r"\s*,\s*end\s*=\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)\s*\)"
)


class UIVenus15Agent(GUIAgent):
    model_source_file = __file__
    name = "ui-venus-1-5"
    default_port = 8104
    served_model_name = "ui-venus-1-5"
    # max-model-len 16192 与 gpu-memory-utilization 0.8 来自官方 scripts/run_navi.sh
    # 注意官方警告：vLLM 0.11.0 下不要加 --async-scheduling（会产生乱码输出）
    serve_extra_args = (
        "--max-model-len",
        "16192",
        "--gpu-memory-utilization",
        "0.8",
        "--trust-remote-code",
    )

    def std_input(
        self,
        image_png_b64: str,
        width: int,
        height: int,
        instruction: str,
        behavior: str = "point",
    ) -> Dict[str, Any]:
        return self.prepare_payload(
            {
                "model": self.served_model_name,
                "messages": image_message(
                    image_png_b64, build_prompt(instruction, behavior)
                ),
                "max_tokens": 1024,
                "temperature": 0.0,
            },
            behavior=behavior,
            image_size=(width, height),
        )

    def std_output(
        self, response: Dict[str, Any]
    ) -> Tuple[List[Tuple[float, float]], str, bool, bool]:
        return parse_model_output(self, response, "ui-venus-1-5")
