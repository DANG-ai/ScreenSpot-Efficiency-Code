"""Holo2-4B (H Company) agent. Fine-tuned from Qwen3-VL-4B-Thinking.

- vLLM >= 0.13 (needs the built-in `holo2` reasoning parser)
- Output: {"x": int, "y": int} normalized to 0-1000; because smart_resize is
  aspect-preserving, relative coords are exactly x/1000, y/1000.
  Multi-point behaviors use a prompt-extended {"points": [[x,y], ...]}
  schema (see prompt.py); every parsed point is returned in order.
- SSEB explicit no_action continues observation without changing the judge.
- Localization runs with thinking disabled (chat_template_kwargs).
"""

from typing import Any, Dict, List, Tuple

from base import GUIAgent, image_message, load_sibling

protocol = load_sibling(__file__, "protocol.py")

build_prompt = load_sibling(__file__, "prompt.py").build_prompt


class Holo2Agent(GUIAgent):
    model_source_file = __file__
    name = "holo2"
    default_port = 8101
    served_model_name = "holo2"
    serve_extra_args = (
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "65536",  # 官方 deploy_with_vllm.md
        "--reasoning-parser",
        "holo2",
        "--limit-mm-per-prompt",
        '{"image": 3, "video": 0}',
    )

    def std_input(
        self,
        image_png_b64: str,
        width: int,
        height: int,
        instruction: str,
        behavior: str = "point",
    ) -> Dict[str, Any]:
        payload = self.prepare_payload(
            {
                "model": self.served_model_name,
                "messages": image_message(
                    image_png_b64, build_prompt(instruction, behavior)
                ),
                "temperature": 0.0,
                "chat_template_kwargs": {"thinking": False},
            },
            behavior=behavior,
            image_size=(width, height),
        )
        return payload

    def std_output(
        self, response: Dict[str, Any]
    ) -> Tuple[List[Tuple[float, float]], str, bool, bool]:
        return protocol.parse_model_output(self, response, "holo2")
