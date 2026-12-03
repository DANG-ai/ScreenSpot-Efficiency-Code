"""Jedi point grounding adapter for the existing SSEB HTTP pipeline."""

import base64
from pathlib import Path

HERE = Path(__file__).resolve().parent
from base import GUIAgent, chat_content_text
from protocol import (
    geometry,
    system_prompt,
    parse_native,
    parse_benchmark,
    benchmark_instruction,
)


class JediAgent(GUIAgent):
    name = "jedi"

    default_port = 8123

    served_model_name = "jedi-3b-1080p"

    def __init__(self, checkpoint=None):
        super().__init__()
        from transformers import Qwen2_5_VLProcessor

        self.checkpoint = checkpoint or str(HERE / "checkpoints")
        self.processor = Qwen2_5_VLProcessor.from_pretrained(
            self.checkpoint, local_files_only=True
        )
        self.shape = None
        self.protocol_mode = "sseb"
        self.behavior = "point"

    def std_input(self, image_png_b64, width, height, instruction, behavior="point"):
        if self.protocol_mode == "official" and behavior != "point":
            raise NotImplementedError("Official demo only supplies a point parser")
        self.behavior = behavior
        self.shape = geometry(self.processor, width, height)
        text = (
            benchmark_instruction(instruction, self.shape, behavior)
            if self.protocol_mode == "sseb"
            else instruction
        )
        payload = {
            "model": self.served_model_name,
            "messages": [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": system_prompt(self.shape)}],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/png;base64," + image_png_b64
                            },
                        },
                        {"type": "text", "text": text},
                    ],
                },
            ],
            "temperature": 0.01,
            "top_k": 1,
            "max_tokens": 1024,
            # Explicit vLLM SamplingParams defaults used by official demo,
            "top_p": 1.0,
            "repetition_penalty": 1.0,
            "n": 1,
        }
        self.last_prompt = self.processor.apply_chat_template(
            payload["messages"],
            chat_template=(HERE / "chat_template.jinja").read_text(),
            tokenize=False,
            add_generation_prompt=True,
        )
        if (
            getattr(self, "service_profile", None) == "shared"
            and self.protocol_mode == "sseb"
        ):
            import io
            from PIL import Image

            image = Image.open(io.BytesIO(base64.b64decode(image_png_b64))).convert(
                "RGB"
            )
            tensors = self.processor(
                text=[self.last_prompt], images=[image], return_tensors="pt"
            )
            if int(tensors["input_ids"].shape[1]) + payload["max_tokens"] > 8192:
                raise ValueError("Native demo/SSEB 8192 context budget exceeded")
        return payload

    def std_output(self, response):
        raw = chat_content_text(response)
        parsed = (
            parse_benchmark(raw, self.shape, self.behavior)
            if self.protocol_mode == "sseb"
            else parse_native(raw, self.shape)
        )
        return parsed["points_rel"], raw, parsed["parse_ok"], parsed["no_action"]
