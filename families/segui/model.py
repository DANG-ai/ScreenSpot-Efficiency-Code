"""SEGUI point grounding adapter for the existing SSEB HTTP pipeline."""

import base64
import io
from pathlib import Path
import sys
from time import monotonic_ns as perf_counter_ns

HERE = Path(__file__).resolve().parent
from base import GUIAgent

sys.path.insert(0, str(HERE / "vendor"))
from protocol import (
    geometry,
    system_prompt,
    parse_native,
    parse_benchmark,
    benchmark_instruction,
)


from base import text_content


class SEGUIAgent(GUIAgent):
    name = "se-gui"

    default_port = 8124

    served_model_name = "se-gui-3b"

    def __init__(self, checkpoint=None):
        super().__init__()
        from transformers import Qwen2_5_VLProcessor

        self.checkpoint = checkpoint or str(HERE / "checkpoints")
        self.processor = Qwen2_5_VLProcessor.from_pretrained(
            self.checkpoint, local_files_only=True, min_pixels=3136, max_pixels=3512320
        )
        self.shape = None
        self.original_png_b64 = None
        self.last_preprocess_ns = 0
        self.protocol_mode = "sseb"
        self.behavior = "point"

    def std_input(self, image_png_b64, width, height, instruction, behavior="point"):
        if self.protocol_mode == "official" and behavior != "point":
            raise NotImplementedError("Official demo only supplies a point parser")
        preprocess_start = perf_counter_ns()
        self.behavior = behavior
        # Same explicit image utility stage as repository process_vision_info.
        # Never use annotations; do not apply an additional memory-saving downscale.
        from PIL import Image
        import qwen_vl_utils

        if (
            not Path(qwen_vl_utils.__file__)
            .resolve()
            .is_relative_to((HERE / "vendor").resolve())
        ):
            raise RuntimeError("Wrong qwen_vl_utils import; expected owned vendor")
        from qwen_vl_utils import process_vision_info

        tick = perf_counter_ns()
        self.original_png_b64 = image_png_b64
        image = Image.open(io.BytesIO(base64.b64decode(image_png_b64))).convert("RGB")
        prepared, _ = process_vision_info(
            [{"role": "user", "content": [{"type": "image", "image": image}]}]
        )
        prepared = prepared[0]
        self.shape = geometry(self.processor, *prepared.size)
        self.shape.update(
            original_wh=[width, height], utility_image_wh=list(prepared.size)
        )
        output = io.BytesIO()
        prepared.save(output, format="PNG")
        image_png_b64 = base64.b64encode(output.getvalue()).decode()
        preprocess_end = perf_counter_ns()
        self.last_preprocess_ns = preprocess_end - preprocess_start
        self.preprocess_interval = dict(
            start_ns=preprocess_start,
            end_ns=preprocess_end,
            duration_ns=preprocess_end - preprocess_start,
            scope="geometry, image decode, utility resize, PNG/base64 encoding; excludes server processor",
        )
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
            "temperature": 0.0,
            "top_k": -1,
            "max_tokens": 256,
            # Greedy equals official do_sample=False. max_tokens=256 comes from selected repository evaluation reference.
            # top_k/top_p/n are backend choices/defaults, not explicitly official values.
            "top_p": 1.0,
            "repetition_penalty": 1.05,
            "n": 1,
            "stop_token_ids": [151645, 151643],
        }
        self.last_prompt = self.processor.apply_chat_template(
            payload["messages"], tokenize=False, add_generation_prompt=True
        )
        return payload

    def std_output(self, response):
        raw = text_content(response)
        parsed = (
            parse_benchmark(raw, self.shape, self.behavior)
            if self.protocol_mode == "sseb"
            else parse_native(raw, self.shape)
        )
        return parsed["points_rel"], raw, parsed["parse_ok"], parsed["no_action"]
