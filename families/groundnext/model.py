"""GroundNext processor, native prompt and vLLM HTTP adapter; never executes GUI actions."""

import base64
import io
from pathlib import Path
from time import monotonic_ns as perf_counter_ns

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]
from base import GUIAgent, chat_content_text
from protocol import (
    official_messages,
    official_helper_messages,
    format_official,
    benchmark_instruction,
    parse_benchmark,
)
from profiles import profile


class GroundNextAgent(GUIAgent):
    name = "groundnext"

    served_model_name = "groundnext-7b-v0"

    default_port = 8130

    def __init__(self, checkpoint=None):
        super().__init__()
        from transformers import AutoProcessor

        self.checkpoint = Path(checkpoint or HERE / "checkpoints").resolve()
        self.p = profile("sseb")
        self.processor = AutoProcessor.from_pretrained(
            str(self.checkpoint),
            local_files_only=True,
            min_pixels=3136,
            max_pixels=12845056,
        )
        self.protocol_mode = "sseb"
        self.behavior = "point"
        self.shape = None
        self.original_png_b64 = None
        self.last_preprocess_ns = 0
        self.server_info = {}
        self.last_trace = None
        self.last_traces = []

    def std_input(self, image_png_b64, width, height, instruction, behavior="point"):
        from PIL import Image
        from qwen_vl_utils import smart_resize

        tick = perf_counter_ns()
        image = Image.open(io.BytesIO(base64.b64decode(image_png_b64))).copy()
        if image.size != (width, height):
            raise ValueError("Declared input dimensions differ from actual PNG")
        self.original_png_b64 = image_png_b64
        self.behavior = behavior
        demo = self.protocol_mode == "official_demo"
        self.p = profile(
            "official_demo"
            if demo
            else "sseb"
            if self.protocol_mode == "sseb"
            else "screenspot_v2"
        )
        ip = self.p["processor"]
        rh, rw = smart_resize(
            height,
            width,
            factor=28,
            min_pixels=ip["min_pixels"],
            max_pixels=ip["max_pixels"],
        )
        prepared = image.resize((rw, rh))
        # Official coordinate space is declared in the system prompt. Reject any hidden second resize.
        probe = self.processor.image_processor(images=[prepared], return_tensors="pt")
        grid = probe["image_grid_thw"][0].tolist()
        actual = [int(grid[2]) * 14, int(grid[1]) * 14]
        if actual != [rw, rh]:
            raise RuntimeError(
                "Processor changed declared coordinate grid; refuse guessed conversion"
            )
        self.shape = dict(
            original_wh=[width, height],
            utility_image_wh=[rw, rh],
            processed_wh=[rw, rh],
            image_grid_thw=grid,
            coordinate_space="absolute pixels on official declared prepared image",
            preprocessing_policy="official smart_resize then PIL.resize then unchanged checkpoint processor",
            min_pixels=ip["min_pixels"],
            max_pixels=ip["max_pixels"],
            factor=28,
            extra_memory_downscale=False,
            processor_class=type(self.processor).__name__,
            image_processor_class=type(self.processor.image_processor).__name__,
        )
        text = (
            benchmark_instruction(
                instruction,
                self.shape,
                behavior,
                getattr(self, "required_polygon_vertices", None)
                if behavior == "polygon"
                else None,
            )
            if self.protocol_mode == "sseb"
            else instruction
        )
        native = (official_helper_messages if demo else official_messages)(text, rw, rh)
        buffer = io.BytesIO()
        prepared.save(buffer, format="PNG")
        messages = [
            dict(role="system", content=native[0]["content"]),
            dict(
                role="user",
                content=[
                    dict(
                        type="image_url",
                        image_url=dict(
                            url="data:image/png;base64,"
                            + base64.b64encode(buffer.getvalue()).decode()
                        ),
                    ),
                    dict(type="text", text=text),
                ],
            ),
        ]
        prompt = format_official(native)
        templated = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if prompt != templated:
            raise RuntimeError("HTTP chat template differs from official manual prompt")
        inputs = self.processor(text=[prompt], images=[prepared], return_tensors="pt")
        self.shape.update(
            input_token_count=int(inputs["input_ids"].shape[1]),
            template_matches_official=True,
        )
        if inputs["image_grid_thw"][0].tolist() != grid:
            raise RuntimeError("Image grid changed with prompt")
        if (
            self.shape["input_token_count"] + self.p["request_explicit"]["max_tokens"]
            > self.p["deployment"]["max_model_len"]
        ):
            raise ValueError(
                "Official image and prompt exceed context; no automatic downscale"
            )
        self.last_prompt = prompt
        self.last_preprocess_ns = perf_counter_ns() - tick
        return dict(
            model=self.served_model_name,
            messages=messages,
            **self.p["request_explicit"],
        )

    def std_output(self, response):
        raw = chat_content_text(response)
        parsed = parse_benchmark(raw, self.shape, self.behavior)
        return parsed["points_rel"], raw, parsed["parse_ok"], parsed["no_action"]
