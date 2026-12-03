"""OpenCUA official vLLM grounding transport; with coordinate-only evaluation."""

import base64, io, json
from pathlib import Path
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1]
from base import GUIAgent, chat_content_text
from protocol import (
    official_messages,
    format_official,
    benchmark_instruction,
    parse_benchmark,
    osworld_instruction,
)
from profiles import profile


class OpenCUAAgent(GUIAgent):
    def __init__(self, checkpoint=None):
        super().__init__()
        from transformers import AutoTokenizer
        from vllm.model_executor.models.opencua import OpenCUAProcessor

        self.checkpoint = Path(checkpoint or HERE / "checkpoints").resolve()
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.checkpoint), trust_remote_code=True, local_files_only=True
        )
        config = json.loads(
            (self.checkpoint / "preprocessor_config.json").read_text(encoding="utf-8")
        )
        self.processor = OpenCUAProcessor(
            vision_config=config,
            tokenizer=self.tokenizer,
            chat_template=self.tokenizer.chat_template,
        )
        self.p = profile("sseb")
        self.protocol_mode = "sseb"
        self.behavior = "point"
        self.shape = None

    def std_input(self, image_png_b64, width, height, instruction, behavior="point"):
        from PIL import Image

        tick = perf_counter_ns()
        image = Image.open(io.BytesIO(base64.b64decode(image_png_b64))).convert("RGB")
        if image.size != (width, height):
            raise ValueError("Declared input dimensions differ from PNG")
        self.original_png_b64 = image_png_b64
        self.behavior = behavior
        self.p = profile(
            self.protocol_mode
            if self.protocol_mode
            in (
                "official_demo",
                "sseb",
                "screenspot_v2",
                "screenspot_pro",
                "osworld_g",
                "visualweb",
            )
            else "screenspot_v2"
        )
        # Same processor class/config as selected vLLM implementation. Send original image unchanged.
        probe = self.processor.image_processor(images=[image], return_tensors="pt")
        grid = probe["image_grid_thw"][0].tolist()
        rw, rh = int(grid[2]) * 14, int(grid[1]) * 14
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

        expected_h, expected_w = smart_resize(
            height,
            width,
            factor=28,
            min_pixels=self.p["processor"]["min_pixels"],
            max_pixels=self.p["processor"]["max_pixels"],
        )
        if [rw, rh] != [expected_w, expected_h]:
            raise RuntimeError(
                "Actual processor grid differs from pinned checkpoint smart resize"
            )
        self.shape = dict(
            original_wh=[width, height],
            sent_wh=[width, height],
            utility_image_wh=[width, height],
            processed_wh=[rw, rh],
            image_grid_thw=grid,
            coordinate_space="absolute pixels after selected vLLM OpenCUA processor smart resize",
            preprocessing_policy="original lossless PNG sent, no client resize; pinned server image processor performs smart resize",
            min_pixels=3136,
            max_pixels=12845056,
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
        if self.protocol_mode == "osworld_g":
            text = osworld_instruction(text)
        messages = official_messages(text, rw, rh)
        messages[1]["content"][0]["image_url"]["url"] = (
            "data:image/png;base64," + image_png_b64
        )
        prompt = format_official(messages)
        templated = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if templated != prompt:
            raise RuntimeError(
                "Actual tokenizer template differs from pinned official template"
            )
        self.shape["template_matches_official"] = True
        self.shape["input_token_count"] = (
            len(self.tokenizer.encode(prompt, add_special_tokens=False))
            + int(grid[0] * grid[1] * grid[2] // 4)
            - 1
        )
        if (
            self.shape["input_token_count"] + 512
            > self.p["deployment"]["max_model_len"]
        ):
            raise ValueError("Full prompt exceeds context; no truncation or downscale")
        self.last_prompt = prompt
        self.last_preprocess_ns = perf_counter_ns() - tick
        self.preprocess_interval = dict(
            start_ns=tick,
            end_ns=tick + self.last_preprocess_ns,
            duration_ns=self.last_preprocess_ns,
            scope="PNG decode, native CPU processor probe, prompt and token/context validation; includes prompt construction",
        )
        return dict(
            model=self.served_model_name,
            messages=messages,
            **self.p["request_explicit"],
        )

    def std_output(self, response):
        raw = chat_content_text(response)
        if response["choices"][0]["message"].get("refusal"):
            return [], raw, True, True
        parsed = parse_benchmark(raw, self.shape, self.behavior)
        return parsed["points_rel"], raw, parsed["parse_ok"], parsed["no_action"]
