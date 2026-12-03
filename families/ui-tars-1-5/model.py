"""UI-TARS-1.5-7B (ByteDance Seed) agent. Fine-tuned from Qwen2.5-VL-7B.

Coordinate space (the tricky one): the model emits ABSOLUTE pixels in the
smart_resize'd image space. We replicate the server-side resize arithmetics
from the checkpoint's preprocessor_config.json (factor = patch_size *
merge_size, min_pixels / max_pixels), so relative coords are
x / resized_w, y / resized_h. smart_resize is aspect-preserving, which makes
this ratio identical to x_orig / orig_w.

Null actions: wait() / finished() / unparseable output -> empty points.
"""

import json
import math
import os
import sys
from typing import Any, Dict, List, Tuple

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pipeline")
)
from base import GUIAgent, image_message, load_sibling  # noqa: E402

build_prompt = load_sibling(__file__, "prompt.py").build_prompt
action_parser = load_sibling(__file__, "action_parser.py")


def smart_resize(
    height: int, width: int, factor: int, min_pixels: int, max_pixels: int
) -> Tuple[int, int]:
    """qwen-vl-utils smart_resize arithmetic (pure, no image data needed)."""
    values = (height, width, factor, min_pixels, max_pixels)
    if any(
        isinstance(v, bool)
        or not isinstance(v, (int, float))
        or not math.isfinite(v)
        or v <= 0
        for v in values
    ):
        raise ValueError(
            "Resize dimensions/factor/pixel limits must be positive finite numbers"
        )
    if min_pixels > max_pixels or factor != int(factor):
        raise ValueError("Resize requires integer factor and min_pixels <= max_pixels")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    if h_bar <= 0 or w_bar <= 0:
        raise ValueError("Image aspect ratio produces zero resized dimension")
    return h_bar, w_bar


class UITars15Agent(GUIAgent):
    model_source_file = __file__
    name = "ui-tars-1-5"
    default_port = 8103
    served_model_name = "ui-tars-1-5"
    # 官方 TGI 指南用 65536，但 Qwen 卡警告 >32768 需 YaRN 且损害定位任务，取 32768
    serve_extra_args = (
        "--max-model-len",
        "32768",
        "--limit-mm-per-prompt",
        "image=5",  # vLLM 0.7.3 KEY=VALUE CLI format
    )

    def __init__(self, checkpoint: str = "") -> None:
        super().__init__()
        # resize params from the checkpoint's preprocessor_config.json;
        # fall back to the UI-TARS documented defaults (README_coordinates.md)
        self.factor, self.min_pixels, self.max_pixels = (
            28,
            100 * 28 * 28,
            16384 * 28 * 28,
        )
        cfg_path = (
            os.path.join(checkpoint, "preprocessor_config.json") if checkpoint else ""
        )
        if cfg_path and os.path.exists(cfg_path):
            with open(cfg_path, encoding="utf-8") as cfg_file:
                cfg = json.load(cfg_file)
            if not isinstance(cfg, dict):
                raise ValueError("preprocessor_config.json must be an object")
            self.factor = cfg.get("patch_size", 14) * cfg.get("merge_size", 2)
            self.min_pixels = cfg.get("min_pixels", self.min_pixels)
            self.max_pixels = cfg.get("max_pixels", self.max_pixels)
        import hashlib

        with open(action_parser.__file__, "rb") as parser_source:
            self.source_provenance["action_parser"] = {
                "path": os.path.realpath(action_parser.__file__),
                "sha256": hashlib.sha256(parser_source.read()).hexdigest(),
            }
        config_hash = None
        if cfg_path and os.path.isfile(cfg_path):
            with open(cfg_path, "rb") as config_file:
                config_hash = hashlib.sha256(config_file.read()).hexdigest()
        self._resize_provenance = {
            "config_path": cfg_path or None,
            "config_sha256": config_hash,
            "source": "checkpoint_config_with_fallback_defaults"
            if config_hash
            else "adapter_fallback_defaults",
            "factor": self.factor,
            "min_pixels": self.min_pixels,
            "max_pixels": self.max_pixels,
            "server_resize_verified": False,
        }
        self._resized: Tuple[int, int] = (0, 0)

    def std_input(
        self,
        image_png_b64: str,
        width: int,
        height: int,
        instruction: str,
        behavior: str = "point",
    ) -> Dict[str, Any]:
        rh, rw = smart_resize(
            height, width, self.factor, self.min_pixels, self.max_pixels
        )
        self._resized = (rw, rh)
        return self.prepare_payload(
            {
                "model": self.served_model_name,
                "messages": image_message(
                    image_png_b64,
                    build_prompt(instruction, behavior, resized_size=(rw, rh)),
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
        return action_parser.parse_model_output(self, response)
