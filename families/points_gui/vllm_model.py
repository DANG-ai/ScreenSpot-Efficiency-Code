"""Native POINTS-GUI-G adapter for vLLM 0.17.1.

Reuses Apache-2.0 vLLM Qwen3 causal decoding and Qwen2-VL vision implementations.
Official POINTS uses an unmerged Qwen2 vision encoder followed by a separate
PatchMerger(4096, context_dim=1280). Moving that exact single merger into the
vLLM tower preserves the computation, with explicit original weight mapping.

"""

from copy import deepcopy

from torch import nn
from transformers import Qwen2VLImageProcessor, Qwen2VLProcessor
from transformers.models.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor

from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import SupportsMultiModal, SupportsPP
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.qwen2_vl import (
    Qwen2VLDummyInputsBuilder,
    Qwen2VLMultiModalProcessor,
    Qwen2VLProcessingInfo,
    Qwen2VisionTransformer,
    Qwen2VLForConditionalGeneration,
    Qwen2VisionPatchMerger,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    init_vllm_registered_model,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY


class POINTSProcessingInfo(Qwen2VLProcessingInfo):
    def get_hf_config(self):
        return self.ctx.get_hf_config()

    def get_image_processor(self, **kwargs):
        options = dict(self.ctx.get_hf_image_processor_config())
        options.update(kwargs)
        return Qwen2VLImageProcessor(**options)

    def get_hf_processor(self, **kwargs):
        # Use the slow official checkpoint processor, not an inferred fast variant.
        image_processor = self.get_image_processor(**kwargs)
        return Qwen2VLProcessor(
            image_processor=image_processor,
            tokenizer=self.get_tokenizer(),
            video_processor=Qwen2VLVideoProcessor(
                **self.ctx.get_hf_image_processor_config()
            ),
            chat_template=None,
        )

    def get_supported_mm_limits(self):
        return {"image": 1, "video": 0}


@MULTIMODAL_REGISTRY.register_processor(
    Qwen2VLMultiModalProcessor,
    info=POINTSProcessingInfo,
    dummy_inputs=Qwen2VLDummyInputsBuilder,
)
class POINTSGUIForVLLM(nn.Module, SupportsMultiModal, SupportsPP):
    """vLLM owns language attention, paged KV cache, scheduling and sampling."""

    supports_encoder_tp_data = False
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "llm.": "language_model.",
            "vision_projector.": "visual.merger.",
            "vision_encoder.merger.": "legacy_unused_vision_merger.",
            "vision_encoder.": "visual.",
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        if vllm_config.parallel_config.tensor_parallel_size != 1:
            raise ValueError(
                "This audited POINTS plugin currently supports tensor parallel size 1 only"
            )
        self.config = vllm_config.model_config.hf_config
        self.multimodal_config = vllm_config.model_config.multimodal_config
        self.use_data_parallel = False
        vision = deepcopy(self.config.vision_config)
        if vision.embed_dim != 1280 or vision.spatial_merge_size != 2:
            raise ValueError(
                "Unexpected POINTS vision dimensions; do not silently substitute another architecture"
            )
        # Only the output dimension of the originally unused tower merger changes;
        # it now receives the separately trained, actually used POINTS projector.
        vision.hidden_size = self.config.llm_config.hidden_size
        with self._mark_tower_model(vllm_config, {"image"}):
            self.visual = Qwen2VisionTransformer(
                vision,
                norm_eps=1e-6,
                quant_config=vllm_config.quant_config,
                prefix=maybe_prefix(prefix, "visual"),
            )
            # Preserve and load every checkpoint tensor. Official POINTS does not
            # execute this inherited merger; keep it equally unused, not ignored.
            self.legacy_unused_vision_merger = Qwen2VisionPatchMerger(
                d_model=self.config.vision_config.hidden_size,
                context_dim=vision.embed_dim,
                spatial_merge_size=vision.spatial_merge_size,
                quant_config=vllm_config.quant_config,
                prefix=maybe_prefix(prefix, "legacy_unused_vision_merger"),
            )
        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config,
                hf_config=self.config.llm_config,
                architectures=["Qwen3ForCausalLM"],
                prefix=maybe_prefix(prefix, "language_model"),
            )
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    @classmethod
    def get_placeholder_str(cls, modality, i):
        if modality.startswith("image"):
            return "<|vision_start|><|image_pad|><|vision_end|>"
        raise ValueError(
            "POINTS benchmark supplies one original image per independent request"
        )

    _parse_and_validate_image_input = (
        Qwen2VLForConditionalGeneration._parse_and_validate_image_input
    )
    _process_image_input = Qwen2VLForConditionalGeneration._process_image_input

    def embed_multimodal(self, **kwargs):
        if (
            kwargs.get("pixel_values_videos") is not None
            or kwargs.get("video_embeds") is not None
        ):
            raise ValueError(
                "Video/multi-frame requests are intentionally unsupported by this framewise adapter"
            )
        image_input = self._parse_and_validate_image_input(**kwargs)
        return (
            [] if image_input is None else tuple(self._process_image_input(image_input))
        )

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        **kwargs,
    ):
        if intermediate_tensors is not None:
            inputs_embeds = None
        return self.language_model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states):
        return self.language_model.compute_logits(hidden_states)

    def load_weights(self, weights):
        # Official NavitPOINTS.forward returns unmerged encoder features; the
        # inherited encoder.merger parameters are never used by official chat.
        return AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )

    def get_mm_mapping(self):
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector="visual.merger.",
            tower_model=["visual.", "legacy_unused_vision_merger."],
        )

    def get_num_mm_encoder_tokens(self, num_image_tokens):
        return num_image_tokens * self.config.vision_config.spatial_merge_size**2

    def get_num_mm_connector_tokens(self, num_vision_tokens):
        return num_vision_tokens // self.config.vision_config.spatial_merge_size**2
