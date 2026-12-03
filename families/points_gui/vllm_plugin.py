"""Lazy native vLLM model registration; for the test service."""


def register():
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "POINTSGUIModel", "families.points_gui.vllm_model:POINTSGUIForVLLM"
    )
