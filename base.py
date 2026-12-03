"""Common request and parser interface."""

import importlib.util
from pathlib import Path

from common_trace import content_text, parse_model_output as parse_model_output


def load_sibling(module_file, sibling_name):
    path = (Path(module_file).parent / sibling_name).resolve()
    spec = importlib.util.spec_from_file_location(
        path.parent.name + "_" + path.stem, path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def image_message(image, text):
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64," + image},
                },
                {"type": "text", "text": text},
            ],
        }
    ]


class GUIAgent:
    def __init__(self):
        self.source_provenance = {}

    def prepare_payload(self, payload, *, behavior="point", image_size=None):
        self._active_parser_context = {
            "behavior": behavior,
            "image_size": image_size,
            "resized": getattr(self, "_resized", None),
        }
        return payload


chat_content_text = content_text
text_content = content_text
