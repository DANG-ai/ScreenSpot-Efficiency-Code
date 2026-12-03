"""Use the grounding interface of the selected family."""

import copy
import importlib
import inspect
from pathlib import Path
import sys

from base import GUIAgent, image_message, load_sibling
from common_trace import content_text, parse_model_output

ROOT = Path(__file__).resolve().parent / "families"
SEQUENTIAL = {"gui_owl", "molmopoint", "points_gui", "scalecua", "vista"}


class PointAgent(GUIAgent):
    def __init__(self, config, static):
        super().__init__()
        self.name = config["family"]
        self.mode = config["mode"]
        self.static = static
        if self.name == "molmopoint":
            self.settings = {"max_tokens": 200, "temperature": 0.0}
            return
        self.package = "families." + self.name
        self.settings = self.module("request_settings").request_settings()
        if self.name in ("gui_owl", "points_gui"):
            self.official = self.module("official_native")
        if self.name == "scalecua":
            from families.scalecua import reasoned_action

            self.reasoned = reasoned_action
            self.system = (ROOT / self.name / "system.txt").read_text().strip()

    def module(self, name):
        return importlib.import_module(self.package + "." + name)

    def std_input(self, image, width, height, instruction, behavior="point"):
        self.size = (width, height)
        payload = copy.deepcopy(self.settings)
        if self.name == "vista":
            adapter = self.module("adapter")
            prompt = (
                adapter.OFFICIAL_PROMPT.format(instruction=instruction)
                if self.static
                else adapter.sseb_prompt(instruction, behavior)
            )
            messages = image_message(image, prompt)
        elif self.name == "molmopoint":
            messages = image_message(image, instruction)
        else:
            system = (
                self.system if self.name == "scalecua" else self.official.SYSTEM_PROMPT
            )
            if self.name == "scalecua":
                payload["mm_processor_kwargs"] = {
                    "min_pixels": 3136,
                    "max_pixels": 2109744,
                    "use_fast": False,
                }
                if self.mode == "RAM":
                    system = self.reasoned.SYSTEM
                    instruction = self.reasoned.user(instruction)
                    payload["max_tokens"] = self.reasoned.CAP
            if not self.static and self.name == "points_gui":
                system = system.replace(
                    "without any additional text",
                    "without additional text other than the completion marker when requested",
                )
                if behavior in ("corners2", "polygon", "swipe"):
                    system = system.replace(
                        "representing the center of the target element",
                        "specified by the current subtask",
                    )
                system += "\nIf the target is unavailable, return exactly no_action."
            messages = [
                {"role": "system", "content": [{"type": "text", "text": system}]}
            ] + image_message(image, instruction)
        payload["messages"] = messages
        return payload

    def std_output(self, response):
        raw = content_text(response)
        if self.name == "molmopoint":
            native = response["native_parse"]
            points, ok, idle = (
                native["points_rel"],
                native["parse_ok"],
                native["no_action"],
            )
        elif self.name == "vista":
            parser = self.module("response_parser")
            points, ok, idle = parser.select_result(
                parser.analyze_output(raw), "strict"
            )
        elif self.name == "scalecua":
            if self.mode == "RAM":
                from families.scalecua.adapter import smart_resize

                points, ok, idle, _ = self.reasoned.parse(raw, *self.size, smart_resize)
            else:
                from families.scalecua.answer import parse_first_native_point

                points, ok, idle = parse_first_native_point(raw, *self.size)
        elif self.name == "gui_owl":
            points, ok, idle = self.module("response_parser").parse_point(raw)
        elif raw.strip() == "no_action":
            points, ok, idle = [], True, True
        else:
            points, ok, idle = self.official.parse_point(raw)
        return points, raw, ok, idle


class QwenAgent(GUIAgent):
    def __init__(self, config, static):
        super().__init__()
        self.settings = (
            config.get("static_sampling", config["sampling"])
            if static
            else config["sampling"]
        )
        self.prompt = load_sibling(ROOT / "qwen3-5/__init__.py", "prompt.py")

    def std_input(self, image, width, height, instruction, behavior="point"):
        payload = {
            **self.settings,
            "messages": image_message(
                image, self.prompt.build_prompt(instruction, behavior)
            ),
        }
        return self.prepare_payload(
            payload, behavior=behavior, image_size=(width, height)
        )

    def std_output(self, response):
        raw = content_text(response)
        if "<think>" in raw or "</think>" in raw:
            return [], raw, False, False
        return parse_model_output(self, response, "qwen3-5")


def make_agent(config, checkpoint, *, static=False):
    family = config["family"]
    if family in SEQUENTIAL:
        return PointAgent(config, static)
    if family == "qwen3-5":
        return QwenAgent(config, static)
    directory = ROOT / family
    if family in ("jedi", "segui", "groundnext", "opencua"):
        sys.path.insert(0, str(directory))
        if family in ("segui", "groundnext"):
            sys.path.insert(0, str(directory / "vendor"))
    module = load_sibling(directory / "__init__.py", "model.py")
    cls = next(
        cls
        for cls in vars(module).values()
        if isinstance(cls, type) and issubclass(cls, GUIAgent) and cls is not GUIAgent
    )
    agent = (
        cls(checkpoint=checkpoint)
        if "checkpoint" in inspect.signature(cls).parameters
        else cls()
    )
    return agent
