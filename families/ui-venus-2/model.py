"""UI-Venus-2 direct grounding; one complete answer per observation."""

from base import GUIAgent, parse_model_output, chat_content_text, load_sibling
from common_trace import empty_parser

build_prompt = load_sibling(__file__, "prompt.py").build_prompt
official = load_sibling(__file__, "official_parser.py")


class UIVenus2Agent(GUIAgent):
    model_source_file = __file__
    name = "ui-venus-2"
    served_model_name = "ui-venus-2"

    def std_input(self, image_png_b64, width, height, instruction, behavior="point"):
        if instruction.endswith("."):
            instruction = instruction[:-1]
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "min_pixels": 3136,
                        "max_pixels": 12845056,
                        "image_url": {"url": "data:image/png;base64," + image_png_b64},
                    },
                    {"type": "text", "text": build_prompt(instruction, behavior)},
                ],
            }
        ]
        return self.prepare_payload(
            dict(
                model=self.served_model_name,
                messages=messages,
                max_tokens=1024,
                temperature=0.0,
                top_p=1.0,
                logprobs=False,
                top_logprobs=0,
                chat_template_kwargs={"enable_thinking": False},
            ),
            behavior=behavior,
            image_size=(width, height),
        )

    def std_output(self, response):
        behavior = (getattr(self, "_active_parser_context", None) or {}).get(
            "behavior", "point"
        )
        if behavior != "point":
            return parse_model_output(self, response, "ui-venus-2")
        text = chat_content_text(response)
        point, method = official.extract_coordinates_qwen35(text or "")
        self._parser_trace = empty_parser()
        self._parser_trace.update(
            branch="official_ui_venus2_" + str(method),
            raw_parsed_object=point,
            coordinate_system="normalized_0_1000",
            normalization_divisor=1000,
        )
        if method == "infeasible":
            self._parser_trace.update(
                parse_ok=True, no_action=True, no_action_reason="official_minus_one"
            )
            return [], text, True, True
        if point is None:
            self._parser_trace.update(failure_reason="official_parser_no_coordinates")
            return [], text, False, False
        points = [(point[0] / 1000.0, point[1] / 1000.0)]
        self._parser_trace.update(parse_ok=True, no_action=False, points_rel=points)
        return points, text, True, False
