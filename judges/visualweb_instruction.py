from typing import Any, Dict

INSTRUCTION_TEMPLATES = {
    "element_ground": (
        "In this website screenshot, I have labeled IDs for some HTML elements as "
        "candicates. Localize the one that best matches the description: {query}"
    ),
    "action_ground": (
        "In this website screenshot, I have labeled IDs for some HTML elements as "
        "candicates. Localize the one I should click to complete the following task: {query}"
    ),
}


def build_instruction(subtask: str, sample: Dict[str, Any]) -> str:
    query = (
        sample["elem_desc"] if subtask == "element_ground" else sample["instruction"]
    )
    return INSTRUCTION_TEMPLATES[subtask].format(query=query)
