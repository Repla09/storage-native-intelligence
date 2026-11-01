"""Exploratory format-only postprocessing. No access to state or target labels."""

import json
import re


def repair_output(text):
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
            if not isinstance(value, dict) or not all(key in value for key in ["action", "input"]):
                continue
            if not isinstance(value["action"], str) or not isinstance(value["input"], str):
                continue
            argument = re.sub(r"\(\s*([SC])\s*(\d+)\s*\)", r"[\1\2]", value["input"])
            argument = re.sub(r"\s*\[\s*([SC])\s*(\d+)\s*\]", r" [\1\2]", argument).strip()
            return json.dumps({"action": value["action"].lower(), "input": argument})
        except ValueError:
            continue
    return text
