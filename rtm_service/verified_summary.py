"""Constrain a factual confirmation to literal values in the user's messages."""

import json

from .api import unique_fields


INSTRUCTION = (
    "Write the answer the latest user requested, in the requested language and format. Before writing, "
    "copy every exact reference value needed for the answer into a_current, using the values as originally spelled "
    "by the user. If the user corrected a value, place its previous spelling in b_superseded and the current "
    "spelling in a_current. Use the previous user messages to keep other facts. In c_answer write the complete "
    "requested answer with each current value exactly once and omit all superseded values. Do not add any values."
)
VALUES = {"type": "array", "maxItems": 8, "uniqueItems": True,
          "items": {"type": "string", "minLength": 1, "maxLength": 160}}
SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["a_current", "b_superseded", "c_answer"],
    "properties": {"a_current": {**VALUES, "minItems": 1}, "b_superseded": VALUES,
                   "c_answer": {"type": "string", "minLength": 1, "maxLength": 900}},
}


def checked_summary(raw, messages):
    try:
        item = json.loads(raw, object_pairs_hook=unique_fields)
        if not isinstance(item, dict) or item.keys() != SCHEMA["properties"].keys():
            return None
        current, superseded, answer = item["a_current"], item["b_superseded"], item["c_answer"]
        if not isinstance(answer, str) or not answer.strip() or len(answer) > 900:
            return None
        answer.encode("utf-8")
    except (ValueError, TypeError, RecursionError):
        return None
    sources = tuple(turn["content"] for turn in messages if turn["role"] == "user")
    for values in (current, superseded):
        if not isinstance(values, list) or len(values) > 8:
            return None
        if any(not isinstance(value, str) or not value.strip() or len(value) > 160 for value in values):
            return None
        if len(set(values)) != len(values) or any(not any(value in source for source in sources) for value in values):
            return None
    if not current or any(value not in answer for value in current) or any(value in answer for value in superseded):
        return None
    return answer
