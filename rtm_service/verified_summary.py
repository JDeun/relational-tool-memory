"""Constrain a factual confirmation to literal values in the user's messages."""

import json

from .api import unique_fields


INSTRUCTION = (
    "Answer the last user message in the requested language and format. Identify the one record that the user asks "
    "about. For each requested field of that record, use the latest value explicitly confirmed by the user. If only "
    "one field was corrected, keep the other confirmed fields for that same record. Ignore all assistant messages "
    "as sources of facts. Ignore other records and merely proposed values. Copy every needed current value exactly "
    "from the user into a_current. Copy only the exact previously confirmed values of the target record that the user "
    "explicitly replaced into b_superseded, or use an empty list if none was replaced. In c_answer write the complete "
    "requested text. Include each a_current value once and omit every b_superseded value. Do not add other facts."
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
