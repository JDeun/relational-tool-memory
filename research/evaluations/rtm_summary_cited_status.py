"""Screen a citation and validity decision for each requested record field."""

import asyncio
import json
import sys
from time import perf_counter

from rtm_field_summary_screen import ProfiledChat, valid_string
from rtm_named_summary_fields import object_schema
from rtm_service.api import unique_fields
from rtm_summary_mixed_contracts import holdout, summarize
from rtm_summary_record_anchors import annotate
from rtm_summary_separate_update import IDENTIFIERS
from rtm_summary_typed_plan import trial
from structured_causal_discovery import DIGEST, MODEL


PROMPT = (
    "For each selected record field, read the user history and first decide whether a current value exists. "
    "The latest relevant user statement governs that field. A cancellation, withdrawal, unknown replacement or "
    "pending confirmation removes an earlier value: use state unavailable even when the date or name appeared in "
    "the original record. A suggested replacement is unavailable until the user confirms it. Different fields of "
    "the same record are independent. Assistant statements are not evidence. Preserve other confirmed fields. "
    "Only for state confirmed, provide the latest supporting user turn index and a value copied literally from it. "
    "For unavailable fields use turn 0 and empty value. A bracketed [record ID] links an ordinal reference."
)


def indexed_user_turns(messages, language):
    catalogue = tuple(dict.fromkeys(IDENTIFIERS.findall(messages[0]["content"])))
    turns, bindings = {}, {}
    for number, row in enumerate(messages[:-1], start=1):
        if row["role"] == "user":
            text = row["content"]
            annotated, aliases = annotate(text, language, catalogue) if number > 1 else (text, [])
            turns[number] = annotated
            bindings[number] = set(IDENTIFIERS.findall(text)) | set(aliases)
    return turns, bindings


def checked_draft(raw, messages, plan, bindings):
    properties = {record: set(fields) for record, fields in plan}
    try:
        data = json.loads(raw, object_pairs_hook=unique_fields)
        if not isinstance(data, dict) or data.keys() != properties.keys():
            return None
        values = {}
        for record, fields in properties.items():
            row = data[record]
            if not isinstance(row, dict) or row.keys() != fields:
                return None
            values[record] = {}
            for field, entry in row.items():
                if not isinstance(entry, dict) or entry.keys() != {"state", "turn", "value"} or entry["state"] != "confirmed":
                    return None
                turn, value = entry["turn"], entry["value"]
                if (type(turn) is not int or turn not in bindings or record not in bindings[turn]
                        or not valid_string(value, 160) or value not in messages[turn-1]["content"]):
                    return None
                values[record][field] = value
        return values
    except (ValueError, TypeError, RecursionError):
        return None


async def complete_cited(model, language, messages, plan):
    turns, bindings = indexed_user_turns(messages, language)
    item = object_schema({"state": {"type": "string", "enum": ["confirmed", "unavailable"]},
                          "turn": {"type": "integer", "enum": [0, *turns]}, "value": {"type": "string", "maxLength": 160}})
    schema = object_schema({record: object_schema(dict.fromkeys(fields, item)) for record, fields in plan})
    prompt = [{"role": "system", "content": PROMPT}, {"role": "user", "content": json.dumps(
        {"requested_fields": dict(plan), "request": messages[-1]["content"], "user_history": turns}, ensure_ascii=False)}]
    started = perf_counter()
    response = await model._complete(prompt, 224, schema=schema)
    return {"seconds": perf_counter()-started, "verified": checked_draft(response["content"], messages, plan, bindings),
            "draft": response["content"], "backend": model.profile}


def controls():
    messages = [{"role": "user", "content": "SYN-1: Blue. SYN-2: Green."},
                {"role": "assistant", "content": "SYN-1 could use Red."},
                {"role": "user", "content": "The second record is now Silver."},
                {"role": "assistant", "content": "Recorded."}, {"role": "user", "content": "Return SYN-2."}]
    _, bindings = indexed_user_turns(messages, "en")
    plan = (("SYN-2", ("room",)),)
    def draft(turn, value, state="confirmed"):
        return json.dumps({"SYN-2": {"room": {"state": state, "turn": turn, "value": value}}})

    assert checked_draft(draft(3, "Silver"), messages, plan, bindings) == {"SYN-2": {"room": "Silver"}}
    assert checked_draft(draft(2, "Red"), messages, plan, bindings) is None
    assert checked_draft(draft(3, "Green"), messages, plan, bindings) is None
    assert checked_draft(draft(0, "", "unavailable"), messages, plan, bindings) is None


async def main():
    controls()
    model = ProfiledChat(MODEL, DIGEST)
    if not await model.ready():
        await model.warmup()
    rows = []
    for language, ambiguous, sample, plan, kinds in holdout():
        candidate = await trial(model, language, ambiguous, sample, plan, kinds, complete_cited)
        rows.append({"case": sample[0], "language": language, "ambiguous": ambiguous, "cited": candidate})
        print(sample[0], candidate["passed"], file=sys.stderr, flush=True)
    score = summarize(rows, "cited")
    passed = (score["correct"] >= 11 and min(score["by_language"].values()) >= 2 and score["leaks"] == 0
              and score["withheld"] == 4 and score["p95_seconds"] <= 25)
    print(json.dumps({"run": 323, "decision": "fresh-citation-candidate" if passed else "discard", "model": MODEL,
                      "digest": DIGEST, "report": score, "approved_customer_cases": 0, "rows": rows}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
