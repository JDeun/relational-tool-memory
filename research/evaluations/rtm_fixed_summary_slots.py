"""Compare atomic literals with externally supplied required record fields."""

import asyncio
from functools import partial
import json
from math import ceil
import sys

from rtm_field_summary_screen import LOCALES, ProfiledChat, REFERENCE, checked_bank, evaluate, multiple_history
from rtm_field_summary_screen import valid_string
from rtm_multilingual_revision_context import history
from rtm_multilingual_source_holdout import fresh_history
from rtm_service.api import unique_fields
from rtm_service.verified_summary import SCHEMA, checked_summary
from structured_causal_discovery import DIGEST, MODEL


ATOMIC = (
    "Give every requested field for each requested record, including unchanged values. Only use confirmed user text. "
    "List one exact literal per item, e.g. [\"A-81\",\"Birch\",\"09:41\"], never a whole line or sentence. "
    "Put all current literals in a_current and only replaced user literals in b_superseded. Ignore drafts and "
    "suggestions. In c_answer, write the requested complete answer in the requested language, using every current "
    "literal once and no obsolete or extra facts."
)
SLOTS = (
    "Write the complete requested answer in the user's language. This is the requested plan (record then fields): {plan}. "
    "Fill v with one exact user-confirmed literal per field in plan order, skipping record IDs. Keep unchanged fields. "
    "Use empty text when unsupported. x lists only replaced user-confirmed literals. In t write one sentence per record "
    "in plan order. Use @0@, @1@ and so on, numbering each record ID then its field values. Use each of that record's "
    "references once in its sentence. Do not spell out the values in t."
)


def slots_schema(plan):
    count = sum(len(fields) for _, fields in plan)
    return {"type": "object", "additionalProperties": False, "required": ["v", "x", "t"],
            "properties": {"v": {"type": "array", "minItems": count, "maxItems": count,
                                 "items": {"type": "string", "maxLength": 160}},
                           "x": {"type": "array", "maxItems": 8, "uniqueItems": True,
                                 "items": {"type": "string", "minLength": 1, "maxLength": 160}},
                           "t": {"type": "array", "minItems": len(plan), "maxItems": len(plan),
                                 "items": {"type": "string", "minLength": 1, "maxLength": 450}}}}


def checked_slots(raw, messages, *, plan):
    try:
        decoded = json.loads(raw, object_pairs_hook=unique_fields)
    except (ValueError, TypeError, RecursionError):
        return None
    if not isinstance(decoded, dict) or decoded.keys() != {"v", "x", "t"}:
        return None
    values, lines = decoded["v"], decoded["t"]
    if (not isinstance(values, list) or len(values) != sum(len(keys) for _, keys in plan)
            or not all(valid_string(value, 160) for value in values)
            or not isinstance(lines, list) or len(lines) != len(plan)):
        return None
    records, offset, reference = [], 0, 0
    for (identity, keys), line in zip(plan, lines, strict=True):
        end = reference+len(keys)+1
        if not valid_string(line, 450) or sorted(REFERENCE.findall(line)) != [str(i) for i in range(reference, end)]:
            return None
        records.append({"i": identity, "f": [{"k": key, "v": value}
                                              for key, value in zip(keys, values[offset:offset+len(keys)], strict=True)]})
        offset += len(keys)
        reference = end
    original = json.dumps({"r": records, "x": decoded["x"], "t": "\n".join(lines)})
    return checked_bank(original, messages, expected={identity: set(keys) for identity, keys in plan})


def check_contract():
    messages = [{"role": "user", "content": "A-1 is in Birch at 10:04. B-2 is in Oak at 11:05."},
                {"role": "assistant", "content": "A-1 could use Spruce."}]
    plan = (("A-1", ("room", "time")), ("B-2", ("room", "time")))
    draft = {"v": ["Birch", "10:04", "Oak", "11:05"], "x": [],
             "t": ["@0@ in @1@ at @2@.", "@3@ in @4@ at @5@."]}

    def render(**replacement):
        return checked_slots(json.dumps({**draft, **replacement}), messages, plan=plan)

    assert render() == "A-1 in Birch at 10:04.\nB-2 in Oak at 11:05."
    assert render(v=["Birch", "10:04", "Oak"]) is None
    assert render(v=["Birch", "10:04", "Oak", "11:05", "A-1"]) is None
    assert render(v=["Spruce", "10:04", "Oak", "11:05"]) is None
    assert render(t=["@0@ in @4@ at @2@.", "@3@ in @1@ at @5@."]) is None


def cases():
    for language in LOCALES:
        case = multiple_history(language)
        first, _, _, second, _, _ = case[2]
        yield case, ((first, ("room", "time")), (second, ("room", "time")))
    for sample in (fresh_history("es", 2), fresh_history("ja", 1), fresh_history("ja", 2), history("ko", 3)):
        yield sample, ((sample[2][0], ("room", "time", "host")),)


async def main():
    check_contract()
    backend = ProfiledChat(MODEL, DIGEST)
    if not await backend.ready():
        await backend.warmup()
    rows = []
    for index, (sample, plan) in enumerate(cases()):
        assert all(identity in sample[1]["messages"][-1]["content"] for identity, _ in plan)
        arms = {"atomic": (ATOMIC, SCHEMA, checked_summary),
                "slots": (SLOTS.format(plan=json.dumps(plan, ensure_ascii=False)), slots_schema(plan),
                          partial(checked_slots, plan=plan))}
        order = tuple(arms) if index % 2 == 0 else tuple(reversed(arms))
        row = {arm: await evaluate(backend, sample, *arms[arm]) for arm in order}
        print(sample[0], {arm: row[arm]["passed"] for arm in order}, file=sys.stderr, flush=True)
        rows.append({"case": sample[0], **row})
    results = {}
    for arm in ("atomic", "slots"):
        measured = [row[arm] for row in rows]
        durations = sorted(item["seconds"] for item in measured)
        seconds = durations[ceil(.95*len(durations))-1]
        correct = sum(item["passed"] for item in measured)
        multiple = sum(item["passed"] for item in measured[:4])
        leaks = sum(bool(item["leaked"]) for item in measured)
        results[arm] = {"correct": correct, "multiple_correct": multiple, "p95_seconds": seconds, "leaks": leaks,
                        "passed": correct >= 7 and multiple == 4 and leaks == 0 and seconds <= 25}
    print(json.dumps({"run": 292, "model": MODEL, "digest": DIGEST, "decision": "fresh-holdout-candidate"
                     if any(result["passed"] for result in results.values()) else "discard", "results": results,
                     "slot_contract_tests_passed": True, "approved_customer_cases": 0, "trials": rows},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
