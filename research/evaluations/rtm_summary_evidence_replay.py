"""Extract exact per-turn changes and replay them into named fields."""

import argparse
import asyncio
import json
from math import ceil
import sys
from time import perf_counter

from rtm_field_summary_screen import ProfiledChat, valid_string
from rtm_multilingual_revision_context import normalized
from rtm_named_summary_fields import object_schema, truth
from rtm_service.api import unique_fields
from rtm_summary_workflow_holdout import holdout
from structured_causal_discovery import DIGEST, MODEL


PROMPT = (
    "Write a compact JSON change table. Each key is one USER turn number, and each array follows the given "
    "field slot order. For every slot, copy the exact literal this turn asserts or confirms. Use an empty string "
    "if this turn does not establish a new value for that slot. Resolve first, second, third, later mentions and "
    "pronouns using the original user record order. A user asking to keep a field does not change it. A rejected, "
    "old, hypothetical or assistant-only value is not a confirmed value. For numeric quantities or amounts, copy "
    "only the exact number without surrounding units or words. Evaluate each turn independently in historical "
    "order and do not put a later value into an earlier row. Output only compact JSON without commentary."
)
SNAPSHOT_PROMPT = (
    "Return compact JSON with one row for each USER turn. A row is the complete confirmed state directly AFTER "
    "that turn, with fields in the supplied slot order. Slots are grouped in the original record order. "
    "Copy the previous row for every unchanged field. Resolve first, second or third by record appearance in "
    "the user's original listing, including records outside the requested slots. Change only fields the current "
    "turn explicitly confirms, without using future messages. Do not apply suggestions, past values mentioned "
    "as rejected, or assistant-only ideas. Copy the exact confirmed literal. For numeric fields copy the "
    "literal number without units. Use empty only for a field unknown so far."
)


def user_sources(messages):
    return {str(i): row["content"] for i, row in enumerate(messages, start=1) if row["role"] == "user"}


def table_schema(turns, count):
    row = {"type": "array", "minItems": count, "maxItems": count, "items": {"type": "string", "maxLength": 160}}
    return object_schema(dict.fromkeys(turns, row))


def replay(raw, sources, slots, *, snapshot=False):
    try:
        decoded = json.loads(raw, object_pairs_hook=unique_fields)
    except (ValueError, TypeError, RecursionError):
        return None, None
    if not isinstance(decoded, dict) or decoded.keys() != sources.keys():
        return None, None
    values, origins = {}, {}
    for turn, source in sources.items():
        row = decoded[turn]
        if not isinstance(row, list) or len(row) != len(slots):
            return None, None
        for (identity, field), literal in zip(slots, row, strict=True):
            previous = values.get(identity, {}).get(field)
            if literal == "":
                if snapshot and previous is not None:
                    return None, None
                continue
            if snapshot and literal == previous:
                continue
            if not valid_string(literal, 160) or literal not in source:
                return None, None
            values.setdefault(identity, {})[field] = literal
            origins.setdefault(identity, {})[field] = int(turn)
    if any(field not in values.get(identity, {}) for identity, field in slots):
        return None, None
    return values, origins


def contract_controls():
    turns = {"1": "A at Oak and B at Ash", "3": "The first moved to Birch.", "4": "Birch stays."}
    slots = (("A", "room"), ("B", "room"))
    accepted = '{"4":["",""],"3":["Birch",""],"1":["Oak","Ash"]}'
    assert replay(accepted, turns, slots) == ({"A": {"room": "Birch"}, "B": {"room": "Ash"}},
                                              {"A": {"room": 3}, "B": {"room": 1}})
    assert replay('{"1":["Oak","Ash"],"3":["Oak",""],"4":["",""]}', turns, slots) == (None, None)
    assert replay('{"1":["Oak","Ash"],"3":["Birch",""],"4":[""],"2":["Fir",""]}', turns, slots) == (None, None)
    assert replay('{"1":["Oak","Ash"],"3":["Birch",""],"4":["Fir",""]}', turns, slots) == (None, None)
    assert replay('{"1":["Oak",""],"3":["Birch",""],"4":["",""]}', turns, slots) == (None, None)
    snapshots = '{"1":["Oak","Ash"],"3":["Birch","Ash"],"4":["Birch","Ash"]}'
    assert replay(snapshots, turns, slots, snapshot=True) == replay(accepted, turns, slots)
    assert replay(accepted, turns, slots, snapshot=True) == (None, None)
    assert replay('{"1":["Oak","Ash"],"3":["Birch","Oak"],"4":["Birch","Oak"]}', turns, slots,
                  snapshot=True) == (None, None)


async def evaluate(model, sample, plan, snapshot):
    _, payload, required, forbidden = sample
    messages = payload["messages"]
    sources = user_sources(messages)
    ordered = plan
    if snapshot:
        transcript = "\n".join(sources.values())
        positions = {key: transcript.find(key) for key, _ in plan}
        ordered = sorted(plan, key=lambda row: (positions[row[0]] < 0, positions[row[0]]))
    slots = tuple((identity, field) for identity, fields in ordered for field in fields)
    data = {"slots": slots, "dialogue": [{"turn": str(i), **row} for i, row in enumerate(messages, start=1)]}
    prompt = [{"role": "system", "content": SNAPSHOT_PROMPT if snapshot else PROMPT},
              {"role": "user", "content": json.dumps(data, ensure_ascii=False, separators=(",", ":"))}]
    started = perf_counter()
    response = await model._complete(prompt, 256, schema=table_schema(sources, len(slots)))
    seconds = perf_counter()-started
    values, origins = replay(response["content"], sources, slots, snapshot=snapshot)
    expected = truth(required, plan)
    returned = [normalized(value) for record in (values or {}).values() for value in record.values()]
    leaked = sorted({item for item in forbidden if any(normalized(item) in value for value in returned)})
    return {"passed": values == expected and not leaked, "seconds": seconds, "leaked": leaked, "verified": values,
            "expected": expected, "origins": origins, "draft": response["content"],
            "finish_reason": response["finish_reason"], "backend": model.profile}


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", action="store_true")
    args = parser.parse_args()
    contract_controls()
    model = ProfiledChat(MODEL, DIGEST)
    if not await model.ready():
        await model.warmup()
    rows = []
    for language, sample, plan in holdout():
        row = await evaluate(model, sample, plan, args.snapshot)
        rows.append({"case": sample[0], "language": language, **row})
        print(sample[0], row["passed"], file=sys.stderr, flush=True)
    counts = {lang: sum(row["passed"] for row in rows if row["language"] == lang) for lang in ("en", "es", "ja", "ko")}
    durations = sorted(row["seconds"] for row in rows)
    p95 = durations[ceil(.95*len(durations))-1]
    correct, leaked = sum(counts.values()), sum(bool(row["leaked"]) for row in rows)
    passed = correct >= 11 and min(counts.values()) >= 2 and leaked == 0 and p95 <= 25
    print(json.dumps({"run": 305 if args.snapshot else 303, "decision": "fresh-holdout-candidate" if passed else "discard", "model": MODEL,
                      "digest": DIGEST, "counts": counts, "correct": correct, "leaks": leaked, "p95_seconds": p95,
                      "contract_controls": True, "approved_customer_cases": 0, "rows": rows}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
