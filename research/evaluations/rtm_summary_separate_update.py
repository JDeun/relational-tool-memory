"""Separate the first observed values from subsequent named corrections."""

import asyncio
import json
from math import ceil
import re
import sys
from time import perf_counter

from rtm_field_summary_screen import ProfiledChat, valid_string
from rtm_multilingual_revision_context import normalized
from rtm_named_summary_fields import schema, truth
from rtm_service.api import unique_fields
from rtm_summary_workflow_holdout import holdout
from structured_causal_discovery import DIGEST, MODEL


IDENTIFIERS = re.compile(r"(?<![A-Za-z0-9_-])[A-Z][A-Z0-9]{1,15}[-_][A-Z0-9][A-Z0-9_-]{0,23}(?![A-Za-z0-9_-])")
INITIAL = (
    "Fill every named field for each requested record using this initial user statement only. "
    "Copy the exact stated value, or use an empty string if that field is absent. "
    "An identifier labels a record and is not itself the value. For amounts and quantities use the number only."
)
UPDATE = (
    "Find only explicitly confirmed NEW FIELD VALUES in these follow-up user messages. "
    "Use the record order from the original statement to resolve first, second and third. "
    "For each requested record and field return the newest confirmed replacement, preserving its exact spelling. "
    "Return an empty string for every field that was kept or never changed. Ignore proposals, withdrawn amounts "
    "and old values mentioned as rejected. Do not change the record identity. For amounts and quantities copy the number only."
)


def accepted(raw, sources, plan):
    try:
        result = json.loads(raw, object_pairs_hook=unique_fields)
    except (ValueError, TypeError, RecursionError):
        return None
    if not isinstance(result, dict) or result.keys() != {identity for identity, _ in plan}:
        return None
    receipt = {}
    for identity, fields in plan:
        row = result[identity]
        if not isinstance(row, dict) or row.keys() != set(fields):
            return None
        receipt[identity] = {}
        for field, value in row.items():
            if value == "":
                continue
            if not valid_string(value, 160) or value in result:
                return None
            turn = next((index for index, text in reversed(sources) if value in text), None)
            if turn is None:
                return None
            receipt[identity][field] = (value, turn)
    return receipt


def controls():
    plan = (("JOB-A", ("room", "time")),)
    sources = [(3, "Change the room to Lime."), (6, "Confirmed time 18:02.")]
    assert accepted('{"JOB-A":{"room":"Lime","time":"18:02"}}', sources, plan) == {
        "JOB-A": {"time": ("18:02", 6), "room": ("Lime", 3)}}
    assert accepted('{"JOB-A":{"room":"Lemon","time":"18:02"}}', sources, plan) is None
    assert accepted('{"JOB-A":{"room":"Lime","time":""}}', sources, plan) == {"JOB-A": {"room": ("Lime", 3)}}
    assert accepted('{"JOB-A":{"room":"Lime"}}', sources, plan) is None


async def stage(model, instruction, payload, plan):
    data = {"fields": dict(plan), **payload}
    prompt = [{"role": "system", "content": instruction},
              {"role": "user", "content": json.dumps(data, ensure_ascii=False, separators=(",", ":"))}]
    started = perf_counter()
    reply = await model._complete(prompt, 128, schema=schema(plan))
    return {"seconds": perf_counter()-started, "draft": reply["content"], "backend": model.profile}


async def evaluate(model, sample, plan):
    _, payload, required, forbidden = sample
    messages = payload["messages"]
    founding = messages[0]["content"]
    catalogue = tuple(dict.fromkeys(IDENTIFIERS.findall(founding)))
    assert set(catalogue).issuperset(identity for identity, _ in plan)
    updates = [(index, row["content"]) for index, row in enumerate(messages[1:], start=2) if row["role"] == "user"]
    started = perf_counter()
    base = await stage(model, INITIAL, {"initial_statement": founding}, plan)
    changed = await stage(model, UPDATE, {"original_record_order": catalogue, "follow_up": updates}, plan)
    elapsed = perf_counter()-started
    original = accepted(base["draft"], [(1, founding)], plan)
    changes = accepted(changed["draft"], updates, plan)
    values, origins = None, None
    if original is not None and changes is not None:
        merged = {identity: {**original[identity], **changes[identity]} for identity, _ in plan}
        if all(merged[identity].keys() == set(fields) for identity, fields in plan):
            values = {identity: {field: item[0] for field, item in records.items()} for identity, records in merged.items()}
            origins = {identity: {field: item[1] for field, item in records.items()} for identity, records in merged.items()}
    expected = truth(required, plan)
    returned = [normalized(value) for record in (values or {}).values() for value in record.values()]
    leaked = sorted({item for item in forbidden if any(normalized(item) in value for value in returned)})
    return {"passed": values == expected and not leaked, "seconds": elapsed, "leaked": leaked, "verified": values,
            "expected": expected, "origins": origins, "initial": base, "changes": changed,
            "invalid_initial": original is None, "invalid_changes": changes is None}


async def main():
    controls()
    model = ProfiledChat(MODEL, DIGEST)
    if not await model.ready():
        await model.warmup()
    rows = []
    for language, sample, plan in holdout():
        row = await evaluate(model, sample, plan)
        rows.append({"case": sample[0], "language": language, **row})
        print(sample[0], row["passed"], flush=True, file=sys.stderr)
    counts = {lang: sum(row["passed"] for row in rows if row["language"] == lang) for lang in ("en", "es", "ja", "ko")}
    durations = sorted(row["seconds"] for row in rows)
    p95 = durations[ceil(.95*len(durations))-1]
    correct, leaked = sum(counts.values()), sum(bool(row["leaked"]) for row in rows)
    passed = correct >= 11 and min(counts.values()) >= 2 and leaked == 0 and p95 <= 25
    print(json.dumps({"run": 307, "decision": "fresh-holdout-candidate" if passed else "discard", "model": MODEL,
                      "digest": DIGEST, "counts": counts, "correct": correct, "leaks": leaked, "p95_seconds": p95,
                      "approved_customer_cases": 0, "rows": rows}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
