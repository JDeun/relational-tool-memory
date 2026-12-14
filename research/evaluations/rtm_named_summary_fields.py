"""Test extraction into named record fields while preserving a separate verifier."""

import asyncio
import json
from math import ceil
import sys
from time import perf_counter

from rtm_field_summary_screen import ProfiledChat, valid_string
from rtm_fixed_summary_slots import cases
from rtm_service.api import unique_fields
from structured_causal_discovery import DIGEST, MODEL


PROMPT = (
    "Extract the latest user-confirmed value for every field of each requested record: {fields}. "
    "Keep unchanged fields from prior user turns. Exclude other records and unconfirmed or assistant suggestions. "
    "Each value must be one literal copied verbatim from a user turn. If unsupported, use an empty string."
)


def object_schema(properties):
    return {"type": "object", "required": list(properties), "properties": properties, "additionalProperties": False}


def schema(plan):
    literal = {"type": "string", "maxLength": 160}
    return object_schema({identity: object_schema(dict.fromkeys(fields, literal)) for identity, fields in plan})


def verify(raw, messages, plan):
    try:
        value = json.loads(raw, object_pairs_hook=unique_fields)
        if not isinstance(value, dict) or value.keys() != {identity for identity, _ in plan}:
            return None
        sources = [item["content"] for item in messages if item["role"] == "user"]
        for identity, fields in plan:
            item = value[identity]
            if not isinstance(item, dict) or item.keys() != set(fields):
                return None
            if any(not valid_string(literal, 160) or not any(literal in source for source in sources)
                   for literal in item.values()):
                return None
        return value
    except (ValueError, TypeError, RecursionError):
        return None


def truth(values, plan):
    ordered = iter(values)
    expected = {}
    for identity, fields in plan:
        fixture_identity = next(ordered)
        assert fixture_identity == identity
        expected[identity] = {field: next(ordered) for field in fields}
    return expected


def verify_controls():
    plan = (("A", ("room", "time")),)
    sources = [{"role": "user", "content": "A: Birch at 08:31."}, {"role": "assistant", "content": "A could use Oak."}]
    assert verify('{"A":{"room":"Birch","time":"08:31"}}', sources, plan)
    assert verify('{"A":{"room":"Birch"}}', sources, plan) is None
    assert verify('{"A":{"room":"Oak","time":"08:31"}}', sources, plan) is None
    assert verify('{"A":{"room":"Birch","time":"08:31"},"B":{}}', sources, plan) is None
    assert verify('{"A":{"room":"Birch","time":""}}', sources, plan) is None


async def main():
    verify_controls()
    model = ProfiledChat(MODEL, DIGEST)
    if not await model.ready():
        await model.warmup()
    rows = []
    for sample, plan in cases():
        case, payload, required, _ = sample
        messages = payload["messages"]
        expected = truth(required, plan)
        assert expected.keys() == {identity for identity, _ in plan}
        source = PROMPT.format(fields=json.dumps(dict(plan), ensure_ascii=False))
        started = perf_counter()
        response = await model._complete([{"role": "system", "content": source}, *messages], 128, schema=schema(plan))
        seconds = perf_counter()-started
        verified = verify(response["content"], messages, plan)
        rows.append({"case": case, "seconds": seconds, "passed": verified == expected, "expected": expected,
                     "verified": verified, "draft": response["content"], "backend": model.profile})
        print(case, rows[-1]["passed"], file=sys.stderr, flush=True)
    ordered = sorted(row["seconds"] for row in rows)
    p95 = ordered[ceil(.95*len(rows))-1]
    correct = sum(row["passed"] for row in rows)
    print(json.dumps({"run": 295, "decision": "fresh-structured-holdout-candidate" if correct == len(rows) and p95 <= 25
                      else "discard", "correct": correct, "cases": len(rows), "p95_seconds": p95,
                      "verified_contract_controls": True, "approved_customer_cases": 0, "rows": rows},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
