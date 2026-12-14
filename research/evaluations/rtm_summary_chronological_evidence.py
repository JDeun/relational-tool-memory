"""Screen ordered conversation evidence for named record fields."""

import asyncio
import json
from math import ceil
import sys
from time import perf_counter

from rtm_field_summary_screen import ProfiledChat
from rtm_fixed_summary_slots import cases
from rtm_multilingual_revision_context import normalized
from rtm_named_summary_fields import schema, truth, verify, verify_controls
from structured_causal_discovery import DIGEST, MODEL


PROMPT = (
    "Extract every requested field for every requested record from the conversation data. "
    "Resolve references such as first or second using the user's original record order. For each field, "
    "use the latest confirmed user value by turn number. A correction replaces only the field it mentions. "
    "Keep unchanged values from earlier turns. Assistant turns provide context for references only. "
    "Copy an exact literal from user text into each requested field, or use an empty string if unsupported."
)


def source(messages, plan, *, reverse):
    rows = [{"turn": index, **item} for index, item in enumerate(messages, start=1)]
    return [{"role": "system", "content": PROMPT},
            {"role": "user", "content": json.dumps({"requested_fields": dict(plan), "request": rows[-1],
                                                     "history": rows[-2::-1] if reverse else rows[:-1]},
                                                    ensure_ascii=False)}]


async def evaluate(model, sample, plan, reverse):
    _, payload, required, forbidden = sample
    messages = payload["messages"]
    prompt = source(messages, plan, reverse=reverse)
    started = perf_counter()
    response = await model._complete(prompt, 128, schema=schema(plan))
    seconds = perf_counter()-started
    values = verify(response["content"], messages, plan)
    expected = truth(required, plan)
    returned = [value for record in (values or {}).values() for value in record.values()]
    leaked = sorted({item for item in forbidden for value in returned if normalized(item) in normalized(value)})
    return {"passed": values == expected and not leaked, "seconds": seconds, "leaked": leaked, "verified": values,
            "expected": expected, "draft": response["content"], "backend": model.profile}


async def main():
    verify_controls()
    model = ProfiledChat(MODEL, DIGEST)
    if not await model.ready():
        await model.warmup()
    rows = []
    for i, (sample, plan) in enumerate(cases()):
        arms = ("forward", "reverse") if i % 2 == 0 else ("reverse", "forward")
        row = {name: await evaluate(model, sample, plan, name == "reverse") for name in arms}
        rows.append({"case": sample[0], **row})
        print(sample[0], {name: row[name]["passed"] for name in arms}, file=sys.stderr, flush=True)
    scores = {}
    for name in ("forward", "reverse"):
        results = [row[name] for row in rows]
        correct = sum(row["passed"] for row in results)
        combined = sum(row["passed"] for row in results[:4])
        leaks = sum(bool(row["leaked"]) for row in results)
        durations = sorted(row["seconds"] for row in results)
        p95 = durations[ceil(.95*len(durations))-1]
        scores[name] = {"correct": correct, "multiple": combined, "leaks": leaks, "p95_seconds": p95,
                        "passed": correct == 8 and combined == 4 and leaks == 0 and p95 <= 25}
    print(json.dumps({"run": 300, "model": MODEL, "digest": DIGEST, "scores": scores,
                      "decision": "fresh-structured-holdout-candidate" if any(row["passed"] for row in scores.values())
                      else "discard", "approved_customer_cases": 0, "rows": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
