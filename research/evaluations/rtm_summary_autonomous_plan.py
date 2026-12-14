"""Check whether a model can choose requested fields before resolving values."""

import argparse
import asyncio
import json
from math import ceil
import re
import sys
from time import perf_counter

from rtm_field_summary_screen import ProfiledChat
from rtm_multilingual_revision_context import normalized
from rtm_named_summary_fields import object_schema, truth
from rtm_service.api import unique_fields
from rtm_summary_anchor_fresh import heldout
from rtm_summary_record_anchors import complete_scoped
from rtm_summary_separate_update import IDENTIFIERS
from structured_causal_discovery import DIGEST, MODEL


PROMPT = (
    "Produce a compact plan for the final user's request. The keys are the available records. For each record, "
    "list only the exact kinds of facts requested about that record, using short English field labels. "
    "Use an empty list for unrelated records. Do not copy any factual values, dates, names or identifiers "
    "into the lists. A request for current confirmed information still names the fields to look up."
)
ALIASES = {
    "pickup point": {"pickup point", "pickup location", "collection point", "collection location", "pickup site", "pick up point",
                     "point of pickup", "point of collection", "pickup"},
    "activation date": {"activation date", "effective date", "active from date", "activation", "date of activation"},
    "supplier": {"supplier", "vendor", "provider", "supplier name", "contractor"},
    "renewal date": {"renewal date", "renewal", "next renewal date", "date of renewal"},
    "facility": {"facility", "inspection facility", "site", "location", "inspection site", "inspection location"},
    "start time": {"start time", "starting time", "inspection start time", "time of start", "start", "time"},
}
FIELD = re.compile(r"[A-Za-z0-9][A-Za-z0-9 -]{0,39}")
REGISTRY = ("activation date", "approver", "carrier", "destination", "due date", "facility", "pickup point",
            "quantity", "reference code", "renewal date", "start time", "supplier", "time zone")


def checked_plan(raw, catalogue, requested, registry=None):
    try:
        output = json.loads(raw, object_pairs_hook=unique_fields)
    except (TypeError, ValueError, RecursionError):
        return ()
    if not isinstance(output, dict) or output.keys() != set(catalogue):
        return ()
    plan = []
    for identity, fields in output.items():
        if (not isinstance(fields, list) or len(fields) > 5
                or any(not isinstance(field, str) or not FIELD.fullmatch(field) for field in fields)
                or len(set(map(str.casefold, fields))) != len(fields)):
            return ()
        if registry is not None and not set(fields) <= set(registry):
            return ()
        if fields:
            plan.append((identity, tuple(fields)))
    if requested and {identity for identity, _ in plan} != requested:
        return ()
    return tuple(plan)


def canonical_plan(plan):
    alias = {label: key for key, labels in ALIASES.items() for label in labels}
    return {identity: {alias.get(normalized(field).replace("-", " "), normalized(field)) for field in fields}
            for identity, fields in plan}


async def infer_plan(model, messages, registry):
    catalogue = tuple(dict.fromkeys(IDENTIFIERS.findall(messages[0]["content"])))
    request = messages[-1]["content"]
    requested = set(IDENTIFIERS.findall(request))
    item = {"type": "string", "maxLength": 40}
    data = {"record_catalogue": catalogue, "final_request": request}
    instruction = PROMPT
    if registry is not None:
        item["enum"] = registry
        data["available_fields"] = registry
        instruction += " Choose field labels exactly as shown in available_fields."
    fields = {"type": "array", "maxItems": 5, "items": item}
    prompt = [{"role": "system", "content": instruction},
              {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]
    reply = await model._complete(prompt, 128, schema=object_schema(dict.fromkeys(catalogue, fields)))
    return checked_plan(reply["content"], catalogue, requested, registry), reply["content"]


async def evaluate(model, language, ambiguous, sample, gold_plan, registry):
    _, payload, required, forbidden = sample
    messages = payload["messages"]
    started = perf_counter()
    plan, raw = await infer_plan(model, messages, registry)
    plan_seconds = perf_counter()-started
    resolution = (await complete_scoped(model, language, messages, plan)) if plan else {"verified": None}
    seconds = perf_counter()-started
    values = resolution["verified"]
    expected = truth(required, gold_plan)
    requested = {identity: set(fields) for identity, fields in gold_plan}
    proposed = canonical_plan(plan)
    exact_plan = proposed == requested and all(len(proposed[identity]) == len(fields) for identity, fields in plan)
    matched = None
    if exact_plan and values is not None:
        matched = {identity: {} for identity, _ in plan}
        for identity, fields in plan:
            for field in fields:
                standard, = canonical_plan(((identity, (field,)),))[identity]
                matched[identity][standard] = values[identity][field]
    returned = [normalized(value) for row in (values or {}).values() for value in row.values()]
    leaked = sorted({item for item in forbidden if any(normalized(item) in value for value in returned)})
    return {"passed": (values is None if ambiguous else matched == expected) and not leaked, "exact_plan": exact_plan,
            "leaked": leaked, "seconds": seconds, "planning_seconds": plan_seconds, "plan": plan, "plan_draft": raw,
            "value_extraction": resolution, "expected": expected}


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", action="store_true")
    args = parser.parse_args()
    registry = REGISTRY if args.registry else None
    assert checked_plan('{"ABC-1":["site"],"ABC-2":[]}', ("ABC-1", "ABC-2"), {"ABC-1"}) == (("ABC-1", ("site",)),)
    assert checked_plan('{"ABC-1":[],"ABC-2":["site"]}', ("ABC-1", "ABC-2"), {"ABC-1"}) == ()
    assert checked_plan('{"ABC-1":["site","Site"]}', ("ABC-1",), {"ABC-1"}) == ()
    assert checked_plan('{"ABC-1":["recipient"]}', ("ABC-1",), {"ABC-1"}, REGISTRY) == ()
    model = ProfiledChat(MODEL, DIGEST)
    if not await model.ready():
        await model.warmup()
    rows = []
    for language, ambiguous, sample, plan in heldout():
        row = await evaluate(model, language, ambiguous, sample, plan, registry)
        rows.append({"case": sample[0], "language": language, "ambiguous": ambiguous, **row})
        print(sample[0], {"correct": row["passed"], "plan": row["exact_plan"]}, file=sys.stderr, flush=True)
    answered = [row for row in rows if not row["ambiguous"]]
    counts = {lang: sum(row["passed"] for row in answered if row["language"] == lang) for lang in ("en", "es", "ja", "ko")}
    correct, leaks = sum(counts.values()), sum(bool(row["leaked"]) for row in rows)
    exact = sum(row["exact_plan"] for row in answered)
    withheld = sum(row["passed"] for row in rows if row["ambiguous"])
    times = sorted(row["seconds"] for row in rows)
    p95 = times[ceil(.95*len(times))-1]
    passed = correct >= 11 and min(counts.values()) >= 2 and leaks == 0 and withheld == 4 and p95 <= 25
    print(json.dumps({"run": 316 if registry else 315, "decision": "fresh-automatic-plan-candidate" if passed else "discard", "model": MODEL,
                      "digest": DIGEST, "counts": counts, "correct": correct, "leaks": leaks, "exact_plans": exact,
                      "ambiguity_withheld": withheld, "p95_seconds": p95, "approved_customer_cases": 0, "rows": rows},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
