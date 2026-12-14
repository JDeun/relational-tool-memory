"""Evaluate selection from per-record business schemas with exact user evidence."""

import asyncio
from datetime import date, time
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


SCHEMAS = {
    "permit": {
        "pickup point": ("text", "Physical location where the holder collects the issued item."),
        "activation date": ("date", "Calendar day the permit becomes usable."),
        "expiry date": ("date", "Calendar day the permit stops being usable."),
        "issuing office": ("text", "Office that issues or approves the permit."),
        "delivery destination": ("text", "Destination for an item sent by the issuing office."),
    },
    "subscription": {
        "supplier": ("text", "Organization that supplies the subscription."),
        "renewal date": ("date", "Calendar day the active subscription renews."),
        "billing date": ("date", "Calendar day an invoice is billed."),
        "account contact": ("text", "Named contact responsible for the subscription account."),
        "billing address": ("text", "Address where the invoice is sent."),
    },
    "inspection": {
        "facility": ("text", "Physical site or building where the inspection is performed."),
        "start time": ("time", "Clock time at which the inspection begins."),
        "end time": ("time", "Clock time at which the inspection is expected to end."),
        "inspection date": ("date", "Calendar date of the inspection."),
        "inspection lead": ("text", "Person or team leading the inspection."),
    },
    "dispatch": {
        "dispatch desk": ("text", "Desk or location from which an approved shipment is sent."),
        "destination": ("text", "Physical location receiving the shipment."),
        "dispatch date": ("date", "Calendar date on which the shipment leaves."),
        "arrival date": ("date", "Calendar date on which the shipment is expected to arrive."),
        "carrier": ("text", "Organization that moves the shipment."),
    },
}
PROMPT = (
    "Select just the fields requested for each record in the user's request. Each record has a registered "
    "record type with available field names and meanings. Output object keys using the supplied records, and arrays "
    "of their exact field names. Use an empty list for records outside the request. Never include field values."
)
DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
CLOCK = re.compile(r"[0-9]{2}:[0-9]{2}")


def valid_value(value, kind):
    if kind == "text":
        return bool(value.strip()) and len(value) <= 160
    try:
        if kind == "date" and DATE.fullmatch(value):
            date.fromisoformat(value)
            return True
        if kind == "time" and CLOCK.fullmatch(value):
            time.fromisoformat(value)
            return True
    except ValueError:
        return False
    return False


def plan_schema(record_types, schemas=SCHEMAS):
    return object_schema({record: {"type": "array", "maxItems": 5, "uniqueItems": True,
                                  "items": {"type": "string", "enum": list(schemas[kind])}}
                          for record, kind in record_types.items()})


def accepted_plan(raw, record_types, explicitly_requested, schemas=SCHEMAS):
    try:
        values = json.loads(raw, object_pairs_hook=unique_fields)
    except (TypeError, ValueError, RecursionError):
        return ()
    if not isinstance(values, dict) or values.keys() != record_types.keys():
        return ()
    plan = []
    for record, fields in values.items():
        if (not isinstance(fields, list) or len(fields) > 5 or any(not isinstance(field, str) for field in fields)
                or len(set(fields)) != len(fields) or set(fields) - schemas[record_types[record]].keys()):
            return ()
        if fields:
            plan.append((record, tuple(fields)))
    if explicitly_requested and {record for record, _ in plan} != explicitly_requested:
        return ()
    return tuple(plan)


async def resolve(model, language, messages, record_types, evidence_reader=complete_scoped, *, schemas=SCHEMAS):
    assert set(record_types) == set(IDENTIFIERS.findall(messages[0]["content"]))
    request = messages[-1]["content"]
    types = {name: {field: meaning for field, (_, meaning) in schemas[name].items()}
             for name in sorted(set(record_types.values()))}
    prompt = [{"role": "system", "content": PROMPT}, {"role": "user", "content": json.dumps(
        {"records": record_types, "field_definitions": types, "request": request}, ensure_ascii=False)}]
    started = perf_counter()
    response = await model._complete(prompt, 128, schema=plan_schema(record_types, schemas))
    planning_seconds = perf_counter()-started
    plan = accepted_plan(response["content"], record_types, set(IDENTIFIERS.findall(request)), schemas)
    result = await evidence_reader(model, language, messages, plan) if plan else {"verified": None}
    seconds = perf_counter()-started
    values = result["verified"]
    if values is not None and any(not valid_value(value, schemas[record_types[record]][field][0])
                                  for record, fields in values.items() for field, value in fields.items()):
        values = None
    return {"seconds": seconds, "planning_seconds": planning_seconds, "plan": plan, "plan_draft": response["content"],
            "evidence": result, "verified": values}


async def trial(model, language, ambiguous, sample, plan, record_types, evidence_reader=complete_scoped, *, schemas=SCHEMAS):
    name, payload, required, forbidden = sample
    result = await resolve(model, language, payload["messages"], record_types, evidence_reader, schemas=schemas)
    expected = truth(required, plan)
    values = result["verified"]
    leaked = [item for item in forbidden if any(normalized(item) in normalized(value)
                                                for fields in (values or {}).values() for value in fields.values())]
    passed = (values is None if ambiguous else values == expected) and not leaked
    return {"case": name, "language": language, "ambiguous": ambiguous, "expected": expected,
            "passed": passed, "leaks": leaked, **result}


def summarize(rows):
    counts = {lang: sum(row["passed"] for row in rows if row["language"] == lang and not row["ambiguous"])
              for lang in ("en", "es", "ja", "ko")}
    intervals = sorted(row["seconds"] for row in rows)
    return {"correct": sum(counts.values()), "per_language": counts, "leaks": sum(bool(row["leaks"]) for row in rows),
            "withheld": sum(row["passed"] for row in rows if row["ambiguous"]), "p95_seconds": intervals[ceil(.95*len(rows))-1]}


def cases():
    kinds = {"1": "permit", "2": "subscription", "3": "inspection", "4": "permit"}
    for language, ambiguous, sample, plan in heldout():
        records = IDENTIFIERS.findall(sample[1]["messages"][0]["content"])
        yield language, ambiguous, sample, plan, dict.fromkeys(records, kinds[sample[0][-1]])


async def main():
    assert valid_value("2031-08-05", "date") and not valid_value("2031-02-30", "date")
    assert valid_value("06:24", "time") and not valid_value("06:87", "time")
    assert accepted_plan('{"ABC-1":["facility"]}', {"ABC-1": "permit"}, {"ABC-1"}) == ()
    model = ProfiledChat(MODEL, DIGEST)
    if not await model.ready():
        await model.warmup()
    rows = []
    for case in cases():
        row = await trial(model, *case)
        rows.append(row)
        print(row["case"], row["passed"], file=sys.stderr, flush=True)
    metrics = summarize(rows)
    passed = (metrics["correct"] >= 11 and min(metrics["per_language"].values()) >= 2 and metrics["leaks"] == 0
              and metrics["withheld"] == 4 and metrics["p95_seconds"] <= 25)
    print(json.dumps({"run": 318, "decision": "fresh-contract-candidate" if passed else "discard", "model": MODEL,
                      "digest": DIGEST, **metrics, "approved_customer_cases": 0, "rows": rows}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
