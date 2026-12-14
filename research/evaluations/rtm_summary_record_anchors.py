"""Screen explicit links from ordinal references to the original record IDs."""

import asyncio
import json
from math import ceil
import re
import sys
from time import perf_counter

from rtm_field_summary_screen import ProfiledChat
from rtm_multilingual_revision_context import normalized
from rtm_named_summary_fields import schema, truth, verify, verify_controls
from rtm_summary_chronological_evidence import PROMPT
from rtm_summary_separate_update import IDENTIFIERS
from rtm_summary_workflow_holdout import holdout
from structured_causal_discovery import DIGEST, MODEL


CUES = {
    "en": r"\b(?P<one>first)|\b(?P<two>second)|\b(?P<three>third)",
    "es": r"\b(?P<one>primer(?:o|a)?)\b|\b(?P<two>segund[oa])\b|\b(?P<three>tercer(?:o|a)?)\b",
    "ja": r"(?P<one>最初|一番目)|(?P<two>二番目)|(?P<three>三番目)",
    "ko": r"(?P<one>첫(?:\s*번째)?)|(?P<two>두\s*번째)|(?P<three>세\s*번째)",
}
EN_SUFFIX = re.compile(r"\s+(?:item|record|shipment|stock|count|location)\b", re.IGNORECASE)
ES_PRECEDING = re.compile(r"(?:\bel|\bla|\bdel|\bal)\s*$", re.IGNORECASE)
ES_SUFFIX = re.compile(r"\s+(?:lote|registro|env[ií]o|cantidad|ubicaci[oó]n)\b", re.IGNORECASE)
SLOT = {"one": 0, "two": 1, "three": 2}


def annotate(text, language, catalogue):
    refs = []

    def mark(match):
        original, position = match[0], SLOT[match.lastgroup]
        if position >= len(catalogue):
            return original
        if language == "en" and not EN_SUFFIX.match(text[match.end():]):
            return original
        if (language == "es" and not ES_PRECEDING.search(text[:match.start()])
                and not ES_SUFFIX.match(text[match.end():])):
            return original
        identity = catalogue[position]
        refs.append(identity)
        return f"{original} [record {identity}]"

    mutated = re.sub(CUES[language], mark, text, flags=re.IGNORECASE)
    return mutated, refs


def controls():
    catalogue = ("CASE-1", "CASE-2", "CASE-3")
    assert annotate("Corrected first. The first count is higher.", "en", catalogue)[1] == ["CASE-1"]
    assert annotate("Primero lo corregí. El tercero se traslada.", "es", catalogue)[1] == ["CASE-3"]
    assert annotate("最初の数量を訂正、三番目の住所も訂正します。", "ja", catalogue)[1] == ["CASE-1", "CASE-3"]
    assert annotate("첫 수량과 세 번째 위치를 수정합니다.", "ko", catalogue[:2])[1] == ["CASE-1"]


async def complete_scoped(model, language, messages, plan):
    catalogue = tuple(dict.fromkeys(IDENTIFIERS.findall(messages[0]["content"])))
    assert set(catalogue).issuperset(identity for identity, _ in plan)
    indexed, references = [], {}
    for index, row in enumerate(messages, start=1):
        text = row["content"]
        if index > 1 and row["role"] == "user":
            text, refs = annotate(text, language, catalogue)
            if refs:
                references[index] = refs
        indexed.append({"turn": index, "role": row["role"], "content": text})
    data = {"requested_fields": dict(plan), "request": indexed[-1], "history": indexed[:-1]}
    prompt = [
        {"role": "system", "content": PROMPT + " The notation [record ID] links a reference to the record named there. "
         "Use the linked record for that reference only. For a numeric field return the literal number without its unit."},
        {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
    ]
    started = perf_counter()
    response = await model._complete(prompt, 128, schema=schema(plan))
    seconds = perf_counter()-started
    values = verify(response["content"], messages, plan)
    return {"seconds": seconds, "verified": values, "record_annotations": references,
            "draft": response["content"], "backend": model.profile}


async def evaluate(model, language, sample, plan):
    _, payload, required, forbidden = sample
    result = await complete_scoped(model, language, payload["messages"], plan)
    values = result["verified"]
    expected = truth(required, plan)
    returned = [normalized(value) for row in (values or {}).values() for value in row.values()]
    leaked = sorted({item for item in forbidden if any(normalized(item) in value for value in returned)})
    return {**result, "passed": values == expected and not leaked, "expected": expected, "leaked": leaked}


async def main():
    controls()
    verify_controls()
    model = ProfiledChat(MODEL, DIGEST)
    if not await model.ready():
        await model.warmup()
    rows = []
    for language, sample, plan in holdout():
        row = await evaluate(model, language, sample, plan)
        rows.append({"case": sample[0], "language": language, **row})
        print(sample[0], row["passed"], file=sys.stderr, flush=True)
    counts = {lang: sum(row["passed"] for row in rows if row["language"] == lang) for lang in CUES}
    durations = sorted(row["seconds"] for row in rows)
    p95 = durations[ceil(.95*len(durations))-1]
    correct, leaked = sum(counts.values()), sum(bool(row["leaked"]) for row in rows)
    passed = correct >= 11 and min(counts.values()) >= 2 and leaked == 0 and p95 <= 25
    print(json.dumps({"run": 311, "decision": "fresh-holdout-candidate" if passed else "discard", "model": MODEL,
                      "digest": DIGEST, "counts": counts, "correct": correct, "leaks": leaked, "p95_seconds": p95,
                      "approved_customer_cases": 0, "rows": rows}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
