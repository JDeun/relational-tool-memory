"""Produce label-free candidate scores. Only the public question file is read."""

import hashlib
import json
import sys

from rtm_bfcl_questions import FIELDS, PAIR, REV, lexical, order, parse, prompt

RUNS = ("lexical", "q06-pair", "q06-fields", "q17-pair")


def make(rows, groups, run):
    if run not in RUNS:
        raise ValueError(run)
    views = (
        PAIR + FIELDS if run == "lexical" else FIELDS if run == "q06-fields" else PAIR
    )
    entries = []
    texts = []
    for i, (row, group) in enumerate(zip(rows, groups, strict=True)):
        for v in views:
            s = prompt(row, i, v)
            texts.append(s)
            out = {
                "row": i,
                "group": group,
                "view": v,
                "order": order(i, len(row["function"]), v),
            }
            if run == "lexical":
                out.update(lexical(row, i, v))
            entries.append(out)
    return entries, texts


def main(run, raw):
    rows, groups = parse(raw)
    entries, texts = make(rows, groups, run)
    record = {
        "run": run,
        "revision": REV,
        "question_sha256": hashlib.sha256(raw).hexdigest(),
        "prompt_sha256": hashlib.sha256(
            json.dumps(texts, ensure_ascii=False).encode()
        ).hexdigest(),
        "entries": entries,
    }
    if run != "lexical":
        from rtm_bfcl_forward import run as execute

        record["model"] = execute(run[1:3], entries, texts, run.endswith("pair"))
    print(json.dumps(record, allow_nan=False, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main(sys.argv[1], sys.stdin.buffer.read())
