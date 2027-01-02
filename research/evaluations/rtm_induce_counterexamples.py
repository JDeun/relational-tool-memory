"""Post-hoc ledger analysis of contradictions in the selected programs."""

import hashlib
import json
import lzma
import random
from collections import Counter

from rtm_induce_lang import OPS, program
from rtm_induce_tasks import cases
from rtm_induce_transfer import ROOT, extra_rows, select


def study(i):
    raw = (ROOT / ("first.json.xz", "second.json.xz")[i]).read_bytes()
    logs = json.loads(lzma.decompress(raw))["runs"]
    reference = json.loads((ROOT / "transfer.json").read_bytes())[i]
    assert hashlib.sha256(raw).hexdigest() == reference["sha256"]
    gen = random.Random(503103001 + 1000 * i)
    rows = cases(i)
    modes = ("memory", "solo", "no_check")
    counts = {k: Counter() for k in modes}
    example = None
    for number, (w, record) in enumerate(zip(rows, logs, strict=True), 1):
        extra = extra_rows(gen, w.rows)
        y = tuple(program(w.code, x) for x in extra)
        pair = tuple(program(w.code, x) for x in w.rows[-2:])
        for mode in modes:
            d = record["events"][1][mode]
            code, ties = select(w.rows, w.clean, d)
            past = all(
                program(code, row) == t
                for row, t in zip(w.rows[:3], w.clean, strict=True)
            )
            query = d["check"]
            probe = query is None or program(code, w.rows[query[0]]) == tuple(query[1])
            fit = past and probe
            two = tuple(program(code, x) for x in w.rows[-2:]) == pair
            outcomes = tuple(program(code, x) for x in extra)
            valid = outcomes == y
            c = counts[mode]
            c["agrees"] += int(fit)
            c["agrees_valid"] += int(fit and valid)
            c["conflict_but_valid"] += int(not fit and valid)
            c["two_but_conflict"] += int(two and not fit)
            c["two_but_probe_conflict"] += int(two and not probe)
            c["lost_with_conflict"] += int(two and not valid and not fit)
            c["lost_even_if_agrees"] += int(two and not valid and fit)
            c["pair"] += int(two)
            if mode == "memory" and two and not valid and ties == 1 and example is None:
                idx = next(j for j, v in enumerate(outcomes) if y[j] != v)

                def detail(row, code=code, truth=w.code):
                    return {
                        "input": row,
                        "truth": program(truth, row),
                        "selected": program(code, row),
                    }

                example = {
                    "case": number,
                    "true_ops": [OPS[j] for j in w.code],
                    "selected_ops": [OPS[j] for j in code],
                    "observed": [detail(x) for x in w.rows[:3]],
                    "probe": detail(w.rows[query[0]]),
                    "targets": [detail(x) for x in w.rows[-2:]],
                    "example": detail(extra[idx]),
                    "exact_code_generated": list(w.code) in d["attempts"],
                }
    for mode, c in counts.items():
        base = reference["methods"][mode]
        assert c["pair"] == base["pair"]
        assert c["agrees_valid"] + c["conflict_but_valid"] == base["all64"]
        assert c["lost_with_conflict"] + c["lost_even_if_agrees"] == base["lost"]
    return {"sha256": reference["sha256"], "counts": counts, "example": example}


if __name__ == "__main__":
    print(json.dumps([study(0), study(1)], indent=2, sort_keys=True))
