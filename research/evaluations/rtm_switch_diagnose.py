"""Disentangle readout failure, transfer failure and information lost to erasure."""

import json
import sys
from collections import Counter
from pathlib import Path

ORDER = ((0, 2, 3, 1), (1, 3, 2, 0))
COMPARE = ("base", "full", "random", "late", "pre")
KINDS = ("same", "cross", "placebo")


def decode(pair):
    return tuple(order[i] for order, i in zip(ORDER, pair, strict=True))


def coherent(pair):
    return pair[0] == pair[1]


def compose(base, full, axis):
    if not (coherent(base) and coherent(full) and base[0] ^ full[0] == 3):
        return None
    return base[0] ^ (2 >> axis)


def diagnostic(rows):
    if (
        len(rows) != 96
        or len({(r["kind"], r["group"], r["state"], r["axis"]) for r in rows}) != 96
    ):
        raise ValueError("expected one row per case")
    incompatible = Counter()
    result = {}
    for kind in KINDS:
        subset = [r for r in rows if r["kind"] == kind]
        comp = dict.fromkeys(("n", "expected", "true", "both"), 0)
        gaps = {k: [0, 0] for k in COMPARE}
        conditions = {
            k: dict.fromkeys(("n", "correct"), 0)
            for k in ("both_correct", "read_error")
        }
        for r in subset:
            pred = {k: decode(v) for k, v in r["pred"].items()}
            for k, pair in pred.items():
                incompatible[k] += int(not coherent(pair))
            axis = r["axis"]
            state = r["state"]
            target = state if kind == "placebo" else state ^ (2 >> axis)
            changed = pred["swap"]
            hit = changed == (target, target)
            g = r["group"] // 2
            for method in COMPARE:
                gaps[method][g] += hit - (pred[method] == (target, target))
            if kind == "placebo":
                continue
            both = pred["base"] == (state, state) and pred["natural"] == (
                target,
                target,
            )
            section = conditions["both_correct" if both else "read_error"]
            section["n"] += 1
            section["correct"] += int(hit)
            own = compose(pred["base"], pred["full"], axis)
            if own is not None:
                own_hit = changed == (own, own)
                comp["n"] += 1
                comp["expected"] += int(own_hit)
                comp["true"] += int(hit)
                comp["both"] += int(own_hit and hit)
        result[kind] = {"pair_gaps": gaps}
        if kind != "placebo":
            result[kind].update(compose=comp, condition=conditions)
    erasure = {}
    for a in (0, 1):
        tally = {}
        bit = 2 >> a
        for k in ("base", "erase"):
            cases = [
                (r["state"], decode(r["pred"][k]))
                for r in rows
                if r["kind"] == "same" and r["axis"] == a
            ]
            if len(cases) != 16:
                raise ValueError("expected exactly sixteen distinct originals")
            tally[k] = {
                "both": sum(pair == (s, s) for s, pair in cases),
                "target": sum(
                    all((v ^ s) & bit == 0 for v in pair) for s, pair in cases
                ),
                "other": sum(
                    all((v ^ s) & (3 ^ bit) == 0 for v in pair) for s, pair in cases
                ),
            }
        erasure["precision" if a == 0 else "rounding"] = tally
    result.update(incompatible=dict(incompatible), erasure=erasure)
    return result


if __name__ == "__main__":
    trials = [json.loads(Path(p).read_bytes()) for p in sys.argv[1:]]
    assert [t["tag"] for t in trials] == ["06", "17"]
    data = {
        t["tag"]: {k: diagnostic(v["rows"]) for k, v in t["panels"].items()}
        for t in trials
    }
    print(json.dumps(data, sort_keys=True, separators=(",", ":")))
