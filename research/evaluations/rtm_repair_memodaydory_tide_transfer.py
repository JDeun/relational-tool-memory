"""Descriptive, post-score audit of how a second intervention changed trust.

The event that an old rule happens to predict the target correctly is never
an input to a policy. This module reads completed public panels only.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def contrast(pair, u):
    if [r[:2] for r in pair] != [[u, 0], [u, 1]]:
        raise ValueError("Not an intervention pair")
    return pair[0][2] ^ pair[1][2]


def historical(row, u):
    p = contrast(row["old"][0], 0)
    prediction = p
    for i in range(row["n"]):
        if u & (1 << i):
            prediction ^= p ^ contrast(row["old"][i + 1], 1 << i)
    return prediction


def mismatch(row, pair):
    u = pair[0][0]
    return historical(row, u) != contrast(pair, u)


def ledger(row, outcome, first, second, held):
    old = historical(row, row["x"]) ^ row["anchor"][2]
    flip = mismatch(row, row["initial"])
    heuristic = old ^ flip
    return {
        "rows": 1,
        "oldRight": int(old == outcome),
        "firstSignalRight": int(heuristic == outcome),
        "beforeRight": int(first == outcome),
        "afterRight": int(second == outcome),
        "trusted": int(old == second),
        "preserved": int(old == outcome == second),
        "corrected": int(old != outcome == second),
        "damaged": int(old == outcome != second),
        "ignoredCorrectly": int(old != outcome == second and not held),
        "flippedRight": int(first != outcome == second),
        "flippedWrong": int(first == outcome != second),
        "deferred": int(held),
    }


def analyze(rows, observations, actions, forecasts, targets):
    n = len(rows)
    if len(actions) != 2 * n or not n:
        raise ValueError("Expected both languages")
    counts = defaultdict(Counter)
    for j, (row, calls, y) in enumerate(zip(rows, observations, targets, strict=True)):
        initial = mismatch(row, row["initial"])
        for i in (2 * j, 2 * j + 1):
            key = actions[i]
            pair = calls[key]
            if pair[0][0] != row["options"][int(key)]:
                raise ValueError("Wrong action")
            additional = mismatch(row, pair)
            change = ledger(
                row,
                y,
                int(forecasts["before"]["bits"][i]),
                int(forecasts["internal"]["bits"][i]),
                forecasts["internal"]["defer"][i] == "1",
            )
            for name in (
                "all",
                "conflict" if initial != additional else "consistent",
                "bothDisagree"
                if initial and additional
                else "bothAgree"
                if not initial and not additional
                else "firstOnly"
                if initial
                else "secondOnly",
            ):
                counts[name].update(change)
    for c in counts.values():
        assert c["corrected"] - c["damaged"] == c["afterRight"] - c["oldRight"]
        assert (
            c["flippedRight"] - c["flippedWrong"] == c["afterRight"] - c["beforeRight"]
        )
    return {k: dict(v) for k, v in counts.items()}


def public(root):
    def read(key):
        return json.loads((root / (key + ".json")).read_text())

    rows = read("history")["validation"]
    answers = read("probes")
    predictions = read("predictions")
    targets = read("targets")
    summary = read("summary")["seeds"]
    out = {}
    for seed, selected in read("choices").items():
        table = analyze(rows, answers, selected["internal"], predictions[seed], targets)
        if table["all"]["afterRight"] != summary[seed]["scores"]["internal"]["correct"]:
            raise ValueError("Disagrees with primary analysis")
        out[seed] = table
    return out


if __name__ == "__main__":
    print(json.dumps(public(Path(sys.argv[1])), sort_keys=True, indent=2))
