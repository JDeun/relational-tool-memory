"""One-call Bayes upper bounds for finite, uniformly weighted configuration worlds.

Each metric has its own optimal decoder. A tie may therefore be resolved
differently for the two marginal decisions and for the joint decision.
World IDs and configuration numbers never enter the observation classes.
"""

import json
from collections import Counter, defaultdict
from itertools import groupby, product
from operator import itemgetter

METRICS = ("first", "second", "both")
OLD = (0, 0, 0, 0)
RECENT = (3, 12, 15, 7)


def _mode_size(values):
    return max(sum(1 for _ in run) for _, run in groupby(sorted(values)))


def _by_runs(rows):
    """Second computation by sorting and summing longest runs, without counts."""
    total = [0, 0, 0]
    for _, group in groupby(sorted(rows), key=itemgetter(0)):
        pairs = [(a, b) for _, a, b in group]
        total[0] += _mode_size(a for a, _ in pairs)
        total[1] += _mode_size(b for _, b in pairs)
        total[2] += _mode_size(pairs)
    return total


def _bound(rows):
    """Sum over response classes of max over predicted output of class mass."""
    groups = defaultdict(lambda: (Counter(), Counter(), Counter()))
    for obs, a, b in rows:
        first, second, both = groups[obs]
        first[a] += 1
        second[b] += 1
        both[a, b] += 1
    counts = [sum(max(g[k].values()) for g in groups.values()) for k in range(3)]
    if counts != _by_runs(rows):
        raise ArithmeticError("histogram and sorted-run bounds disagree")
    return {"classes": len(groups), "max": dict(zip(METRICS, counts, strict=True))}


def _single(a, b, diagnostics):
    result = []
    for i, response in enumerate(diagnostics):
        record = _bound(list(zip(response, a, b, strict=True)))
        result.append(
            {
                **record,
                "index": i,
                "is_probe": i == len(diagnostics) - 1,
                "identifiable": record["classes"] == 16,
            }
        )
    return {
        "denominator": 16,
        "unique": {
            "first": len(set(a)),
            "second": len(set(b)),
            "both": len(set(zip(a, b, strict=True))),
        },
        "none": _bound([((), x, y) for x, y in zip(a, b, strict=True)])["max"],
        "diagnostics": result,
    }


def _four(a, b, probe, worlds):
    # Every mask retains its probability mass, even with coincident outputs.
    none = _bound([((), a[w[0]], b[w[1]]) for w in worlds])["max"]
    observations = []
    for i in range(4):
        score = _bound([(probe[w[i]], a[w[0]], b[w[1]]) for w in worlds])
        observations.append({"endpoint": i, **score})
    return {"denominator": len(worlds), "none": none, "probe": observations}


def report(table, strings, probe, left, right):
    if len(strings) != 5 or strings[-1] != probe:
        raise ValueError("expected four individual probes followed by the composite")

    def outputs(text):
        values = tuple(table(text))
        if len(values) != 16 or any(
            not isinstance(x, tuple) or any(not isinstance(t, str) for t in x)
            for x in values
        ):
            raise ValueError("expected 16 tuples of output tokens")
        return values

    a, b = outputs(left), outputs(right)
    diagnostics = [outputs(s) for s in strings]
    p = diagnostics[-1]
    independent = _four(a, b, p, tuple(product(range(16), repeat=4)))
    for i in (2, 3):
        if independent["probe"][i]["max"] != independent["none"]:
            raise ArithmeticError("independent auxiliary observation changed accuracy")
    independent["auxiliary_zero"] = True
    masks = [tuple(value & mask for value in RECENT) for mask in range(16)]
    return {
        "single": _single(a, b, diagnostics),
        "four": {
            "independent": independent,
            "whole": _four(a, b, p, [OLD, RECENT]),
            "bitwise": _four(a, b, p, masks),
        },
        "cross_check": True,
    }


if __name__ == "__main__":
    from rtm_revive_tool import LEFT, PROBE, RIGHT, strings, table

    print(
        json.dumps(report(table, strings, PROBE, LEFT, RIGHT), indent=2, sort_keys=True)
    )
