"""Finite prior grid for worst-environment shortfall at a fixed query budget."""

import json
from itertools import product

import rtm_repair_memodaydory_woodowl as w


def study(n=6):
    ideal = [w.risk(w.PRIORS[k], n)[2 * i] for i, k in enumerate(w.KEYS)]

    def stats(prior):
        values = w.risk(prior, n)
        gaps = [a - b for a, b in zip(ideal, values[::2], strict=True)]
        return {
            "prior": prior,
            "mean": sum(values[::2]) / 4,
            "pair": sum(values[1::2]) / 4,
            "worst": max(gaps),
            "all": values,
        }

    rows = [stats(p) for p in product(range(1, 6), repeat=4) if sum(p) == 8]
    best = min(rows, key=lambda t: (t["worst"], -t["mean"], t["prior"]))
    avg = min(rows, key=lambda t: (-t["mean"], t["prior"]))
    base = stats(w.MIX)
    assert len(rows) == 35 and base["mean"] == avg["mean"]
    return {"n": n, "best": best, "average": avg, "uniform": base, "rows": rows}


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
