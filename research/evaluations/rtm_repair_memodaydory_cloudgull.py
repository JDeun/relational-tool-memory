"""Test the fixed paired policy without favorable environments."""

import json

import numpy as np
import rtm_repair_memodaydory_copperprinia as h

SEEDS = range(86501001, 86501041)


def test(rows, ix, group, ref="cycle_full"):
    def tab(k):
        hits = np.array([[s[i]["scores"][k][2] for i in group] for s in rows])
        req = np.array([sum(s[i]["stats"][k][0] for i in group) for s in rows])
        return hits.sum(1), req

    v, c = tab("decision_bound")
    w, r = tab(ref)
    d = (v - w) * 100.0 / (len(group) * 1024)
    lo = float(np.quantile(d[ix].mean(1), 0.05))
    hi = float(np.quantile(c[ix].sum(1) / r[ix].sum(1), 0.95))
    return {
        "lower": lo,
        "upper": hi,
        "passed": lo > -0.1 and hi < 0.5,
        "hits": [int(v.sum()), int(w.sum())],
        "cost": [int(c.sum()), int(r.sum())],
        "mean": float(d.mean()),
    }


def study(seeds=SEEDS):
    rows = [h.trial(seed) for seed in seeds]
    ix = np.random.default_rng(seeds[0] + 40000).integers(
        len(seeds), size=(20000, len(seeds))
    )
    tests = {str(j): test(rows, ix, [i for i in range(8) if i != j]) for j in range(8)}
    tests.update(
        all=test(rows, ix, range(8)),
        known=test(rows, ix, range(6)),
        flat=test(rows, ix, (2, 5)),
        entropy=test(rows, ix, range(8), "info_bound"),
    )
    return {"rows": rows, "tests": tests}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
