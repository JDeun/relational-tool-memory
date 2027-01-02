"""SADDLEBACK. A fresh paired replication of GERYGONE across 20 wirings."""

import json
import random

import rtm_repair_memodaydory_gerygone as t
import torch

SEEDS = range(5101701, 5101721)
BOOTSTRAP_SEED = 5101799
REPLICATES = 10000


def draws(n, repeats, seed):
    rng = random.Random(seed)
    return [tuple(rng.randrange(n) for _ in range(n)) for _ in range(repeats)]


def paired(rows, arm, samples):
    """Differences in hits per wiring, keeping every tool and its pair together."""
    delta = [row["write_gate"][0] - row[arm][0] for row in rows]
    n = len(delta)
    totals = sorted(sum(delta[i] for i in indices) for indices in samples)
    # Nearest-rank empirical percentiles. Divide after sorting integer totals.
    lo, hi = ((len(totals) * p + 39) // 40 - 1 for p in (1, 39))
    return {
        "deltas": delta,
        "positive": sum(d > 0 for d in delta),
        "tie": delta.count(0),
        "negative": sum(d < 0 for d in delta),
        "total": sum(delta),
        "mean": sum(delta) / n,
        "interval95": [totals[lo] / n, totals[hi] / n],
    }


def study():
    result = t.study(SEEDS)
    # Reuse exactly the same wiring indices for all arms at every angle.
    # Intervals stay separate across angles, never pooling repeated wirings.
    samples = draws(len(SEEDS), REPLICATES, BOOTSTRAP_SEED)
    result["bootstrap"] = {
        "seed": BOOTSTRAP_SEED,
        "replicates": REPLICATES,
        "unit": "wiring",
        "contrast": "write_gate minus arm, hits per wiring",
        "percentiles": "nearest ranks 250 and 9750",
    }
    for block in result["summary"].values():
        rows = block["by_wiring"]
        assert len(rows) == len(SEEDS)
        block["paired"] = {}
        for arm, stats in block["arms"].items():
            contrast = stats["contrast"]["all"]
            stats["selection_rate"] = stats["selected"] / contrast["n"]
            diff = paired(rows, arm, samples)
            assert diff["total"] == contrast["fixed"] - contrast["lost"]
            assert sum(row[arm][1] for row in rows) == stats["selected"]
            block["paired"][arm] = diff
    result["replicates_at_both_angles"] = all(
        table["paired"]["raw"]["total"] > 0 and table["paired"]["four"]["total"] < 0
        for table in (result["summary"]["30"], result["summary"]["60"])
    )
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
