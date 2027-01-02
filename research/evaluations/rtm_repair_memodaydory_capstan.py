"""CAPSTAN. Replicate GANTRY and DREDGE on new initializations without retuning."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import rtm_repair_memodaydory_dredge as d
import rtm_repair_memodaydory_gantry as g
import torch

SEEDS = range(1563101, 1563105)
KEYS = ("single", "individual", "pair")


def condition(row):
    result = {}
    for k in ("plainInternal", "internal"):
        stats = row[k]
        result[k] = {
            "distance": stats["distance"] / stats["n"],
            "changes": stats["raw"]["offTie"],
        }
    result["improved"] = all(
        result["internal"][k] < result["plainInternal"][k]
        for k in ("distance", "changes")
    )
    return result


def evaluate(result):
    stages = {}
    for seed, panels in result["bySeed"].items():
        aggregated = d.tr.combine([x["paths"] for x in panels.values()])
        joint = d.tr.combine([x["diagnostic"]["joint"] for x in panels.values()])

        def counts(path, stats=aggregated):
            p = stats[path]
            return {
                "single": p["single"]["both"]["hits"],
                "individual": p["balanced"]["both"]["hits"],
                "pair": p["balanced"]["both"]["pairs"],
            }

        plain, reg = counts("plainInternal"), counts("internal")
        stages[seed] = {
            "condition": condition(joint),
            "plain": plain,
            "regularized": reg,
            "delta": {k: reg[k] - plain[k] for k in KEYS},
        }
    effects = [a["delta"] for a in stages.values()]
    improved = all(a["condition"]["improved"] for a in stages.values())
    if improved != result["improvedEverySeed"]:
        raise ArithmeticError("Independent tally mismatch")
    return {
        "seeds": stages,
        "consistencyReplicated": improved,
        "accuracyWins": {k: sum(row[k] > 0 for row in effects) for k in KEYS},
        "allThree": sum(min(row.values()) > 0 for row in effects),
    }


def trial(path):
    if {int(k) for k in json.loads(Path(path).read_text())} != set(SEEDS):
        raise ValueError("Unexpected parameter keys")
    with patch.object(g, "SEEDS", SEEDS):
        result = d.report(path)
    result["replication"] = evaluate(result)
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1:] == ["train"]:
        out = {seed: g.trial(seed) for seed in SEEDS}
    elif len(sys.argv) == 3 and sys.argv[1] == "verify":
        out = trial(sys.argv[2])
    else:
        raise ValueError("Expected train or verify FILE")
    print(json.dumps(out, sort_keys=True, allow_nan=False))
