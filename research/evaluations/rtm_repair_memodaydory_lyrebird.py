"""LYREBIRD: locked BROLGA replication on fresh tools, axes and weights."""

import json

import rtm_repair_memodaydory_brolga as b
import torch

SEEDS = range(4401301, 4401317)


def net(row):
    return row["fixed"] - row["lost"]


def summarize(s):
    arms = s["arms"]
    differences = {
        "vs_pooled": net(arms["pooled"]["contrast"]["all"]),
        "pairs_vs_pooled": arms["write"]["pairs"] - arms["pooled"]["pairs"],
        "vs_raw": net(arms["raw"]["contrast"]["all"]),
        "vs_blind": net(arms["blind"]["contrast"]["all"]),
        "vs_output": net(arms["output"]["contrast"]["all"]),
        "vs_expanded": net(arms["expanded"]["contrast"]["all"]),
    }
    for kind, table in s["repairs"].items():
        for which in ("true", "true_locked", "true_raw"):
            for key in ("all", "conflict", "simple_conflict", "product_conflict"):
                differences[f"{kind}_{which}_{key}"] = net(
                    table["comparisons"][which][key]
                )
    return differences


def signs(values):
    return {
        "positive": sum(v > 0 for v in values),
        "tie": values.count(0),
        "negative": sum(v < 0 for v in values),
        "net": sum(values),
    }


def study():
    out = b.study(SEEDS)
    trials = out.pop("trials")
    out["across_wirings"] = {}
    for mode, summary in out["summary"].items():
        deltas = [summarize(t[mode]) for t in trials]
        counts = {k: signs([r[k] for r in deltas]) for k in deltas[0]}
        assert summarize(summary) == {k: v["net"] for k, v in counts.items()}
        out["across_wirings"][mode] = {"counts": counts, "deltas": deltas}
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
