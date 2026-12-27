"""BRONZEWING. Fresh replication of the frozen FALCONET interventions."""

import json

import rtm_repair_memodaydory_falconet as f
import torch

SEEDS = range(4401901, 4401925)


def shifts(arms, metric):
    def measure(k):
        return arms[k]["contrast"]["all"][metric]

    first = measure("sum") - measure("raw")
    second = measure("write") - measure("sum")
    assert first + second == measure("write") - measure("raw")
    return {"first_and_policy": first, "last_readout": second, "both": first + second}


def interval(values, draw):
    v = torch.tensor(values, dtype=torch.float64)
    reps = v[draw].mean(1)
    lo, hi = torch.quantile(reps, v.new_tensor([0.025, 0.975])).tolist()
    return {
        "mean": float(v.mean()),
        "low": lo,
        "high": hi,
        "positive": int((v > 0).sum()),
        "zero": int((v == 0).sum()),
        "negative": int((v < 0).sum()),
    }


def summarize(trials, indices):
    rows = f.b.combine(trials)
    for method, row in rows.items():
        row["prior_gap"] = max(t[method]["prior_gap"] for t in trials)
        margins = []
        for k, arm in row["arms"].items():
            z = arm["contrast"]["all"]
            gap = z["fixed"] - z["lost"]
            arm["worst_leave_one_out"] = gap - arm["best_delta"]
            if k != "write":
                margins.extend([gap, arm["worst_leave_one_out"]])
        row["gate"] = min(margins) > 0
    points = [f.outcome(t) for t in trials]
    bands = {
        key: interval([z[key] for z in points], indices)
        for key in (
            "net_vs_free",
            "net_vs_stop",
            "net_vs_unpooled_stop",
            "net_vs_shared",
            "net_vs_raw",
            "cost_saved",
        )
    }
    counts = {
        name: shifts(rows["symmetric"]["arms"], name)
        for name in ("before", "price", "net")
    }
    assert counts["price"]["last_readout"] == 0
    return {
        "methods": rows,
        "contrasts": f.outcome(rows),
        "by_wiring": points,
        "paired": bands,
        "changes": counts,
        "majority": all(
            bands[k]["positive"] > len(trials) // 2
            for k in ("net_vs_free", "net_vs_stop", "net_vs_unpooled_stop")
        ),
    }


def study():
    rng = torch.Generator().manual_seed(4401999)
    draws = torch.randint(len(SEEDS), (10000, len(SEEDS)), generator=rng)
    result = {
        str(noise): summarize([f.trial(s, noise) for s in SEEDS], draws)
        for noise in (0, 0.25)
    }
    return {
        "summary": result,
        "seeds": list(SEEDS),
        "policy_replicated": all(
            t["contrasts"]["policy_pass"] for t in result.values()
        ),
        "paired_resamples": len(draws),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
