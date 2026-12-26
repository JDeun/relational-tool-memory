"""Post-hoc measure of trust suppression across five matched runs."""

import json

import numpy as np
import rtm_carry_online_budget_downside as experiment

data = experiment.data


def report():
    d, docs = experiment.base.validate()
    w = d["weight"][5:, :, 0]
    first, last = docs
    b = w[tuple(last["positions"])]
    scores = {}
    for policy, path in (
        ("cause", experiment.study.output),
        ("downside", experiment.output),
    ):
        rows = []
        for seed in experiment.SEEDS:
            with np.load(path(seed)) as f:
                assert tuple(f["inputs"]) == experiment.base.SOURCES
                items = []
                for kind in ("internal", "direct", "mlp"):
                    alpha = 1 / (
                        1 + 0.25 * np.exp(-2 * f["initial_" + kind][first["index"]])
                    )
                    after = 1 / (
                        1 + 0.25 * np.exp(-2 * f["refresh_" + kind][last["index"]])
                    )
                    items.append(
                        [
                            np.average(alpha, weights=w),
                            np.average(after, weights=b),
                            np.average(alpha < 0.01, weights=w),
                        ]
                    )
                rows.append(items)
        scores[policy] = {"trials": rows, "mean": np.mean(rows, axis=0).tolist()}
    return {
        "run": 3392,
        "seeds": experiment.SEEDS,
        "methods": ["internal", "direct", "mlp"],
        "metrics": ["initial", "refresh", "initialBelowOnePercent"],
        "weights": scores,
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
