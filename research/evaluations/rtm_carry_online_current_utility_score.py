"""R2154. Evaluate delay-aware stopping at identical observation and readout budgets."""

import json
import sys

import numpy as np
import rtm_carry_online_current_utility_audit as audit
import torch

run = audit.run
review = run.data.review
model = run.model


def load(lock):
    assert model.sha(audit.PATH) == lock
    with np.load(audit.PATH) as f:
        assert model.sha(run.PATH) == str(f["source"])
        with np.load(run.PATH) as g:
            data = run.prepare(str(g["source"]))
            assert set(data) == set(g.files)
            for k, v in data.items():
                np.testing.assert_array_equal(g[k], v)
        np.testing.assert_array_equal(f["changed"], data["arrived"] < 64)
        assert f["maxError"].max() <= 1e-9
        return data, int(f["counts"].sum()), float(f["maxError"].max())


def gates(primary, changed):
    return {
        "changed": changed >= 0.01,
        "positive": min(r["net"]["bounds"][0] for r in primary.values()) > 0,
        "protected": min(primary["none"][k]["mean"] for k in ("change", "fault")) >= 0,
    }


def report(lock):
    data, n, error = load(lock)
    raw, masks = review.previous.risks(data["forecast"][0])
    paid = review.paid(raw[None], data["start"])[0]
    draws = review.paired.draws()
    stats = review.frequencies(data, run.NAMES)
    primary = {}
    for i, k in enumerate(run.NAMES[1:], 1):
        row = review.previous.contrast(raw[i] - raw[0], draws, masks)
        row["net"] = review.paired.estimate(paid[i] - paid[0], draws, masks["all"])
        primary[k] = row
    changed = 1 - stats["relationOff"]["agreement"]
    checks = gates(primary, changed)
    return {
        "run": 2154,
        "source": lock,
        "decisions": str(data["source"]),
        "names": list(run.NAMES),
        "validation": error,
        "uniqueReplays": n,
        "price": review.PRICE,
        "draws": len(draws),
        "brier": raw.mean((1, 2, 3)).tolist(),
        "costAdjusted": paid.mean((1, 2, 3)).tolist(),
        "primary": primary,
        "gates": checks,
        "pass": all(checks.values()),
        "frequencies": stats,
        "changed": changed,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
