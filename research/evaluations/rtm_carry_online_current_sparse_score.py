"""R2131. Paired accuracy and model-read budgets for the sparse replay."""

import json
import sys

import numpy as np
import rtm_carry_online_current_sparse as sparse
import torch

previous = sparse.prefix.previous
model = sparse.model


def gates(e):
    d = e["full_internal"]["recovered"]
    return {
        "noninferior": d["mean"] >= -0.0001 and d["bounds"][0] >= -0.0001,
        "timing": e["immediate_internal"]["recovered"]["bounds"][0] > 0,
        "mlp": e["trigger_mlp"]["recovered"]["bounds"][0] > 0,
        "discard": min(e["retain_internal"][k]["mean"] for k in ("change", "fault"))
        >= 0,
    }


def report(lock):
    assert model.sha(sparse.PATH) == lock
    with np.load(sparse.PATH) as f:
        doc = sparse.prepare(str(f["source"]))
        assert set(doc) == set(f.files)
        for k, v in doc.items():
            np.testing.assert_array_equal(v, f[k])
    risk, masks = previous.risks(doc["forecast"])
    draws = previous.score.prior.prev.paired.draws()
    primary = {
        k: previous.contrast(v - risk[0], draws, masks)
        for k, v in zip(sparse.NAMES[1:], risk[1:], strict=True)
    }
    checks = gates(primary)
    budget = {}
    for k, r, u in zip(sparse.POLICIES, doc["reads"], doc["unserved"], strict=True):
        w = model.inputs.old.data.WEIGHT
        budget[k] = {
            "max": int(r.max()),
            "min": int(r.min()),
            "mean": float((r @ w).mean()),
            "unserved": float((u @ w).mean()),
        }
    return {
        "run": 2131,
        "source": lock,
        "current": str(doc["source"]),
        "threshold": float(doc["cut"]),
        "budget": budget,
        "primary": primary,
        "gates": checks,
        "pass": all(checks.values()),
        "draws": len(draws),
        "brier": dict(zip(sparse.NAMES, risk.mean((1, 2, 3)).tolist(), strict=True)),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
