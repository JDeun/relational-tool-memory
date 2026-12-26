"""R2204–2205. Paired development comparison of recovery-dependent controls."""

import json
import sys

import numpy as np
import rtm_carry_online_current_recovery_gate as gate
import rtm_carry_online_current_scalar_score as previous
import torch

SCALAR = "3f2f8c47c3feef10948a72163c59d1d0c16f2e36e1105fa46c92dfb19e3a442d"
prior = previous.prior
review = previous.review


def decision(rows):
    return {
        "overall": rows["relationOff"]["all"]["bounds"][0] > 0,
        "return": rows["relationOff"]["returnedRule"]["bounds"][0] > 0,
        "scalar": rows["scalar"]["all"]["bounds"][0] >= -0.00002,
        "protected": all(rows["none"][k]["mean"] >= 0 for k in prior.previous.PROTECT),
    }


def report(lock):
    assert gate.scalar.model.sha(gate.PATH) == lock
    assert gate.scalar.model.sha(gate.scalar.PATH) == SCALAR
    result = gate.prepare()
    with np.load(gate.PATH) as f, np.load(gate.scalar.PATH) as g:
        assert set(f.files) == set(result) and str(g["source"]) == gate.scalar.LOCK
        for k, v in result.items():
            np.testing.assert_array_equal(f[k], v)
        scalar = g["forecast"]
    source, p, _, _ = prior.validate(previous.FORECAST)
    assert source == gate.scalar.LOCK
    names = (*prior.NAMES, "scalar", *gate.NAMES)
    raw, masks = review.previous.risks(
        np.concatenate([p, scalar[None], result["forecast"]])
    )
    draws = review.paired.draws()
    rows = {}
    for candidate in gate.NAMES:
        risk = raw[names.index(candidate)]
        contrasts = {}
        for name in ("relationOff", "internal", "scalar", "none"):
            delta = raw[names.index(name)] - risk
            phases = (
                prior.previous.PROTECT if name == "none" else ("all", "returnedRule")
            )
            contrasts[name] = {
                k: review.paired.estimate(delta, draws, masks[k]) for k in phases
            }
        rows[candidate] = {
            "brier": float(risk.mean()),
            "gain": contrasts,
            "gates": decision(contrasts),
        }
    return {
        "run": 2205,
        "source": lock,
        "scalar": SCALAR,
        "reference": previous.FORECAST,
        "draws": len(draws),
        "rows": rows,
        "pass": all(rows["soft"]["gates"].values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
