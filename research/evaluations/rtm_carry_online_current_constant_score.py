"""R2138. Contrast the query reader with constants without inferring from swaps."""

import json
import sys

import numpy as np
import rtm_carry_online_current_constant as run
import torch

previous = run.previous


def report(lock):
    assert run.model.sha(run.PATH) == lock
    doc = run.prepare()
    with np.load(run.PATH) as f:
        assert set(doc) == set(f.files)
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    risk, masks = previous.risks(doc["forecast"])
    draws = previous.score.prior.prev.paired.draws()
    rows = {
        run.NAMES[i]: previous.contrast(risk[i] - risk[0], draws, masks) for i in (1, 2)
    }
    diff = risk[3] - risk[0]
    swap = {k: float(diff[v].mean()) for k, v in masks.items()}
    stats = {
        k: dict(
            zip(
                ("mean", "negative", "saturated", "influential"),
                v.tolist(),
                strict=True,
            )
        )
        for k, v in zip(run.trial.FIT, doc["stats"], strict=True)
    }
    gates = {
        "positive": all(
            row[k]["bounds"][0] > 0
            for row in rows.values()
            for k in ("all", "recovered")
        ),
        "protect": all(rows["up"][k]["mean"] >= 0 for k in ("change", "fault")),
    }
    return {
        "run": 2138,
        "source": lock,
        "stats": stats,
        "fitted": float(doc["best"]),
        "draws": len(draws),
        "brier": dict(zip(run.NAMES, risk.mean((1, 2, 3)).tolist(), strict=True)),
        "primary": rows,
        "swap": swap,
        "gates": gates,
        "pass": all(gates.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
