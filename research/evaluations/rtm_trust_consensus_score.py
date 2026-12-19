"""R996. Score consensus and bound arbitrary partial acceptance per request."""

import numpy as np
import rtm_trust_consensus as task
import torch

DIGEST = "fab71d093f14fb322d369f937f091b417565689bea295b795997e37f5c3b7176"


def report():
    doc = task.b.fresh.read(task.PATH)
    assert task.trial.digest(doc) == DIGEST == task.trial.digest(task.build())
    direct = task.task.direct
    _, x, t, y, phase, novel = direct.load()
    preds = {k: np.asarray(v) for k, v in doc["predictions"].items()}
    p = preds["removed"]
    np.testing.assert_array_equal(x[..., 1].sum(-1), p)
    assert np.isin(y, [0, 1]).all()
    losses = {key: (v - y) ** 2 for key, v in preds.items()}
    results = {}
    for name, f in preds.items():
        np.testing.assert_array_equal(f[~t], p[~t])
        if name in ("removed", "excluded", "half", "rule", "fault", "either"):
            continue
        delta = losses["removed"] - losses[name]
        upper = np.maximum(0, delta)
        extra = {k: v.mean((1, 2)) for k, v in losses.items() if k != name}
        row = direct.compare(f, p, y, t, phase, novel, extra)
        changed = abs(f - p) > 1e-12
        results[name] = row | {
            "oracleUpper": upper.mean((1, 2)).tolist(),
            "changes": changed.sum((1, 2)).tolist(),
            "helped": (changed & (delta > 0)).sum((1, 2)).tolist(),
            "magnitude": np.abs(f - p).mean((1, 2)).tolist(),
        }
    return {
        "run": 996,
        "heldTargets": y.size,
        "newTargets": 0,
        "predictions": DIGEST,
        "results": results,
        "pass": results["residual"]["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    task.b.decoder.print_report(report())
