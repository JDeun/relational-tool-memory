"""R1890. Hindsight envelope with the per-cause outcome conditionals held fixed."""

import json
from itertools import product

import numpy as np
import rtm_carry_probe_aligned_score as run
import torch

LOCK = "fe9cf3b957bb3aea106ac6a9ed05145f744721e54b24d1f52b2dbb3e0aabe5be"
study = run.study


def interval(mass, free):
    opts = [(-0.8, 0.8) if k in free else (0.0,) for k in range(3)]
    w = np.exp(np.array(list(product(*opts))))
    den = mass.sum(-1) @ w.T
    assert (den > 0).all()
    p = (mass[..., 1] @ w.T) / den
    return p.min(-1), p.max(-1)


def report():
    predictions, later = run.load(LOCK)
    _, b, lag = study.held()
    np.testing.assert_array_equal(later, lag > 0)
    _, _, matched, y, phase, novel = run.score.prev.direct.load()
    masks = run.score.groups(later, matched, phase, novel)
    assert np.isin(y, [0, 1]).all()

    def risk(p):
        loss = (p - y[later]) ** 2
        return 0.9 * loss[0] + 0.1 * loss[1]

    def stats(delta):
        values = np.zeros_like(y, dtype=float)
        values[later] = delta
        return {
            "panels": (values.sum((1, 2)) / later.sum((1, 2))).tolist(),
            **{s: float(values[g].mean()) for s, g in masks.items()},
        }

    labels = ("normal", "change", "fault")
    domains = {"all": (0, 1, 2)}
    for i, name in enumerate(labels):
        domains["only_" + name] = (i,)
        domains["except_" + name] = tuple(k for k in range(3) if k != i)
    rows = {}
    for key, free in domains.items():
        lo, hi = interval(b.numpy(), free)
        if key == "all":
            outer = (lo, hi)
            for k in study.KINDS:
                for prefix in ("", "aligned_"):
                    p = predictions[prefix + k][:, later]
                    assert (lo <= p + 1e-11).all() and (p <= hi + 1e-11).all()
        assert (lo >= outer[0] - 1e-12).all() and (hi <= outer[1] + 1e-12).all()
        oracle = risk(np.where(y[later], hi, lo))
        rows[key] = {
            k: stats(risk(predictions[k][:, later]) - oracle)
            for k in (
                "update",
                "fixed",
                "aligned_direct",
                "aligned_internal",
                "internal",
                "keep",
            )
        }
    full = rows["all"]
    predicted = (
        all(min(full[k]["panels"]) >= 0.0005 for k in ("update", "fixed"))
        and min(full["update"][key] for key in ("change", "fault")) >= 0.0005
    )
    return {
        "run": 1890,
        "source": LOCK,
        "development": True,
        "hindsight": True,
        "newTargets": 0,
        "results": rows,
        "predictionMet": bool(predicted),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
