"""R2588–2590. Training-only benchmarks for a uniform increase in trust."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_direction as direction
import torch

run = direction.run
fit = run.residual
PATH = fit.PATH.with_name("rtm-autoresearch-2590-uniform.json")


def constants(a, c, d, residual, w):
    assert np.isfinite(a).all() and np.isfinite(c).all()
    assert a.min() >= 0 and a.max() <= 1 and c.min() >= 0 and c.max() <= 1
    slack = 1 - a
    delta = slack * d
    mass = w * d**2
    assert (w >= 0).all() and mass.sum() > 0
    extra = np.maximum(0, c - a)
    cap = float((mass * slack).sum())
    lift = float((mass * extra).sum())
    match = lift / cap if cap > 0 else 0.0
    assert 0 <= match <= 1 + 1e-13
    match = min(1.0, match)
    np.testing.assert_allclose(match * cap, lift, atol=1e-13, rtol=0)
    err = residual + delta
    den = float((w * delta**2).sum())
    num = float((w * delta * err).sum())
    best = float(np.clip(num / den, 0, 1)) if den else 0.0
    for t in [0.0, 1.0, match, best / 2, (1 + best) / 2]:
        assert (w * (err - best * delta) ** 2).sum() <= (
            w * (err - t * delta) ** 2
        ).sum() + 1e-10
    return {
        "match": match,
        "best": best,
        "numerator": num,
        "denominator": den,
        "capacity": cap,
        "increment": lift,
        "weightedLift": lift / float(mass.sum()),
    }


def fit_constants(batch):
    x, v, d, residual = fit.prepare(batch)
    coef, heads = fit.load(direction.LOCK)
    row = heads["internal"]
    a = np.clip(1 + run.fold(x, v["direct"], coef), 0.0, 1.0)
    c = np.clip(
        a
        + run.fold(x, v["direct"], row["folded"])
        + run.fold(x, v["internal"], row["theta"]),
        0.0,
        1.0,
    )
    out = constants(a, c, d, residual, fit.train.W[None, :, None, None] / 4)
    return {
        "run": 2590,
        "source": direction.LOCK,
        "input": fit.train.old.SOURCE,
        "constants": out,
    }


def load(lock):
    assert fit.model.sha(PATH) == lock
    doc = json.loads(PATH.read_text())
    assert (
        doc["run"] == 2590
        and doc["source"] == direction.LOCK
        and doc["input"] == fit.train.old.SOURCE
    )
    out = doc["constants"]
    assert 0 <= out["best"] <= 1 and 0 <= out["match"] <= 1
    assert abs(out["match"] * out["capacity"] - out["increment"]) < 1e-12
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = fit_constants(fit.train.paths())
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
