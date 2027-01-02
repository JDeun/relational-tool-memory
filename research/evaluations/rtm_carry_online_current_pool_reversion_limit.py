"""R2797–2800. Hindsight lower bounds on fixed-schedule Brier risk. Development only."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_reversion_score as study
import torch

fit = study.fit
review = study.score.trial.review.previous
W = fit.train.W
NAMES = ("returnOnly", "both", "withIgnore")


def projections(y, f, g, a, b):
    # The image of [0,1]^2 under f + u*g + v*a is a closed interval.
    lo = hi = f
    for name, step in zip(NAMES, (g, a, None), strict=True):
        if step is None:
            lo, hi = np.minimum(lo, b), np.maximum(hi, b)
        else:
            lo, hi = lo + np.minimum(step, 0), hi + np.maximum(step, 0)
        best = np.clip(y, lo, hi)
        assert np.all(lo <= best) and np.all(best <= hi)
        assert lo.min() >= -1e-11 and hi.max() <= 1 + 1e-11
        yield name, best, hi - lo


def collapse(x):
    return np.einsum("hpt,p->ht", x, W).reshape(3, 128, 64)


def evaluate(y, controls, d, ref):
    f, b = controls["full"], controls["none"]
    g, a = d["return"] - f, d["onset"] - f
    np.testing.assert_allclose(f + g + a, d["separate"], atol=1e-13, rtol=0)
    preds = {k: controls[k] for k in ("full", "none", "internal")}
    widths = {}
    prior = (f - y) ** 2
    for k, p, w in projections(y, f, g, a, b):
        loss = (p - y) ** 2
        assert (loss <= prior + 1e-13).all()
        if k == "returnOnly":
            assert ((p - y) ** 2 <= (controls["internal"] - y) ** 2 + 1e-13).all()
            assert (abs(controls["internal"] - f) <= w + 1e-13).all()
        prior = loss
        preds[k] = p
        widths[k] = collapse(w)
    assert (prior <= (b - y) ** 2 + 1e-13).all()
    losses, masks = review.risks(np.stack(list(preds.values())))
    risk = dict(zip(preds, losses, strict=True))
    for k, v in preds.items():
        np.testing.assert_allclose(collapse((v - y) ** 2), risk[k], atol=1e-13, rtol=0)
        if k not in NAMES:
            assert abs(risk[k].mean() - ref["brier"][k]) < 1e-13
    results = {}
    for phase in ("all", *study.score.PROTECT):
        mask = masks[phase]

        def average(x, mask=mask):
            return float(x[mask].mean())

        results[phase] = {
            "count": int(mask.sum()),
            "brier": {k: average(v) for k, v in risk.items()},
            "bounds": {
                k: {
                    "width": average(widths[k]),
                    "gain": {
                        c: average(risk[c] - risk[k])
                        for c in ("full", "none", "internal")
                    },
                    "missesProtection": average(risk[k] - risk["none"]) > 1e-13,
                }
                for k in NAMES
            },
        }
    return results


def report(replay, lock):
    ref = study.policy.reference("2796-reversion", lock)
    weights = study.verify(ref["train"])
    raw, pooled = fit.paths.load("dev", fit.DEV)
    ctx = study.policy.old.score.test.prepare(replay)
    early = ctx[4]["internal"]
    y = review.score.prior.prev.source.direct.load()[3].reshape(384, 1, 64)
    assert np.isfinite(y).all() and y.min() >= 0 and y.max() <= 1
    out = {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        controls, _ = study.predictions(replay, ctx, stop, raw, pooled, weights)
        idx = (*np.indices(stop.shape), stop)
        d, _ = fit.paths.replace(
            controls["none"], controls["full"], raw[idx], pooled[idx]
        )
        out[name] = evaluate(y, controls, d, ref["profiles"][name])
    return {"run": 2800, "source": lock, "oracleOnly": True, "profiles": out}


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(study.score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
