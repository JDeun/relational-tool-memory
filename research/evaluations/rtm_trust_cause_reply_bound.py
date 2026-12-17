"""R1701. Sharp per-request limits on discounting and cause odds changes."""

import numpy as np
import rtm_trust_cause_reply_evidence_score as study
import torch

trial, seal = study.trial, study.seal


def maximum(a, b):
    """Maximize a*x**2+b*x on the closed unit interval."""
    vertex = np.divide(-b, 2 * a, out=np.zeros_like(a), where=a < 0).clip(0, 1)
    inside = vertex * (a * vertex + b)
    return np.maximum(np.maximum(0, a + b), inside)


def paired(y, off, p, q):
    e = off - y
    i = p - off
    d = q - off
    return maximum(d * d - i * i, 2 * e * (d - i))


def endpoints(off):
    a, c, r = trial.last.factor(off)
    factors = study.study.transfer.factors
    cond = factors.ratio(off[..., 1], off.sum(-1))

    def forecast(q):
        return (factors.combine(a, q, r) * cond).sum(-1)

    odds = np.exp(np.array([-1.6, 1.6])[:, None])
    weights = c * odds
    bound = weights / (weights + (1 - c))
    # A conditional tool probability is undefined for a zero-mass cause.
    # Keep those rows fixed, even in the free-cause comparison.
    support = (off[:, 1:3].sum(-1) > 0).all(-1)
    return np.stack(
        [
            forecast(v)
            for v in (*bound, np.where(support, 0.0, c), np.where(support, 1.0, c))
        ]
    )


def report():
    assert seal.sha(study.fit.PATH) == study.fractions.LOCK
    assert seal.sha(study.fractions.PATH) == trial.LOCK
    with (
        np.load(study.fit.PATH, allow_pickle=False) as f,
        np.load(study.fractions.PATH, allow_pickle=False) as g,
    ):
        assert tuple(g["names"]) == study.fractions.NAMES
        undo = g["tool"][0]
        limits = endpoints(f["joint"][-1]).reshape(4, 8, 32, 64)
        archive = str(f["source"])
        assert archive == str(g["source"])
    panels = {}
    for name, key, sl, args, valid, p in study.panels():
        assert archive == key
        y = args[1][valid]
        assert y.size == 4096 and np.isin(y, [0, 1]).all()
        off = p["no_relation"][valid]
        v = p["internal"][valid]
        direct = p["direct"][valid]

        def loss(forecast, y=y):
            return (forecast - y) ** 2

        def best(left, right):
            return np.minimum(loss(left), loss(right))

        # Both probabilities are in [0,1]. For a binary target an
        # endpoint minimizes loss on the segment between them.
        base = loss(off)
        oracle = best(off, v)
        np.testing.assert_allclose(
            paired(y, off, v, off), base - oracle, atol=1e-12, rtol=0
        )
        lo, hi, lower, upper = limits[:, sl][:, valid]
        for a, b in ((lo, hi), (lower, upper)):
            assert (np.minimum(a, b) <= v + 1e-10).all() and (
                np.maximum(a, b) >= v - 1e-10
            ).all()
        gap = paired(y, off, v, direct)
        assert (gap >= np.maximum(0, loss(direct) - loss(v)) - 1e-12).all()
        bounds = {
            "vsOff": base - oracle,
            "vsSameWeight": gap,
            "vsFixedDirect": loss(direct) - oracle,
            "discount": base - best(off, undo[sl][valid]),
            "boundedOdds": base - best(lo, hi),
            "freeCause": base - best(lower, upper),
        }
        assert (bounds["freeCause"] >= bounds["boundedOdds"] - 1e-12).all()
        assert (bounds["boundedOdds"] >= bounds["vsOff"] - 1e-12).all()
        panels[name] = {k: float(x.mean()) for k, x in bounds.items()} | {
            "n": int(y.size)
        }
    return {
        "run": 1701,
        "newTargets": 0,
        "archive": archive,
        "reader": study.fractions.LOCK,
        "fractions": trial.LOCK,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    seal.b.decoder.print_report(report())
