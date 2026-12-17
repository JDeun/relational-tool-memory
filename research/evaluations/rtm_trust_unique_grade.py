"""R1381–96. Stratify two independent collection domains per parser family."""

import numpy as np

PRIMARY = "interaction"


def draws():
    picks = np.random.default_rng(138101).integers(2, size=(50000, 4, 2)).sum(2)
    counts = np.hstack([2 - picks, picks]) / 8
    assert np.all(counts[:, :4] + counts[:, 4:] == 0.25)
    return counts


def compare(diff, counts):
    assert diff.shape == (8, 16, 64) and np.isfinite(diff).all()
    means = diff.mean((1, 2))
    families = means.reshape(2, 4).mean(0)
    return {
        "gain": float(means.mean()),
        "byCohort": means.tolist(),
        "families": families.tolist(),
        "leaveOut": ((families.sum() - families) / 3).tolist(),
        "bounds": np.quantile(counts @ means, [0.025, 0.975]).tolist(),
    }


def grade(y, linked, phase, arms, counts):
    assert np.isin(y, [0, 1]).all() and y.shape == phase.shape == (8, 16, 64)
    assert set(np.unique(phase)) == set(range(5)) and (phase[:, 8:] == 0).all()
    assert linked.dtype == bool and linked.shape == (8, 16)
    assert (linked.reshape(8, 4, 4).sum(2) == 2).all()
    assert len(arms) == 35 and all(
        p.shape == y.shape and p.min() >= 0 and p.max() <= 1 for p in arms.values()
    )
    np.testing.assert_allclose(arms["off"], arms["posterior"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(arms["withdrawn"], arms["ignore"], rtol=0, atol=1e-6)
    costs = {k: (p - y) ** 2 for k, p in arms.items()}
    baseline = costs["posterior"]
    known = np.where(linked[..., None], costs["force"], costs["ignore"])
    main = costs[PRIMARY]
    vs = {k: compare(v - main, counts) for k, v in costs.items() if k != PRIMARY}
    aux = {k: compare(costs[k] - baseline, counts) for k in ("force", "ignore", "half")}

    def details(v):
        delta = baseline - v
        return {
            "stages": [float(delta[phase == i].mean()) for i in range(5)],
            "correct": float(delta[linked].mean()),
            "wrong": float(delta[~linked].mean()),
            "lossVsKnown": [float((v - known)[m].mean()) for m in (linked, ~linked)],
            "early": float(v[..., :8].mean()),
            "later": float(v[..., 8:].mean()),
        }

    info = {k: details(v) for k, v in costs.items()}
    m = info[PRIMARY]
    guard = (
        min(m["correct"], m["wrong"], *m["stages"][3:]) >= 0
        and max(m["lossVsKnown"]) <= 0.0005
    )
    passed = guard and all(
        z["gain"] >= 0.0005 and z["bounds"][0] > 0 and min(z["families"]) > 0
        for z in vs.values()
    )
    return {
        "pass": passed,
        "guard": guard,
        "vs": vs,
        "posterior": aux,
        "details": info,
        "brier": {k: float(v.mean()) for k, v in (costs | {"known": known}).items()},
        "posteriorPass": all(
            z["gain"] > 0 and z["bounds"][0] > 0 for z in aux.values()
        ),
    }
