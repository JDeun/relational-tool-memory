"""R1324–31. Compare 32 locked policies on each timing distribution."""

import numpy as np
import rtm_age_panel_score as score
import rtm_trust_joint_sites as sites
import rtm_trust_windows_score as prior

PRIMARY = "q75_conflict"
REFERENCE = "active_eight"


def predictions(items, schedules, forecasts):
    fixed = {
        k: np.asarray([e["predictions"][k] for e in items])
        for k in items[0]["predictions"]
    }
    assert len(fixed) == 17 and all(
        e["predictions"].keys() == fixed.keys() for e in items
    )
    dynamic = {}
    for a in sites.ARMS:
        for g in ("eight", *sites.GATES):
            name = a + "_" + g
            docs, field, key = (
                (schedules, "arms", a) if g == "eight" else (forecasts, "paths", name)
            )
            z = np.asarray(
                [[r[field][key]["joint"] for r in doc["rows"]] for doc in docs]
            )
            assert z.shape == (len(items), 32, 64, 4, 2) and z.min() >= 0
            np.testing.assert_allclose(z.sum((-1, -2)), 1.0, atol=1e-10, rtol=0)
            dynamic[name] = z
    assert len(dynamic) == 15 and not dynamic.keys() & fixed.keys()
    for x in fixed.values():
        assert x.shape == (len(items), 32, 64) and 0 <= x.min() <= x.max() <= 1
    return fixed, dynamic


def grade(items, fixed, dynamic, y, phase, counts):
    assert len(items) == 4 and y.shape == phase.shape == (4, 32, 64)
    assert np.isin(y, [0, 1]).all() and np.isin(phase, range(5)).all()
    matched = np.asarray([e["matched"] for e in items], bool)
    assert (matched.reshape(4, 2, 16).sum(2) == 8).all()

    def take(x, valid=True):
        return np.asarray(x)[matched == valid].reshape(4, 2, 8, -1)

    change = take(phase)
    assert (change[:, 1] == 0).all() and (change[:, 0] > 0).any(-1).all()
    all_cases = np.ones_like(change, bool)
    novel = take([e["data"]["novel"] for e in items])[..., 0].astype(bool)
    assert novel.any() and not novel.all()
    costs = {k: (p - y) ** 2 for k, p in fixed.items()}
    causes = {}
    for k, z in dynamic.items():
        costs[k], causes[k] = prior.measures(z, y, phase)
    assert len(costs) == 32
    losses = {k: take(v) for k, v in costs.items()}
    vs = {
        k: score.compare(v - losses[PRIMARY], all_cases, counts)
        for k, v in losses.items()
        if k != PRIMARY
    }
    base = take(costs[REFERENCE] - costs[PRIMARY])
    masks = {k: change == i for i, k in enumerate(score.NAMES)}
    masks["stable"] = np.broadcast_to(
        np.arange(2)[None, :, None, None] == 1, change.shape
    )
    masks["novel"] = np.broadcast_to(novel[..., None], change.shape)
    diag = {k: score.compare(base, m, counts) for k, m in masks.items()}
    diag["mismatch"] = score.compare(
        take(costs[REFERENCE] - costs[PRIMARY], False), all_cases, counts
    )
    active = np.isin(change, [1, 2])
    diag["cause"] = score.compare(
        take(causes[REFERENCE] - causes[PRIMARY]), active, counts
    )
    required = [*score.NAMES[1:], "stable", "novel", "mismatch", "cause"]
    safe = all(diag[k]["gain"] >= 0 and diag[k]["n"] > 0 for k in required)
    return {
        "matched": int(all_cases.sum()),
        "brier": {k: float(v.mean()) for k, v in losses.items()},
        "mismatchedBrier": {k: float(v[~matched].mean()) for k, v in costs.items()},
        "causeBrier": {k: float(take(v)[active].mean()) for k, v in causes.items()},
        "vs": vs,
        "vsActive": diag,
        "safe": safe,
        "pass": safe and all(score.better(s) for s in vs.values()),
    }
