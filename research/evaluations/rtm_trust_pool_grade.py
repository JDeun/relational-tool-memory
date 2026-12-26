"""R1409. Cross-fit by paired domains. No per-request uncertainty claims."""

from itertools import product

import numpy as np
import rtm_trust_pool_model as model

DESIGN = model.pool.DESIGN
MAIN = model.MAIN
DRAWS = np.asarray(list(product(range(4), repeat=4)))


def estimate(costs, linked, reverse=False):
    # Equal weight to each domain, then each of the five target mixtures.
    assert linked.shape == (8, 16) and (linked.sum(1) == 8).all()
    assert costs.shape == (8, 14, 16)
    out = []
    for k in range(5):
        pi = k / 4 if not reverse else 1 - k / 4
        rows = [i for i, (level, _) in enumerate(DESIGN) if level == k]
        by_history = costs[:, rows].mean(1)
        weights = np.where(linked, pi, 1 - pi) / 8
        assert np.all(weights.sum(1) == 1)
        out.append((by_history * weights).sum(1))
    values = np.stack(out)
    return values.reshape(5, 2, 4).mean(1)


def recovery(loss, linked, stage):
    # Apply the same class reweighting before conditioning on a recovery stage.
    assert loss.shape == (8, 14, 16, 64) and stage.shape == (8, 16, 64)
    mass = weighted = 0.0
    for i, (k, _) in enumerate(DESIGN):
        pi = k / 4
        weights = (
            np.where(linked, pi, 1 - pi)[..., None] * stage / (1 if k in (0, 4) else 4)
        )
        weighted += float((weights * loss[:, i]).sum())
        mass += float(weights.sum())
    assert mass > 0
    return weighted / mass


def compare(diff):
    assert diff.shape == (5, 4)
    family = diff.mean(0)
    return {
        "gain": float(diff.mean()),
        "families": family.tolist(),
        "byRate": diff.mean(1).tolist(),
        "bounds": np.quantile(family[DRAWS].mean(1), [0.025, 0.975]).tolist(),
    }


def grade(y, m, phase, arms):
    assert y.shape == phase.shape == (8, 16, 64) and np.isin(y, [0, 1]).all()
    assert m.dtype == bool and set(np.unique(phase)) == set(range(5))
    assert len(arms) == 45
    costs = {}
    scores = {}
    opposite = {}
    for k, p in arms.items():
        assert p.shape == (8, 14, 16, 64) and 0 <= p.min() <= p.max() <= 1
        loss = (p - y[:, None]) ** 2
        if k in (MAIN, "pooled_off"):
            costs[k] = loss
        scores[k] = estimate(loss.mean(3), m)
        opposite[k] = estimate(loss.mean(3), m, True)
    vs = {k: compare(v - scores[MAIN]) for k, v in scores.items() if k != MAIN}
    aux = {
        k: compare(scores[k] - scores["pooled"])
        for k in ("posterior", "pooled_opposite", "simple", "known_rate")
    }
    flip = {
        k: compare(opposite[ref] - opposite[k])
        for k, ref in ((MAIN, "interaction"), ("pooled", "posterior"))
    }
    rec = [recovery(costs["pooled_off"] - costs[MAIN], m, phase == i) for i in (3, 4)]
    guard = min(*vs["pooled_off"]["byRate"], *rec) >= 0
    ok = guard and all(
        v["gain"] >= 0.0005 and v["bounds"][0] > 0 and min(v["families"]) > 0
        for k, v in vs.items()
        if k != "known_rate"
    )
    aux_ok = all(
        aux[k]["gain"] > 0 and min(aux[k]["families"]) > 0
        for k in ("posterior", "pooled_opposite")
    )
    return {
        "pass": ok,
        "guard": guard,
        "estimatePass": aux_ok,
        "recovery": rec,
        "vs": vs,
        "aux": aux,
        "reverseTransfer": flip,
        "brier": {k: float(v.mean()) for k, v in scores.items()},
        "strata": {k: v.tolist() for k, v in scores.items()},
        "shiftedStrata": {k: v.tolist() for k, v in opposite.items()},
    }
