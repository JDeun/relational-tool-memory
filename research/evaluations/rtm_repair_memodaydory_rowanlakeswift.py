"""Jointly learn two active causes instead of selecting slopes independently."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_olivebrooktern as c
from rtm_repair_memodaydory_pebblewoodrail import a, d, net, u

SEEDS = range(204901001, 204901005)
I, J = np.triu_indices(42, 1)


def paired(R, meta, obs):
    x, row, y = obs
    gap = u.p.context(R)[1][row]
    X = net.design(x) * gap[:, None]
    levels = []
    for side in (False, True):
        mask = (meta[row].T == side).astype(float)
        rhs = mask @ (y[:, None] * X)
        diag = mask @ (gap**2) + 3.0
        # 2 x 2 ridge solution for each common pair, allowing different conditional slopes.
        cross = np.stack([(X.T @ (take[:, None] * X))[I, J] for take in mask])
        D = diag[:, None]
        det = D * D - cross**2
        assert det.min() >= 9.0 - 1.0e-9
        l, r = rhs[:, I], rhs[:, J]
        left, right = (D * l - cross * r) / det, (D * r - cross * l) / det
        levels.append((left * l + right * r, left, right))
    return levels


def predict(F, M, prior, levels, kind):
    energy = sum(p[0] for p in levels) / (2 * 0.84)
    if kind != "ignore":
        energy[prior] += np.log(7.0)
    if kind == "max":
        q = np.zeros_like(energy)
        q.flat[energy.argmax()] = 1.0
    else:
        q = np.exp(energy - energy.max())
        q /= q.sum()
    coefficients = []
    for _, l, r in levels:
        coefficients.append(
            np.stack(
                [
                    np.bincount(I, weights=x, minlength=42)
                    + np.bincount(J, weights=y, minlength=42)
                    for x, y in zip(q * l, q * r, strict=True)
                ]
            )
        )
    idx = np.arange(len(q))[:, None]
    slope = np.stack(coefficients)[M.T.astype(int), idx].sum(0)
    return net.apply(F, slope), q.sum(1)


def chooser(state):
    baseline = c.b.chooser(state)

    def apply(seed, k, R, F, meta, obs, prior):
        first, _, fresh, alt, extra = baseline(seed, k, R, F, meta, obs, prior)
        M = c.b.augment(meta)
        levels = paired(R, M, obs)
        result, weights = predict(F, M, prior, levels, "mix")
        alt.update(
            policy=first,
            hard=predict(F, M, prior, levels, "max")[0],
            neutral=predict(F, M, prior, levels, "ignore")[0],
        )
        return result, weights, fresh, alt, extra

    return apply


def trial(seed, k, trained, n, state):
    with (
        patch.object(c.v, "changes", c.changes),
        patch.object(u, "circuit", c.b.circuit),
    ):
        x = c.v.study_one(seed, k, trained, n, chooser(state))
    x["info"]["incident"] = [int((seed - 1 + 2 * k) % 4 == i) for i in range(4)]
    return x


def batch(seed):
    trained = a.c.fit(seed + 50)
    state = c.b.train(seed)
    return [
        list(d.WIDTH),
        [trial(seed + 100 * k, k, trained, 256, state) for k in range(8)],
    ]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
