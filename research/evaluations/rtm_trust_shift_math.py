"""R1412–1443. Infer a new source rate without knowing whether old links persist."""

import numpy as np

GRID = np.array([1, 3, 5, 7], dtype=float) / 8


def evidence(logs):
    z = np.asarray(logs, dtype=float)
    assert z.shape == (8,) and np.isfinite(z).all()
    # Divide both likelihoods by their maximum for each observation.
    return np.logaddexp(
        np.log1p(-GRID)[:, None] - np.maximum(0, z),
        np.log(GRID)[:, None] + np.minimum(0, z),
    ).sum(1)


def normalize(z):
    weight = np.exp(z - z.max())
    return weight / weight.sum()


def priors(previous, recent):
    h, b = evidence(previous), evidence(recent)
    # Rows = same and reversed. Columns index the current, not the previous, rate.
    joint = np.stack([b + h, b + h[::-1]])
    full = normalize(joint)
    posterior = full.sum(0)
    # Reversing the sign of every old observation cannot change the estimate.
    folded = normalize(b + np.logaddexp(h, h[::-1]))
    np.testing.assert_allclose(posterior, folded, atol=1e-13, rtol=0)
    result = {
        "joint": posterior @ GRID,
        "fresh": normalize(b) @ GRID,
        "old": normalize(h) @ GRID,
        "neither": 0.5,
        "same": normalize(joint[0]) @ GRID,
        "reversed": normalize(joint[1]) @ GRID,
    }
    for key, z in (
        ("simple_old", previous),
        ("simple_fresh", recent),
        ("simple", np.concatenate((previous, recent))),
    ):
        result[key] = np.exp(-np.logaddexp(0, -np.asarray(z, dtype=float))).mean()
    return {k: float(v) for k, v in result.items()}, float(full[0].sum())


def mix(odds, force, ignore, rate):
    assert 0 <= rate <= 1
    with np.errstate(divide="ignore"):
        shifted = np.asarray(odds) + (np.log(rate) - np.log1p(-rate))
    q = np.exp(-np.logaddexp(0, -shifted))
    return q * np.asarray(force) + (1 - q) * np.asarray(ignore), shifted


def direct(previous, recent, x, odds, force, ignore):
    rates, persist = priors(previous, recent)
    x = np.array(x, dtype=float, copy=True)
    odds, force, ignore = map(np.asarray, (odds, force, ignore))
    assert x.shape == (8, 64, 8) and odds.shape == force.shape == ignore.shape == (
        8,
        64,
    )
    for i, expected in (
        (1, np.tanh(odds / 2)),
        (2, 2 * force - 1),
        (3, 2 * ignore - 1),
    ):
        np.testing.assert_allclose(x[..., i], expected, atol=1e-12, rtol=0)
    outputs = {}
    for k, p in rates.items():
        prob, log = mix(odds, force, ignore, p)
        assert np.isfinite(prob).all() and prob.min() >= 0 and prob.max() <= 1
        outputs[k] = prob.tolist()
        if k == "joint":
            x[..., 1] = np.tanh(log / 2)
            adjusted = log
    return {"rates": rates, "persist": persist, "predictions": outputs}, x, adjusted
