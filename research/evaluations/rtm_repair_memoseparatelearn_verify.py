"""R7965. Check training stationarity, held-out allocation and exact rechecks."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofactor_verify import _values
from rtm_repair_memorevise_verify import _vote
from rtm_repair_memorevisebound_verify import _audit
from rtm_repair_memoreviseorder_verify import _RATES
from rtm_repair_memoseparatecheck_verify import _allocation, _scores


def _posterior():
    # Joint audit and observation law, retaining the hidden truth for training.
    joint = np.zeros((169, 2, 2, 2))
    for e, f in _RATES:
        audit = np.array([i * j for i in _audit(e, 20) for j in _audit(f, 20)], float)
        for h, b, t in np.ndindex(2, 2, 2):
            prob = (20 - e if h == t else e) * (20 - f if b == t else f)
            joint[:, h, b, t] += audit * prob / float(10 * 20**26)
    mass = joint.sum(-1)
    np.testing.assert_allclose(mass.sum(), 1, rtol=0, atol=1e-14)
    return mass, joint / mass[..., None]


def _training(votes, profile, posterior):
    # Enumerate actual truths at training time. The old and recent
    # interventions retain the untouched observation in its original slot.
    y = np.zeros((169, 64, 2, 2, 2))
    for t, h, b in np.ndindex(2, 2, 2):
        diff = votes[profile, :, :, t, b] - votes[profile, :, :, h, t]
        y[..., h, b] += (0.5 - t) * diff * posterior[:, None, None, h, b, t]
    return y


def _features(d, z, reader, profile):
    if reader < 2:
        margins = z["margins"][reader]
        base = margins[..., 0]
        old, recent = base - margins[..., 14], base - margins[..., 15]
    else:
        scales = np.column_stack((np.ones(3), 1 - 2 * d["profiles"]))
        coeff = z["coef"].reshape(3, 3, 19)
        contributions = np.einsum(
            "pj,jkl,...kl->p...k", scales, coeff, d["testKey"][..., 0, :, :]
        )
        old, recent = contributions[..., 0], contributions[..., 1]
        base = z["margins"][0, ..., 8]
    m, h, r = base[profile], old[profile], recent[profile]
    rate = (np.arange(13) + 1) / 14
    a, b = (
        np.broadcast_to(k[:, None, None, None, None], m.shape)
        for k in (rate.repeat(13), np.tile(rate, 13))
    )
    return np.stack(
        (
            a,
            b,
            abs(m),
            abs(h),
            abs(r),
            a * abs(h),
            b * abs(r),
            m * h,
            m * r,
            _vote(m) != _vote(m - h),
            _vote(m) != _vote(m - r),
            a * m * h,
            b * m * r,
        ),
        -1,
    )


def _stationary(features, target, mass, coef):
    # Strict convexity makes a zero gradient sufficient. Test the raw
    # coefficients in standardized coordinates without refitting the model.
    n = features.shape[-1]
    x = features.reshape(-1, n)
    w = np.broadcast_to(mass[:, None, None], target.shape).reshape(-1) / (48 * 2)
    # Shift before averaging so constant columns have exactly zero scale.
    centered = x - x.min(axis=0)
    centered -= w @ centered
    scale = np.sqrt(w @ (centered**2))
    active = scale > 1e-12
    np.testing.assert_array_equal(coef[n + 1 :], 0, err_msg="unused weights")
    beta = coef[1 : n + 1]
    np.testing.assert_array_equal(beta[~active], 0, err_msg="constant weights")
    residual = w * (coef[0] + x @ beta - target.ravel())
    penalty = 0.01 * scale[active] * beta[active]
    gradient = (residual @ centered[:, active]) / scale[active] + penalty
    np.testing.assert_allclose(
        np.r_[residual.sum(), gradient], 0, rtol=0, atol=1e-11, err_msg="weights"
    )


def _choices(d, z, a, x):
    previous = _allocation(d, z)
    _check({k: a[k] for k in previous}, previous)
    _check(
        {k: x[k] for k in ("profile", "rates")},
        {k: previous[k] for k in ("profile", "rates")},
    )
    weights = _values(x["weights"], (3, 4, 2, 14))
    expected = np.ones((2, 169, 64, 2, 2, 2, 6), dtype=np.int8)
    expected[..., 2] = previous["choice"][..., 0]
    profile = previous["profile"]
    mass, posterior = _posterior()
    for reader in range(3):
        votes = z["vote"][reader, ..., 0] if reader < 2 else z["vote"][0, ..., 8]
        target = _training(votes, profile, posterior)
        features = _features(d, z, reader, profile)
        for fold in range(4):
            test = np.arange(64) // 16 == fold
            train = features[:, ~test]
            for variant, n in enumerate((13, 7)):
                coef = weights[reader, fold, variant]
                _stationary(train[..., :n], target[:, ~test], mass, coef)
                decision = 1 + _vote(features[:, test] @ coef[1:] + coef[0])
                dest = expected[reader] if reader < 2 else expected
                policy = (0, 3)[variant] if reader < 2 else 4 + variant
                dest[..., policy][..., test, :, :, :] = decision
    _check({"choice": x["choice"]}, {"choice": expected})
    return expected


def verify(d, z, a, x, y):
    choices = _choices(d, z, a, x)

    def scores(start):
        subset = {"profile": a["profile"], "choice": choices[..., start : start + 5]}
        return _scores(z["vote"], subset)["groups"]

    groups = np.concatenate((scores(0)[..., :5], scores(1)[..., -2:]), axis=-1)
    summary = groups.mean((1, 2))
    primary = summary[:, 0, :1]
    gain = primary - summary[:, 0, 1:5]
    lead = primary - np.stack(
        [summary[:, r, p] for r, p in ((1, 0), (2, 0), (6, 0), (8, 0), (8, 4))], -1
    )
    folds = (groups[..., 0, 0] - groups[..., 0, 1]).reshape(2, 4, 4, 5).mean((2, 3))
    keep = (gain >= 0.005 - 1e-12).all(1) & ((folds > 1e-12).sum(1) >= 3)
    result = {
        "groups": groups,
        "summary": summary,
        "gain": gain,
        "lead": lead,
        "folds": folds,
        "keep": keep,
        "directPass": (lead >= 0.02 - 1e-12).all(1),
    }
    _check(y, result)
    return result


def report(*, save=False):
    import rtm_repair_memoseparatelearn_policy as p

    sources = (7945, 7948, 7951, 7963, 7964)
    paths = (
        p.src.DEST,
        p.src.file(7948, "policy"),
        p.parent.file(7951, "policy"),
        p.file(7963, "policy"),
        p.file(7964, "score"),
    )
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7965,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Reconstruct training targets and test the gradient of each regularized weighted objective on its training fold. Check held-out allocations, residual errors, all reader scores and descriptive gates.",
    }
    if save:
        p.io.save(p.file(7965, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
