"""R7971. Refit allocation objectives and independently replay held-out rechecks."""

import numpy as np
import rtm_repair_memoparallel_verify as replay
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofactor_verify import _values
from rtm_repair_memoprecise_verify import _close
from rtm_repair_memorevise_verify import _paired, _vote
from rtm_repair_memoseparatecheck_verify import _allocation, _scores
from rtm_repair_memoseparatelearn_verify import _features, _posterior, _training


def _refit(features, target, mass, coef):
    """Compare standardized coefficients to an augmented least-squares solution."""
    n = features.shape[-1]
    x = features.reshape(-1, n)
    w = np.broadcast_to(mass[:, None, None], target.shape).ravel() / (64 * 2)
    np.testing.assert_allclose(w.sum(), 1, rtol=0, atol=1e-14)
    # Subtract a reference row first so constant columns have zero variance.
    diff = x - x[-1]
    shift = w @ diff
    mean = shift + x[-1]
    diff -= shift
    scale = np.sqrt(w @ (diff**2))
    active = scale > 1e-12
    np.testing.assert_array_equal(coef[n + 1 :], 0, err_msg="unused slopes")
    beta = coef[1 : n + 1]
    np.testing.assert_array_equal(beta[~active], 0, err_msg="constant slopes")
    # Fit the intercept as a column with no penalty. Its value here is the
    # predicted advantage at the (training-only) center of the design.
    std = diff[:, active] / scale[active]
    matrix = np.column_stack((np.ones(len(x)), std))
    root = np.sqrt(w)
    p = std.shape[1]
    penalty = np.column_stack((np.zeros(p), 0.1 * np.eye(p)))
    lhs = np.vstack((matrix * root[:, None], penalty))
    rhs = np.r_[target.ravel() * root, np.zeros(p)]
    solution = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    frozen = np.r_[coef[0] + mean @ beta, scale[active] * beta[active]]
    np.testing.assert_allclose(
        frozen, solution, rtol=0, atol=1e-11, err_msg="allocation coefficients"
    )


def _fits(dev, z, weights):
    # Obtain the count-to-profile lookup and signed responses independently.
    profile = _allocation(dev, z)["profile"]
    mass, posterior = _posterior()
    for reader in range(3):
        votes = z["vote"][reader, ..., 0] if reader < 2 else z["vote"][0, ..., 8]
        targets = _training(votes, profile, posterior)
        design = _features(dev, z, reader, profile)
        for variant, n in enumerate((13, 7)):
            _refit(design[..., :n], targets, mass, weights[reader, variant])


def _decisions(d, raw, x):
    np.testing.assert_array_equal(d["profiles"], replay._PROFILES)
    # Verify the frozen coefficients by QR. Use the pinned vector for ties.
    coef, ridge = replay._ridge(d)
    _close(d["coef"], coef, "ridge")
    np.testing.assert_array_equal(x["coef"], d["coef"], err_msg="frozen ridge")
    scale = np.column_stack((np.ones(3), 1 - 2 * replay._PROFILES))
    terms = np.einsum(
        "pi,ijk,...jk->p...j",
        scale,
        d["coef"].reshape(3, 3, 19),
        d["testKey"][..., 0, :, :],
    )
    _close(terms.sum(-1), ridge, "ridge components")
    margins = np.empty((2, 3, 64, 2, 2, 2, 17))
    for model, trace in enumerate(raw):
        norms = _values(trace["channelNorm"], (3, 1024, 3))
        if norms.min() < 0 or norms.max() > 2.500001:
            raise ValueError("Invalid channel norms")
        margins[model, ..., :8] = replay._trace(trace)
        drops = _values(trace["dropLogits"], (3, 64, 2, 2, 2, 2, 3, 2))
        margins[model, ..., 14:] = _paired(drops)
    margins[..., 8] = terms.sum(-1)
    margins[..., 9] = margins[:, 1:2, ..., 0]
    margins[..., 10] = margins[:, 1:2, ..., 8]
    for k in range(3):
        margins[..., 11 + k] = terms[..., (k + 1) % 3] + terms[..., (k + 2) % 3]
    _close(x["margins"], margins, "margins")
    vote = _vote(margins)
    _check({"vote": x["vote"], "mix": x["mix"]}, {"vote": vote, "mix": replay._mix()})
    return vote


def _routes(d, x, weights):
    original = _allocation(d, x)
    profile = original["profile"]
    np.testing.assert_array_equal(x["profile"], profile, err_msg="profile")
    choices = np.ones((2, 169, 64, 2, 2, 2, 6), dtype=np.int8)
    choices[..., 2] = original["choice"][..., 0]
    for reader in range(3):
        features = _features(d, x, reader, profile)
        for variant, coef in enumerate(weights[reader]):
            decision = 1 + _vote(features @ coef[1:] + coef[0])
            if reader < 2:
                choices[reader, ..., (0, 3)[variant]] = decision
            else:
                choices[..., 4 + variant] = decision
    _check({"choice": x["choice"]}, {"choice": choices})
    return choices, profile


def verify(dev, z, d, q, g, x, y):
    for k in ("trainKey", "trainTrust", "trainMass", "profiles", "general"):
        np.testing.assert_array_equal(d[k], dev[k], err_msg=k)
    np.testing.assert_array_equal(d["coef"], z["coef"], err_msg="development ridge")
    weights = _values(d["weights"], (3, 2, 14))
    _fits(dev, z, weights)
    vote = _decisions(d, (q, g), x)
    choices, profile = _routes(d, x, weights)
    returns = d["runs"][:, :2, 1:].astype(np.int64)
    _check({"returns": y["returns"]}, {"returns": returns})

    def scores(start):
        selection = {"choice": choices[..., start : start + 5], "profile": profile}
        return _scores(vote, selection)["groups"]

    # Score six policies and the uncorrected votes via residual error masses.
    first, last = scores(0), scores(1)
    np.testing.assert_allclose(
        first[..., 1:], last[..., [0, 1, 2, 3, 5]], atol=1e-12, rtol=0
    )
    groups = np.concatenate((first[..., :5], last[..., -2:]), -1)
    result = {
        "groups": groups,
        "summary": groups.mean((1, 2)),
        **replay._general((q, g)),
    }
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memotransfercheck_data as s

    sources = (7945, 7948, 7966, 7967, 7968, 7969, 7970)
    paths = (
        s.baseline.DEST,
        s.baseline.file(7948, "policy"),
        s.DEST,
        s.file(7967, "qwen"),
        s.file(7968, "gemma"),
        s.file(7969, "policy"),
        s.file(7970, "score"),
    )
    result = verify(
        *(s.io.load(path, s.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7971,
        "registration": s.REG,
        "sources": [s.PINS[n] for n in sources],
        "layout": "Refit six allocation rules independently on development observations only. Reconstruct held-out keys, ridge, live and repaired votes, omitted slots, allocation choices, recheck returns, grouped scores and general controls.",
    }
    if save:
        s.io.save(s.file(7971, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
