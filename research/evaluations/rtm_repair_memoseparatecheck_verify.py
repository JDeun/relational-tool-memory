"""R7953. Validate audit allocations and the errors left after one exact check."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofactor_verify import _values
from rtm_repair_memoparallel_verify import _PROFILES
from rtm_repair_memoprecise_verify import _close
from rtm_repair_memorevise_verify import _vote
from rtm_repair_memorevisebound_verify import _audit
from rtm_repair_memoreviseorder_verify import _RATES
from rtm_repair_memoseparate_verify import _scores as _without_check


def _allocation(d, z):
    key = _values(d["testKey"], (64, 2, 2, 2, 2, 3, 19))
    np.testing.assert_array_equal(d["profiles"], _PROFILES)
    np.testing.assert_array_equal(key[..., 0, :, :], -key[..., 1, :, :])
    coef = _values(z["coef"], (171,)).reshape(3, 3, 19)
    margins = _values(z["margins"], (2, 3, 64, 2, 2, 2, 17))
    np.testing.assert_array_equal(z["vote"], _vote(margins))
    # Contract the three 19-vectors of coefficients separately for each
    # channel. Removing one channel does not remove the joint term.
    raw = np.einsum("...ck,rck->...cr", key[..., 0, :, :], coef)
    scales = np.column_stack((np.ones(3), 1 - 2 * _PROFILES))
    terms = np.einsum("...cr,pr->p...c", raw, scales)
    for model in margins:
        _close(model[..., 8], terms.sum(-1), "ridge")
    influence = np.abs(margins[..., :1] - margins[..., 14:16])
    ridge = np.abs(terms[..., :2])
    choice = np.ones((2, 169, 64, 2, 2, 2, 5), dtype=np.int8)
    profile = np.empty(169, dtype=np.int8)
    for i, j in np.ndindex(13, 13):
        index = 13 * i + j
        p = 0 if i >= j + 2 else 2 if j >= i + 2 else 1
        profile[index] = p
        a, b = (1 + i) / 14, (1 + j) / 14
        old, new = np.moveaxis(influence[:, p], -1, 0)
        choice[:, index, ..., 0] += _vote(a * old - b * new)
        choice[:, index, ..., 2] += np.sign(i - j)
        choice[:, index, ..., 3] += _vote(old - new)
        choice[:, index, ..., 4] += _vote(a * ridge[p, ..., 0] - b * ridge[p, ..., 1])
    rates = np.asarray(_RATES) / 20
    _check({"rates": z["rates"]}, {"rates": rates})
    return {"profile": profile, "choice": choice, "rates": rates}


def _scores(vote, x):
    # Weighted signed votes start at 1/2. After checking one slot, each
    # row is clean, wrong in the old slot only, or wrong in the new only.
    states = vote.reshape(2, 3, 16, 8, 2, 2, 17).astype(np.int64)
    choices = x["choice"].reshape(2, 169, 16, 8, 2, 2, 5)
    groups = np.full((2, 16, 5, 17, 6), 0.5)
    mix = np.empty((5, 3))
    for r, (bad_old, bad_new) in enumerate(_RATES):
        weights = np.array(
            [a * b for a in _audit(bad_old, 20) for b in _audit(bad_new, 20)],
            dtype=float,
        ) / float(20**24)
        e, f = bad_old / 20, bad_new / 20
        for p in range(3):
            rows = x["profile"] == p
            mass = weights[rows].sum()
            mix[r, p] = mass
            # Probabilities below include the mass of this profile.
            check_old = (
                np.einsum("i,mifdhbk->mfdhbk", weights[rows], choices[:, rows]) / 2
            )
            check_new = mass - check_old
            for t in range(2):
                wrong = 1 - t
                a = e * (
                    (1 - f) * check_new[..., wrong, t, :]
                    + f * check_new[..., wrong, wrong, :]
                )
                b = f * (
                    (1 - e) * check_old[..., t, wrong, :]
                    + e * check_old[..., wrong, wrong, :]
                )
                clean = mass - a - b
                if min(a.min(), b.min(), clean.min()) < -1e-12:
                    raise ArithmeticError("Invalid residual-error mass")
                for h, j, weight in ((t, t, clean), (wrong, t, a), (t, wrong, b)):
                    signed = np.einsum(
                        "mfdk,mfdp->mfkp", states[:, p, :, :, h, j, :], weight
                    )
                    # Eight tool/order rows, two equally likely truths
                    # and half a point per signed vote relative to 1/2.
                    groups[:, :, r, :, :5] += (1 - 2 * t) * signed / 32
    groups[..., 5] = _without_check(vote, mix)["groups"]
    return {"groups": groups, "summary": groups.mean((1, 2))}


def verify(d, z, x, y):
    expected = _allocation(d, z)
    _check({k: x[k] for k in expected}, expected)
    result = _scores(z["vote"], expected)
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memoseparatecheck_policy as p

    sources = (7945, 7948, 7951, 7952)
    paths = (
        p.src.DEST,
        p.src.file(7948, "policy"),
        p.file(7951, "policy"),
        p.file(7952, "score"),
    )
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7953,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Rebuild slot contributions, margin changes and audit allocations. Accumulate clean and one-remaining-error masses, then score the no-check control separately.",
    }
    if save:
        p.io.save(p.file(7953, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
