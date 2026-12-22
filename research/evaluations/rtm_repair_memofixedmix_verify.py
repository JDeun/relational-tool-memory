"""R7998. Count fixed-context recheck outcomes and vote changes independently."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memomix_verify import _profile
from rtm_repair_memorevisebound_verify import _audit
from rtm_repair_memoreviseorder_verify import _RATES
from rtm_repair_memoseparaterisk_verify import _ERRORS


def _histories(e, f, q):
    # For each original count i, count fresh histories with k > i, k = i,
    # and k < i. Keep the initial profile even when the recheck disagrees.
    fresh = _audit(q, 20)
    bins = np.array(
        [(sum(fresh[i + 1 :]), n, sum(fresh[:i])) for i, n in enumerate(fresh)],
        dtype=object,
    )
    counts = np.zeros((3, 2, 3), dtype=object)
    for i, past in enumerate(_audit(e, 20)):
        for j, recent in enumerate(_audit(f, 20)):
            p = _profile(i, j)
            counts[p, 0] += past * recent * bins[i]
            counts[p, 1] += past * recent * bins[j]
    return counts


def _events():
    # Axes are profile, old and recent versions, decision case, truth, q.
    # Case 0 is unchanged. Cases 1..3 and 4..6 flip the old and recent
    # versions respectively, in increasing order of the recheck weight.
    counts = np.zeros((3, 2, 2, 7, 2, 4), dtype=object)
    for u, q in enumerate(_ERRORS):
        for e, f in _RATES:
            histories = _histories(e, f, q)
            for h, b, t in np.ndindex(2, 2, 2):
                initial = (20 - e if h == t else e) * (20 - f if b == t else f)
                block = counts[:, h, b, :, t, u]
                for slot, old in enumerate((h, b)):
                    same = 20 - q if old == t else q
                    cases = initial * histories[:, slot]
                    block[:, 0] += same * cases.sum(1)
                    start = 1 + slot * 3
                    block[:, start : start + 3] += (20 - same) * cases
    # Three 12-trial audits and three observations. Both slots and both
    # truths are uniform. Check total counts before converting to floats.
    denominator = 4 * len(_RATES) * 20**39
    if np.any(counts.sum((0, 1, 2, 3)) != denominator // 2):
        raise ArithmeticError("Incomplete recheck events")
    return counts.astype(float) / float(denominator)


def _scores(x):
    base, flip = x["base"], x["flip"]
    if base.shape != (2, 3, 64, 2, 2, 2, 15) or flip.shape != (
        *base.shape[:-1],
        2,
        3,
        15,
    ):
        raise ValueError("Expected 15 fixed-context methods")
    if any(
        a.dtype.kind not in "iuf" or not np.isin(a, (-1, 0, 1)).all()
        for a in (base, flip)
    ):
        raise ValueError("Invalid signed vote")
    votes = np.concatenate(
        (base[..., None, :], flip.reshape(*base.shape[:-1], 6, 15)), axis=-2
    ).reshape(2, 3, 16, 8, 2, 2, 7, 15)
    weights = _events()

    def average(w, value):
        # Reduction of Boolean rows by an optimized einsum can perform
        # logical OR across the eight cases instead of adding them.
        value = value.astype(float, copy=False)
        return np.einsum("phbcq,mpfrhbck->mfqk", w, value, optimize=True) / 8

    # A tie earns half a point but differs from either decisive vote.
    groups = sum(
        average(weights[..., t, :], (votes == sign) + 0.5 * (votes == 0))
        for t, sign in enumerate((1, -1))
    )
    changed = average(weights.sum(-2), votes != votes[..., :1])
    if np.any(abs(groups - groups[..., :1]) > changed + 1e-12):
        raise ArithmeticError("Accuracy contrast exceeds disagreement")
    return {"groups": groups, "changed": changed, "summary": groups.mean((1, 2))}


def verify(x, y):
    expected = _scores(x)
    _check({k: y[k] for k in expected}, expected)
    return expected


def report(*, save=False):
    import rtm_repair_memofixedmix_data as p

    result = verify(
        p.io.load(p.file(7996, "policy"), p.PINS[7996]),
        p.io.load(p.file(7997, "score"), p.PINS[7997]),
    )
    meta = {
        "run": 7998,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (7996, 7997)],
        "layout": "Count exact audit and return histories for unchanged and flipped votes. Check accuracy and disagreement with method zero by model, field, fresh error and method, and mean accuracy by model and method.",
    }
    if save:
        p.io.save(p.file(7998, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
