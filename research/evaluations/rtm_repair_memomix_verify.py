"""R7992. Integrate both possible recheck returns with integer audit counts."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memorevisebound_verify import _audit
from rtm_repair_memoreviseorder_verify import _RATES
from rtm_repair_memoseparaterisk_verify import _ERRORS


def _profile(i, j):
    return 0 if i >= j + 2 else 2 if j >= i + 2 else 1


def _events():
    # Retain the audit count of the randomly selected slot and the trust
    # profile of the original pair, summing out the unselected audit.
    original = np.zeros((3, 2, 2, 2, 2, 13), dtype=object)
    for e, f in _RATES:
        audits = np.zeros((3, 2, 13), dtype=object)
        for i, a in enumerate(_audit(e, 20)):
            for j, b in enumerate(_audit(f, 20)):
                p = _profile(i, j)
                audits[p, 0, i] += a * b
                audits[p, 1, j] += a * b
        for h, r, t in np.ndindex(2, 2, 2):
            count = (20 - e if h == t else e) * (20 - f if r == t else f)
            original[:, :, h, r, t] += count * audits
    denom = len(_RATES) * 2 * 2 * 20**26
    if original.sum() != denom:
        raise ArithmeticError("Incomplete original observation mass")

    # A positive vote favors version 0. Only the difference between the
    # two truth masses is needed in addition to half credit for every case.
    signed = np.empty((3, 2, 2, 2, 2, 4, 13, 13))
    for u, q in enumerate(_ERRORS):
        fresh = np.asarray(_audit(q, 20), float) / float(20**12)
        for z in (0, 1):
            c = q if z else 20 - q
            delta = c * original[..., 0, :] - (20 - c) * original[..., 1, :]
            signed[..., z, u, :, :] = (
                delta.astype(float)[..., None] * fresh / float(denom * 20)
            )
    np.testing.assert_allclose(signed.sum((0, 1, 2, 3, 4, 6, 7)), 0, atol=1e-12, rtol=0)
    return signed


def _vote(margin):
    return np.where(np.abs(margin) <= 1e-12, 0, np.sign(margin))


def _sum(before, after, signed):
    """Signed vote sums for a single original and refreshed pair."""
    a, b = _vote(before), _vote(after)
    mass = signed.sum((1, 2))[:, None]
    out = np.empty((4, a.size, 5))
    out[..., 4] = mass * a
    out[..., 3] = mass * b
    out[..., 2] = mass * _vote((before + after) / 2)
    i, k = np.indices((13, 13))
    accept = signed[:, i > k].sum(1)[:, None]
    out[..., 1] = out[..., 4] + accept * (b - a)
    # A convex combination of margins in the same voting interval cannot
    # change its label. Evaluate all audit pairs for the remaining cases.
    out[..., 0] = out[..., 4]
    change = a != b
    if change.any():
        old = ((13 - i) * (k + 1)).reshape(-1, 1)
        new = ((i + 1) * (13 - k)).reshape(-1, 1)
        mixed = (old * before[change] + new * after[change]) / (old + new)
        out[:, change, 0] = signed.reshape(4, -1) @ _vote(mixed)
    return out


def _groups(panels):
    if len(panels) != 2:
        raise ValueError("Expected two frozen panels")
    for x in panels:
        m = x["margins"]
        if m.shape != (2, 3, 64, 2, 2, 2, 17) or not np.isfinite(m).all():
            raise ValueError("Invalid reader margins")
        np.testing.assert_array_equal(x["rates"], np.asarray(_RATES) / 20)
        np.testing.assert_array_equal(
            x["profile"], [_profile(i, j) for i, j in np.ndindex(13, 13)]
        )
        np.testing.assert_array_equal(x["vote"], _vote(m))
    margins = np.stack([x["margins"] for x in panels]).astype(float)
    signed = _events()
    score = np.zeros((4, 2 * 2 * 64 * 2 * 17, 5))
    for p, slot, h, r, z in np.ndindex(3, 2, 2, 2, 2):
        left, right = (z, r) if slot == 0 else (h, z)
        a = margins[:, :, p, ..., h, r, :].ravel()
        b = margins[:, :, p, ..., left, right, :].ravel()
        score += _sum(a, b, signed[p, slot, h, r, z])
    fields = score.reshape(4, 2, 2, 16, 4, 2, 17, 5).mean((4, 5))
    return (1 + fields.transpose(1, 2, 3, 0, 4, 5)) / 2


def verify(panels, y):
    groups = _groups(panels)
    result = {"groups": groups, "summary": groups.mean((2, 3))}
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memomix_policy as p

    result = verify(p.panels(), p.io.load(p.file(7991, "score"), p.PINS[7991]))
    meta = {
        "run": 7992,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (7969, 7984, 7990, 7991)],
        "layout": "Integrate signed truth masses for both recheck positions and returns, retaining the initial profile. Check scores by panel, model, field, fresh error, reader and method, plus their summary.",
    }
    if save:
        p.io.save(p.file(7992, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
