"""R7980. Verify gate decisions after marginalizing exact random replacements."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memorevisebound_verify import _audit
from rtm_repair_memoreviseorder_verify import _RATES


def _joint():
    # Integer counts of the two 12-trial audits. At each observed pair
    # (h,b), retain both possible truths for each check condition.
    audit = np.zeros((5, 169))
    version = np.zeros((5, 2, 2, 2, 2))
    for r, (e, f) in enumerate(_RATES):
        row = [u * v for u in _audit(e, 20) for v in _audit(f, 20)]
        if sum(row) != 20**24:
            raise ArithmeticError("Incomplete audit distribution")
        audit[r] = np.array(row, float) / float(20**24)
        for t, h, b in np.ndindex(2, 2, 2):
            ph = 20 - e if h == t else e
            pb = 20 - f if b == t else f
            # Begin with the pre-call record and push half its mass to
            # each corrected state. Equal returns retain both contributions.
            initial = ph * pb / 800
            version[r, 0, t, h, b] += initial
            version[r, 1, t, t, b] += initial / 2
            version[r, 1, t, h, t] += initial / 2
    np.testing.assert_allclose(version.sum((2, 3, 4)), 1, atol=1e-14, rtol=0)
    return audit, version


def _readouts(votes, actions, profile):
    if votes.shape != (2, 3, 64, 2, 2, 2, 17) or not np.isin(votes, (-1, 0, 1)).all():
        raise ValueError("Expected 17 signed readers")
    if (
        actions.shape != (3, 169, 64, 2, 2, 2, 3)
        or actions.dtype.kind not in "iu"
        or not np.isin(actions, (0, 1, 2)).all()
    ):
        raise ValueError("Unexpected suppression choice")
    # Fill the 19 named candidates explicitly from each post-check state.
    result = np.empty((2, 169, 64, 2, 2, 2, 19), dtype=np.int8)
    audit = np.array([1, 0, 2])[profile, None, None, None, None, None]
    for model in range(2):
        v = votes[model, profile]
        out = result[model]
        full = np.take(v, (0, 14, 15), axis=-1)
        ridge = np.take(v, (8, 11, 12), axis=-1)
        out[..., 1:4] = full
        out[..., 4:5] = np.take_along_axis(full, audit, -1)
        chosen = np.take_along_axis(full, actions[model], -1)
        out[..., 0] = chosen[..., 0]
        out[..., 5:7] = chosen[..., 1:]
        out[..., 7:13] = np.take(v, (1, 2, 5, 6, 7, 8), axis=-1)
        out[..., 13:16] = np.take_along_axis(ridge, actions[2], -1)
        out[..., 16:18] = ridge[..., 1:]
        out[..., 18:19] = np.take_along_axis(ridge, audit, -1)
    return result


def _rebuild(x, a):
    profile = np.array(
        [0 if i >= j + 2 else 2 if j >= i + 2 else 1 for i, j in np.ndindex(13, 13)]
    )
    np.testing.assert_array_equal(x["profile"], profile)
    np.testing.assert_array_equal(x["rates"], np.asarray(_RATES) / 20)
    actions = a["actions"]
    readouts = _readouts(x["vote"], actions, profile)
    audit, version = _joint()
    # The eight contributions per field are four tools in two orders.
    mean = readouts.reshape(2, 169, 16, 8, 2, 2, 19).mean(3)
    by_rate = np.einsum("ra,madhbp->mrdhbp", audit, mean, optimize=True)
    groups = np.zeros((2, 16, 5, 2, 19))
    for truth in (0, 1):
        credit = 0.5 + (0.5 - truth) * by_rate
        groups += np.einsum(
            "mrdhbp,rchb->mdrcp", credit, version[:, :, truth], optimize=True
        )
    shares = np.stack([(actions == k).mean((2, 3)) for k in range(3)], -1)
    freq = np.einsum(
        "mahbij,ra,rchb->mrcij", shares, audit, version.sum(2), optimize=True
    )
    np.testing.assert_allclose(freq.sum(-1), 1, rtol=0, atol=1e-12)
    return {"groups": groups, "summary": groups.mean((1, 2)), "frequency": freq}


def verify(x, a, y):
    result = _rebuild(x, a)
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memogatelearn_policy as p
    from rtm_repair_memogatelearn_refit import verify_actions, verify_fit

    sources = (7945, 7948, 7966, 7969, 7978, 7979)
    paths = (
        p.src.baseline.DEST,
        p.src.baseline.file(7948, "policy"),
        p.src.DEST,
        p.src.file(7969, "policy"),
        p.DEST,
        p.file(7979, "score"),
    )
    dev, z, d, x, a, y = (
        p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True)
    )
    verify_fit(dev, z, a["weights"], a["changed"])
    verify_actions(d, x, a["weights"], a["actions"])
    result = verify(x, a, y)
    meta = {
        "run": 7980,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Verify development-only gate fitting and choices, then marginalize the two possible post-intervention records. Check field scores for both check conditions and action frequencies for each rule.",
    }
    if save:
        p.io.save(p.file(7980, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
