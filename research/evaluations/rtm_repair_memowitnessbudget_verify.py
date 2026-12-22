"""R8016. Independently count calls and corrected votes for half-ticket policies."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memomix_verify import _profile
from rtm_repair_memorevisebound_verify import _audit
from rtm_repair_memoreviseorder_verify import _RATES
from rtm_repair_memoseparaterisk_verify import _ERRORS
from rtm_repair_memowitnessbound_verify import _counts


def _weights(tickets, action):
    # Before the call a policy may read i, j, k only. The post-call action
    # can also use the witness if a different version was returned.
    if (
        tickets.shape != (13, 13, 13, 6, 2)
        or tickets.dtype.kind not in "iu"
        or not np.isin(tickets, (0, 1, 2)).all()
        or not np.isin(tickets.sum(-1), (0, 2)).all()
    ):
        raise ValueError("Expected six skip or one-call ticket allocations")
    if (
        action.shape != (13, 13, 13, 2, 3, 5)
        or action.dtype.kind not in "biu"
        or not np.isin(action, (0, 1)).all()
    ):
        raise ValueError("Expected five binary recheck actions")
    accepted = tickets.swapaxes(-1, -2)[..., None, :] * action[..., 0, None]
    history, _ = _counts()
    # Keep the original votes for all rows initially, including skips.
    # history includes 24 audits and both initial observations, by truth.
    prior = np.zeros((3, 2, 2), dtype=object)
    for i, j in np.ndindex(13, 13):
        prior[_profile(i, j)] += history[i, j, :, :, 0] - history[i, j, :, :, 1]
    original = 2 * len(_RATES) * 20**26
    calls = np.zeros((4, 6), dtype=object)
    gain = np.zeros((4, 3, 2, 2, 2, 3, 6), dtype=object)
    versions = np.indices((2, 2))
    for r, q in enumerate(_ERRORS):
        k_counts = np.array(_audit(q, 20), dtype=object)
        # Call counts include rejected calls and identical returns.
        used = np.tensordot(k_counts, tickets.sum(-1), axes=(0, 2))
        calls[r] = (used * history.sum((2, 3, 4))[..., None]).sum((0, 1))
        updated = np.tensordot(k_counts, accepted.astype(object), axes=(0, 2))
        for i, j in np.ndindex(13, 13):
            p = _profile(i, j)
            for s in (0, 1):
                # Fresh counts for the opposite version given truth 0 or 1.
                f0 = np.where(versions[s] == 0, q, 20 - q).astype(object)
                signed = history[i, j, :, :, 0] * f0 - history[i, j, :, :, 1] * (
                    20 - f0
                )
                gain[r, p, :, :, s] += signed[..., None, None] * updated[i, j, s]
    # Two tickets per call. A changed observation has one more draw
    # from the new source than the allocation itself.
    call_denom = original * 2 * 20**12
    return (
        prior.astype(float) / float(original),
        gain.astype(float) / float(20 * call_denom),
        calls.astype(float) / float(call_denom),
    )


def _scores(x, a):
    w, v = x["witness"], x["endpoints"]
    if (
        w.shape != (64, 2, 2, 2, 2)
        or w.dtype.kind != "i"
        or not np.isin(w, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid witness codes")
    if (
        v.shape != (2, 3, 64, 2, 2, 2, 2, 2, 8)
        or v.dtype.kind not in "iuf"
        or not np.isin(v, (-1, 0, 1)).all()
    ):
        raise ValueError("Expected original and fresh votes for eight readers")
    old, new = np.moveaxis(v.astype(float), -2, 0)
    np.testing.assert_array_equal(old[..., 0, :], old[..., 1, :])
    prior, gain, calls = _weights(a["tickets"], x["action"])
    keep = old[..., 0, :].reshape(2, 3, 16, 8, 2, 2, 8)
    signed = np.einsum("phb,mpfthbr->mfr", prior, keep, optimize=True)
    extra = np.zeros((2, 16, 4, 8, 6))
    for c in range(3):
        mask = (w == c - 1)[..., None]
        changes = ((new - old) * mask).reshape(2, 3, 16, 8, 2, 2, 2, 8)
        extra += np.einsum(
            "qphbsv,mpfthbsr->mfqrv", gain[..., c, :], changes, optimize=True
        )
    # Eight tool/order rows per field. A ternary sign converts to credit
    # by shifting and halving. Ties thus earn half a point.
    groups = 0.5 + (signed[:, :, None, :, None] + extra) / 16
    return {"groups": groups, "summary": groups.mean((1, 2)), "calls": calls}


def verify(x, a, y):
    result = _scores(x, a)
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memowitnessbudget_policy as p

    result = verify(
        p.io.load(p.cal.DEST, p.PINS[8008]),
        p.io.load(p.DEST, p.PINS[8014]),
        p.io.load(p.file(8015, "score"), p.PINS[8015]),
    )
    meta = {
        "run": 8016,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8008, 8014, 8015)],
        "layout": "Pool integer counts for tickets before calls and calibrated rechecks after calls. Verify field accuracy, reader means and call probabilities at each fresh error rate.",
    }
    if save:
        p.io.save(p.file(8016, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
