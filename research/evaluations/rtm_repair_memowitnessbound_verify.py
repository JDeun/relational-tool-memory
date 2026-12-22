"""R8013. Pool tools and hidden causes before bounding fixed recheck choices."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memomix_verify import _profile
from rtm_repair_memorevisebound_verify import _audit
from rtm_repair_memoreviseorder_verify import _RATES
from rtm_repair_memoseparaterisk_verify import _ERRORS


def _counts():
    # Joint counts of original audits, versions and the current truth.
    # Each truth has mass len(_RATES) * 20**26 before slot assignment.
    history = np.zeros((13, 13, 2, 2, 2), dtype=object)
    for e, f in _RATES:
        audit = np.outer(np.array(_audit(e, 20), dtype=object), _audit(f, 20))
        for h, b, t in np.ndindex(2, 2, 2):
            history[:, :, h, b, t] += (
                audit * (20 - e if h == t else e) * (20 - f if b == t else f)
            )
    # The recheck rate is hidden and independent of the two source rates.
    # Index the *flipped* return by its previous version and the truth.
    refresh = np.zeros((13, 2, 2), dtype=object)
    for q in _ERRORS:
        for v, t in np.ndindex(2, 2):
            refresh[:, v, t] += np.array(_audit(q, 20), dtype=object) * (
                q if v == t else 20 - q
            )
    if not np.all(history.sum((0, 1, 2, 3)) == len(_RATES) * 20**26) or not np.all(
        refresh.sum((0, 1)) == len(_ERRORS) * 20**13
    ):
        raise ArithmeticError("Missing audit counts")
    return history, refresh


def _table(x):
    action, witness, endpoints = (
        np.asarray(x[k]) for k in ("action", "witness", "endpoints")
    )
    if (
        action.shape != (13, 13, 13, 2, 3, 5)
        or action.dtype.kind not in "biu"
        or not np.isin(action, (0, 1)).all()
    ):
        raise ValueError("Expected five recheck rules")
    if action[..., 4].any() or not np.all(action[..., 1] == action[..., 1:2, 1]):
        raise ValueError("Retain must keep and the audit rule cannot use the witness")
    if (
        witness.shape != (64, 2, 2, 2, 2)
        or witness.dtype.kind != "i"
        or not np.isin(witness, (-1, 0, 1)).all()
    ):
        raise ValueError("Unexpected witness layout or sign")
    if (
        endpoints.shape != (2, 3, 64, 2, 2, 2, 2, 2, 8)
        or endpoints.dtype.kind not in "iuf"
        or not np.isin(endpoints, (-1, 0, 1)).all()
    ):
        raise ValueError("Expected eight ternary endpoint decisions")

    # Sum signed vote changes over all 64 tools and both time orders.
    # The slot and witness are observable. The two original versions
    # are hidden, so their four columns must also be pooled before max().
    old, new = np.moveaxis(endpoints.astype(np.int64), -2, 0)
    keep = old.sum((2, 3))
    gain = np.stack(
        [((new - old) * (witness[..., None] == c)).sum((2, 3)) for c in (-1, 0, 1)], -1
    )
    history, refresh = _counts()
    fresh_total = len(_ERRORS) * 20**13
    initial = np.zeros((2, 8), dtype=object)
    extra = np.zeros((2, 8, 4), dtype=object)
    for i, j in np.ndindex(13, 13):
        p = _profile(i, j)
        mass = history[i, j]
        signed = mass[..., 0] - mass[..., 1]
        # Unchanged versions always retain the initial prediction.
        initial += (keep[:, p].sum(3) * signed[None, :, :, None]).sum((1, 2))
        for s in (0, 1):
            # k by h by b. Signed truth counts jointly with a different return.
            rates = refresh[:, :, None, :] if s == 0 else refresh[:, None, :, :]
            k_mass = rates * mass
            signed_flip = (k_mass[..., 0] - k_mass[..., 1]).reshape(13, 4)
            block = gain[:, p, :, :, s].transpose(1, 2, 0, 3, 4).reshape(4, -1)
            delta = (signed_flip @ block.astype(object)).reshape(13, 2, 8, 3)
            rules = action[i, j, :, s]
            for r in (0, 1):
                extra[..., r] += (delta * rules[:, None, None, :, r]).sum((0, 3))
            extra[..., 2] += np.maximum(0, delta.sum(3)).sum(0)
            extra[..., 3] += np.maximum(0, delta).sum((0, 3))
    # Uniform slot, truth, original rate pair, recheck rate, and 128
    # tool/order rows. The final factor of two converts signs to half-points.
    denom = 2 * 2 * len(_RATES) * 20**26 * fresh_total * 128 * 2
    counts = np.empty((2, 8, 5), dtype=object)
    counts[..., 0] = initial * fresh_total
    counts[..., 1:] = counts[..., :1] + extra
    for a, b in ((0, 3), (2, 3), (1, 4), (3, 4)):
        if (counts[..., a] > counts[..., b]).any():
            raise ArithmeticError("A feasible rule exceeds its optimum")
    return 0.5 + counts.astype(float) / float(denom)


def verify(x, y, z):
    table = _table(x)
    summary = np.asarray(y["summary"])
    if summary.shape != (2, 8, 5) or not np.isfinite(summary).all():
        raise ValueError("Expected R8009 scores")
    np.testing.assert_allclose(
        table[..., :3], summary[..., [4, 0, 1]], atol=1e-12, rtol=0
    )
    if (table[..., 4] + 1e-12 < summary.max(-1)).any():
        raise ArithmeticError(
            "A calibrated or competing rule exceeds the witness bound"
        )
    result = {"table": table}
    _check({"table": z["table"]}, result)
    return result


def report(*, save=False):
    import rtm_repair_memowitnessbound_policy as p

    result = verify(
        p.io.load(p.cal.DEST, p.PINS[8008]),
        p.io.load(p.cal.file(8009, "score"), p.PINS[8009]),
        p.io.load(p.file(8012, "score"), p.PINS[8012]),
    )
    meta = {
        "run": 8013,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8008, 8009, 8011, 8012)],
        "layout": "Exact pooled signed vote gains at each observable audit triple and slot. Model, reader, then retain, calibrated, audit, counts optimum, counts with witness optimum.",
    }
    if save:
        p.io.save(p.file(8013, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
