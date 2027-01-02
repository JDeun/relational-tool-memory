"""R8010. Count calibrated recheck decisions with exact integer audit weights."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memomix_verify import _profile
from rtm_repair_memorevisebound_verify import _audit
from rtm_repair_memoreviseorder_verify import _RATES
from rtm_repair_memoseparaterisk_verify import _ERRORS


def _events(action):
    # Compress the three audits before visiting tools. Each decision is one
    # of four pairs (rule zero, compared rule), in the order 00, 01, 10, 11.
    pair = 2 * action[..., :1].astype(np.int8) + action
    cases = (pair[..., None] == np.arange(4)).astype(object)
    # Profile, original h and b, slot, witness, rule, action pair, truth, q.
    count = np.zeros((3, 2, 2, 2, 3, 5, 4, 2, 4), dtype=object)
    for u, q in enumerate(_ERRORS):
        by_count = np.tensordot(
            np.array(_audit(q, 20), dtype=object), cases, axes=(0, 2)
        )
        for e, f in _RATES:
            history = np.zeros((3, 13, 13), dtype=object)
            for i, a in enumerate(_audit(e, 20)):
                for j, b in enumerate(_audit(f, 20)):
                    history[_profile(i, j), i, j] = a * b
            mass = np.tensordot(history, by_count, axes=((1, 2), (0, 1)))
            total = mass.sum(-1)
            for h, b, t in np.ndindex(2, 2, 2):
                initial = (20 - e if h == t else e) * (20 - f if b == t else f)
                for slot, observed in enumerate((h, b)):
                    same = 20 - q if observed == t else q
                    dest = count[:, h, b, slot, :, :, :, t, u]
                    dest += initial * (20 - same) * mass[:, slot]
                    # An unchanged version uses the initial vote for all rules.
                    dest[..., 0] += initial * same * total[:, slot]
    denominator = 4 * len(_RATES) * 20**39
    if np.any(count.sum((0, 1, 2, 3, 6)) != denominator // 2):
        raise ArithmeticError("Missing observation mass")
    return count.astype(float) / float(denominator)


def _scores(x):
    action, w, votes = (np.asarray(x[k]) for k in ("action", "witness", "endpoints"))
    if (
        action.shape != (13, 13, 13, 2, 3, 5)
        or action.dtype.kind not in "biu"
        or not np.isin(action, (0, 1)).all()
    ):
        raise ValueError("Expected five binary rules for every audit triple")
    if (
        w.shape != (64, 2, 2, 2, 2)
        or w.dtype.kind != "i"
        or not np.isin(w, (-1, 0, 1)).all()
    ):
        raise ValueError("Expected one signed witness per slot")
    if (
        votes.shape != (2, 3, 64, 2, 2, 2, 2, 2, 8)
        or votes.dtype.kind not in "iuf"
        or not np.isin(votes, (-1, 0, 1)).all()
    ):
        raise ValueError("Expected eight signed reader votes at each endpoint")
    law = _events(action)
    old, fresh = np.moveaxis(votes.astype(float), -2, 0)
    groups = np.zeros((2, 16, 4, 8, 5))
    changed = np.zeros_like(groups)
    for code in (-1, 0, 1):
        # Integrate each witness separately. The eight equally weighted tool
        # and order combinations are summed within their original field.
        mask = (w == code)[..., None]

        def average(weights, values, mask=mask):
            block = (values.astype(float, copy=False) * mask).reshape(
                2, 3, 16, 8, 2, 2, 2, 8
            )
            return np.einsum(
                "phbsuq,mpfhbsk->mfqku", weights, block.mean(3), optimize=True
            )

        joint = law[:, :, :, :, code + 1]
        for t in (0, 1):
            a, b, c, d = np.moveaxis(joint[..., t, :], -2, 0)
            label = 1 - 2 * t
            groups += average(a + c, (1 + label * old) / 2)
            groups += average(b + d, (1 + label * fresh) / 2)
            changed += average(b + c, old != fresh)
    if np.any(np.abs(groups - groups[..., :1]) > changed + 1e-12):
        raise ArithmeticError("Score gap exceeds vote disagreement")
    return {"groups": groups, "changed": changed, "summary": groups.mean((1, 2))}


def verify(x, y):
    result = _scores(x)
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memowitnesscal_policy as p

    x = p.io.load(p.DEST, p.PINS[8008])
    y = p.io.load(p.file(8009, "score"), p.PINS[8009])
    result = verify(x, y)
    meta = {
        "run": 8010,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8008, 8009)],
        "layout": "Count paired actions from three 12-trial audits. Check field accuracy and within-reader disagreement against rule zero at each recheck error rate.",
    }
    if save:
        p.io.save(p.file(8010, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
