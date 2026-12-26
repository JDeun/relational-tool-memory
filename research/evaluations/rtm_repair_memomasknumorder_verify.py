"""R7908. Compare rechecking with reordering the two original records."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memopreciseaudit_verify import _policy as _audit_policy
from rtm_repair_memoreviseorder_verify import _RATES, _probability
from rtm_repair_memowhichside_verify import _votes


def _policy():
    # Reuse R7896's exact three-source audit counts. The seventh policy
    # never replaces a record, so its swap probability needs only two sources.
    base = _audit_policy()
    extra = np.zeros((5, 4, 1, 3, 2))
    for i, (a, b) in enumerate(_RATES):
        swap = _probability(a, b, 12)
        extra[i, :, 0, 0] = [1 - swap, swap]
    return {**base, "action": np.concatenate((base["action"], extra), axis=2)}


def _scores(z, x):
    """Replay 19 readers under six or seven policies independent of current votes."""
    v = _votes(z["vote"], (2, 64, 2, 2, 2, 19))
    action = np.asarray(x["action"])
    if action.shape not in ((5, 4, 6, 3, 2), (5, 4, 7, 3, 2)):
        raise ValueError("Expected six or seven independent action distributions")
    if not np.isfinite(action).all() or action.min() < -1e-12:
        raise ValueError("Invalid action probability")
    np.testing.assert_allclose(action.sum((-1, -2)), 1.0, atol=1e-12, rtol=0)
    a, b = np.asarray(x["rates"]).T[:, :, None]
    c = np.asarray(x["error"])
    signed = np.zeros((2, 2, *action.shape[:3]))
    # Marginalize the latent truth AFTER replacing one observation or
    # retaining both. Audit histories are independent of all current errors.
    for t, h, k, r in np.ndindex(2, 2, 2, 2):
        mass = (
            (a if h != t else 1 - a)
            * (b if k != t else 1 - b)
            * (c if r != t else 1 - c)
        )
        weight = (1 - 2 * t) * mass[..., None]
        for slot, (first, last) in enumerate(((h, k), (r, k), (h, r))):
            signed[first, last] += weight * action[..., slot, 0]
            signed[last, first] += weight * action[..., slot, 1]
    # A reversal also exchanges input identities. Both are equally likely,
    # so sum the two time orders for each resulting pair of observed values.
    total = v.reshape(2, 16, 4, 2, 2, 2, 19).sum((2, 3))
    points = np.einsum("mfhkz,hkerp->mferzp", total, signed, optimize=True)
    groups = 0.5 + points / 32
    return {"groups": groups, "summary": groups.mean((1, 2, 3))}


def verify(z, x, y):
    policy = _policy()
    _check({k: x[k] for k in policy}, policy)
    result = _scores(z, policy)
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memomasknumorder_policy as p

    sources = (7903, 7906, 7907)
    paths = (p.src.file(7903, "policy"), p.file(7906, "policy"), p.file(7907, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7908,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Integrate all audit decisions and independently count order changes when the recheck is ignored. Enumerate signed probabilities for each final observation pair and score 19 readers.",
    }
    if save:
        p.io.save(p.file(7908, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
