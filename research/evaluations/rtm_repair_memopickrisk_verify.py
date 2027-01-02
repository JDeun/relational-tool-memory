"""R7854. Enumerate historical audit outcomes and score observation overrides."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memocalcaudit_verify import _counts
from rtm_repair_memofieldshift_verify import _posterior
from rtm_repair_memowhichside_verify import _votes

_QUALITY = np.arange(11, 20, 2)
_HISTORY = np.array([[4, 3], [0, 1]])


def _evidence(d):
    s = np.asarray(d["support"])
    if (
        s.shape != (64, 2, 2, 2, 2, 3, 3, 2)
        or s.dtype.kind not in "iu"
        or (s < 0).any()
    ):
        raise ValueError("Invalid expression counts")
    np.testing.assert_array_equal(s[..., 0, :, :, :], s[..., 1, :, :, ::-1])
    # Inspect each observation independently, only in the canonical display.
    a, b = np.moveaxis(s[..., 0, :2, :, :].astype(np.int64).sum(-2), -1, 0)
    return abs(a - b) / np.maximum(1, a + b), np.sign(a - b)


def _audit():
    weights = np.empty((13, 45, 2, 2, 5))
    fresh = np.empty(45)
    for i in range(9):
        for j in range(5):
            # Enumerate all shared and independent rate pairs on the 21-point grid.
            fresh[5 * i + j] = 2 * _posterior(i, j)[0] - 1
    for d in range(2):
        drift = _counts(12, d, 4)
        for r in range(2):
            for column, q in enumerate(_QUALITY.tolist()):
                before = _counts(8, 30 - q if r else q, 20)
                after = _counts(4, q, 20)
                # Integer frequencies up to the final division by the total mass.
                weights[:, :, r, d, column] = [
                    [k * a * b / (4**12 * 20**12) for a in before for b in after]
                    for k in drift
                ]
    np.testing.assert_allclose(weights.sum((0, 1)), 1, atol=1e-14, rtol=0)
    return np.maximum(6 - np.arange(13), 0) / 7, fresh, weights


def _override(strength):
    past, check, mass = _audit()
    old, new = strength.reshape(-1, 2).T
    out = np.empty((2, len(old), 2, 5, 4))

    def integrate(a, b):
        choose = a[:, None, None] * past[:, None] > b[:, None, None] * check + 1e-12
        return np.einsum("ikj,kjrdq->ridq", choose, mass, optimize=True)

    out[..., 0] = integrate(old, new)
    unit = np.ones(1)
    out[..., 1] = integrate(unit, unit)
    out[..., 2] = (0.5 * old > 0.8 * new + 1e-12)[:, None, None]
    out[..., 3] = (
        old[:, None, None] * np.array([[1.0], [0.5]])
        > new[:, None, None] * (_QUALITY / 10 - 1) + 1e-12
    )
    return np.clip(out, 0.0, 1.0).reshape(2, 64, 2, 2, 2, 2, 5, 4)


def _paths(vote, majority, older):
    # Fixed h and b. Shape is regime, model, tool, probe, drift, quality, policy.
    v = vote[None, ..., None, None, :]
    learned, old, new = (v[..., k] for k in (0, 5, 6))
    prior = older[:, None]
    first = prior[..., 0]
    a, b = np.moveaxis(majority[None, None, ..., None, None, :], -1, 0)
    out = np.empty((2, 2, 64, 2, 2, 5, 9))
    out[..., :4] = learned[..., None] + prior * (old - learned)[..., None]
    out[..., 4:7] = v[..., [0, 5, 6]]
    out[..., 7] = new + first * (old - new)
    out[..., 8] = b + first * (a - b)
    return out


def _score(z, majority, older):
    votes = _votes(z["vote"], (2, 64, 2, 2, 2, 11))
    check = np.array([_QUALITY, 20 - _QUALITY])
    total = np.zeros((2, 2, 64, 2, 5, 9))
    for h, b in np.ndindex(2, 2):
        # At fixed observed versions, truth zero and truth one give opposite
        # signed rewards. The selected policy never sees the truth.
        imbalance = np.outer(_HISTORY[h], check[b]) - np.outer(
            _HISTORY[1 - h], check[1 - b]
        )
        paths = _paths(votes[:, :, :, h, b], majority[:, :, h, b], older[:, :, :, h, b])
        total += paths.sum(3) * imbalance[..., None]
    # Four tools, two probes, two truths, 80 tickets and two half-points.
    groups = 0.5 + total.reshape(2, 2, 16, 4, 2, 5, 9).sum(3) / 2560
    return {"groups": groups, "summary": groups.mean((2, 3, 4))}


def verify(d, z, x, y):
    strength, majority = _evidence(d)
    older = _override(strength)
    _check(
        {k: x[k] for k in ("strength", "older")}, {"strength": strength, "older": older}
    )
    metrics = _score(z, majority, older)
    _check({k: y[k] for k in metrics}, metrics)
    return metrics


def report(*, save=False):
    import rtm_repair_memopickrisk_policy as p

    sources = (7840, 7843, 7852, 7853)
    paths = (p.src.DEST, p.src.file(7843, "policy"), p.DEST, p.file(7853, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7854,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Reconstruct both channels' support and all 585 audit-count combinations. Weight conditional responses by the signed difference between the two possible truths.",
    }
    if save:
        p.io.save(p.file(7854, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
