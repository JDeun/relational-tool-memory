"""R7977. Compare like-for-like ablations on the same action histories."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofactor_verify import _values
from rtm_repair_memoseparaterefresh_verify import _test

_PAIRS = np.array([[0, 9, 8, 10], [0, 14, 8, 11], [0, 15, 8, 12], [0, 16, 8, 13]])
# Rows are full internal, ablated internal, full ridge, ablated ridge.
# The last column uses the change in the between-reader gap F - A.
_CONTRAST = np.array(
    [[1, 0, 1, 0, 1], [-1, 0, 0, 1, -1], [0, 1, -1, 0, -1], [0, -1, 0, -1, 1]]
)


def _replay(b, c):
    exact = _values(b["groups"], (2, 16, 5, 17, 7))
    noisy = _values(c["groups"], (2, 16, 5, 4, 17, 7))
    # Keep the action fixed across all four readers. Take differences
    # within each original rate before marginalizing over that rate.
    rows = []
    for scores in (exact[..., 6], exact[..., 1], exact[..., 0], noisy[..., 0].mean(3)):
        rows.append((scores[..., _PAIRS] @ _CONTRAST).mean(2))
    contrasts = np.stack(rows, axis=2)
    i, d, full, ablated, diff = np.moveaxis(contrasts, -1, 0)
    np.testing.assert_allclose(diff, i - d, atol=1e-12, rtol=0)
    np.testing.assert_allclose(diff, full - ablated, atol=1e-12, rtol=0)
    # One Holm family spanning both models and all sixteen comparisons.
    _, adjusted, _ = _test(diff.reshape(2, 16, 16), 0.0)
    joint = diff[:, :, 2, 3]
    omit = np.stack([np.delete(joint, k, axis=1).mean(1) for k in range(16)], axis=1)
    return {
        "contrasts": contrasts,
        "summary": contrasts.mean(1),
        "adjusted": adjusted.reshape(2, 4, 4),
        "omit": omit,
    }


def verify(b, c, x, y):
    np.testing.assert_array_equal(x["pairs"], _PAIRS, err_msg="pairs")
    result = _replay(b, c)
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memotransferaccept_policy as noisy
    import rtm_repair_memotransfergap_policy as p

    sources = (7970, 7973, 7975, 7976)
    paths = (
        p.src.file(7970, "score"),
        noisy.file(7973, "score"),
        p.file(7975, "policy"),
        p.file(7976, "score"),
    )
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7977,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Independently reconstruct fixed ablation pairs, action-specific differences and all 32 adjusted tests. Omit each field from the exact learned joint effect in turn.",
    }
    if save:
        p.io.save(p.file(7977, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
