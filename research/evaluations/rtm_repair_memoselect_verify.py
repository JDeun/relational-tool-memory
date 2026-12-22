"""R7571. Recount source selection over every pair of observation errors."""

import numpy as np
import rtm_repair_memocenter_verify as center
from rtm_repair_apimemo_verify import _check

# Integer masses out of 20 per source, retaining pairing within an environment.
_RATES = ((1, 7), (2, 5), (4, 4), (5, 2), (7, 1))
_DEN = len(_RATES) * 20**2 * 2 * 512


def _expected(paths):
    points = np.zeros((2, 32, 2, 10), dtype=np.int64)
    for world, mapping, slip in np.ndindex(2, 2, 2):
        v = paths[:, :, :, mapping, mapping, slip, world]
        for left, right in _RATES:
            for prior_bad, m in enumerate((20 - left, left)):
                for last_bad, n in enumerate((20 - right, right)):
                    state = prior_bad + 4 * last_bad
                    credit = center._credit(v[..., state, :], 1 - 2 * world)
                    points += (m * n) * credit
    return points


def _contrasts(points, clean):
    delta = points[..., :1] - points[..., 1:9]
    # The exact paired style test is scale invariant. Its old effect-size
    # threshold used unweighted points, so apply all gates here in these units.
    adjusted, _ = center._paired(delta)
    language = delta.sum(1)
    keep_clean = clean[:, 0] + 0.01 >= clean[:, 4]
    passed = (
        (adjusted <= 0.05)
        & (language > 0).all(1)
        & (100 * language.sum(1) >= 2 * _DEN)
        & keep_clean[:, None]
    )
    return adjusted, passed


def _usage(r):
    w = np.asarray(r["weights"])
    if w.shape != (7, 4, 2, 1024, 3) or w.dtype.kind != "f" or not np.isfinite(w).all():
        raise ValueError("Invalid source weight trace")
    # Enumerate both displays in each language and world. The first column
    # represents a joint edit, so a unit weight there is not single-source use.
    rows = [
        i
        for i, (_, _, m, k, _, _) in enumerate(np.ndindex((32, 2, 2, 2, 2, 2)))
        if m == k
    ]
    clean = w[0, 0][:, rows]
    if (clean < 0).any() or np.max(abs(clean.astype(float).sum(-1) - 1)) > 1e-5:
        raise ValueError("Invalid mixture")
    sparse = np.count_nonzero((clean == 0).any(-1))
    only = np.count_nonzero((clean[..., 1:] == 1).any(-1))
    return sparse / 1024, only / 1024


def recount(z, raw):
    paths = z["paths"]
    for j, k in ((0, 5), (1, 4)):
        np.testing.assert_array_equal(paths[..., j, :], paths[..., ::-1, k, :])
    np.testing.assert_array_equal(paths[..., 0, :], paths[..., 3, :])
    totals = center.recount(z)
    points = _expected(paths)
    adjusted, passed = _contrasts(points, totals["function"][:, 0])
    sparse, only = np.array([_usage(r) for r in raw]).T
    return dict(
        totals,
        expected=points.sum((1, 2)) / _DEN,
        adjusted=adjusted,
        passed=passed,
        sparse=sparse,
        only=only,
    )


def verify(d, raw, z, y):
    fresh = center.decisions(d, raw)
    _check({k: z[k] for k in fresh}, fresh)
    live = np.stack([center._live(d, r) for r in raw])
    _check({"live": z["stats"][:, -2:]}, {"live": live})
    result = recount(fresh, raw)
    _check({k: y[k] for k in result}, result)
    return dict(result, live=live)


def report():
    import rtm_repair_memoselect_data as src

    io, pins = src.io, src.PINS
    d = io.load(src.DEST, pins[7566])
    raw = [io.load(src.file(n, m), pins[n]) for n, m in enumerate(src.MODELS, 7567)]
    z = io.load(src.file(7569, "policy"), pins[7569])
    y = io.load(src.file(7570, "score"), pins[7570])
    return {
        "run": 7571,
        "registration": src.REG,
        "sources": [pins[n] for n in range(7566, 7571)],
        "layout": "Replay ten choices in seven conditions. Enumerate both record errors in five environments with integer mass. Check sixteen paired tests, clean loss, weight sparsity and live replay.",
    }, verify(d, raw, z, y)


if __name__ == "__main__":
    import rtm_repair_memoselect_data as src

    src.io.save(src.file(7571, "verify"), *report())
