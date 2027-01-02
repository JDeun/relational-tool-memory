"""R7323. Rebuild conditionals, posterior edits, matched actions and breakouts."""

import numpy as np
import rtm_repair_peercheck_score as s
from rtm_repair_peercheck_counts import reduce_votes
from rtm_repair_reproduce import compare

io, p, PINS = s.io, s.p, s.PINS
DEST = p.file(7323, "verify")


def paths(f):
    h = np.array([[1, 1], [-1, -1], [-1, 1], [1, -1]])
    likelihood = np.stack(
        [
            (0.6 - 0.4 * r) ** np.arange(16) * (0.4 + 0.4 * r) ** np.arange(15, -1, -1)
            for r in p.LEVELS
        ]
    )
    prior = np.average(
        np.broadcast_to(p.LEVELS[:, None], (4, 16)), axis=0, weights=likelihood
    )
    np.testing.assert_allclose(prior, f["mean"], atol=1e-12, rtol=0)
    rates = np.stack(
        [prior, *[np.full(16, r) for r in (0.7, 0.25, 0.5, 0.7, 0.95)]], 1
    )[:, :, None, None]
    for w, v, b in np.ndindex(4, 2, 2):
        sign = h[w, v] * (1 - 2 * b)
        np.testing.assert_array_equal(f["matches"][:, w, v, b], sign)
        q = f["q"][:, w]
        weights = []
        for i in range(4):
            obs = 4 if h[i, v] == sign else 1
            weights.append(
                obs * (q if i < 2 else 1 - q) * (3 * rates if i == 0 else 1 - rates)
            )
        total = sum(weights)
        changed = []
        for j in range(2):
            yes = sum(x for i, x in enumerate(weights) if h[i, j] > 0)
            changed.append(h[w, j] * np.where(yes < (0.5 - 1e-12) * total, -1, 1))
        result = np.stack(changed, -1).transpose(2, 0, 3, 1, 4)
        actual = h[f["state"][:, :, w, v, b]]
        np.testing.assert_array_equal(actual[..., [0, 1, 4, 5, 6, 7], :], result)
        np.testing.assert_array_equal(
            actual[..., 2, :], np.broadcast_to(h[w], actual[..., 2, :].shape)
        )
        expected = h[w].copy()
        expected[v] *= sign
        np.testing.assert_array_equal(
            actual[..., 3, :], np.broadcast_to(expected, actual[..., 3, :].shape)
        )


def summary(a):
    diff = a[:, :, 0, :, 2] - a[:, :, 1, :, 2]
    good = diff.mean(1).min(0) >= -0.01 - 1e-12
    good &= diff.mean((0, 1)) >= 0.01 - 1e-12
    j = np.zeros((4, 7, 2), int)
    gap = np.zeros((4, 7, 2, 5))
    for e, t, m in np.ndindex(4, 7, 2):
        x = a[e, :, 0, m]
        avg = np.delete(x, t, axis=0).mean(0)[4:]
        best = np.flatnonzero(avg.max() - avg <= 1e-12)[0]
        j[e, t, m] = best
        gap[e, t, m] = x[t, 2] - x[t, [0, 1, 33, 3, 4 + best]]
    ok = gap.mean((0, 1)) >= 0.01 - 1e-12
    ok[:, 0] &= gap[..., 0].mean((0, 1)) >= 0.03 - 1e-12
    for t in range(7):
        keep = np.arange(7) != t
        good &= diff[:, keep].mean((0, 1)) > 1e-12
        ok &= gap[:, keep].mean((0, 1)) > 1e-12
    return {"gain": diff, "trust": good, "chosen": j, "gap": gap, "internal": ok}


def report():
    idx, raw, f = s.inputs()
    paths(f)
    result = reduce_votes(idx, raw, f["state"])
    result.update(summary(result["accuracy"]))
    compare(io.load(s.DEST, PINS[7322]), result)
    return {
        "run": 7323,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*s.SOURCES, 7322)],
        "layout": "Repeated convolution and marginal vote tally. Sign edits checked at all 16 counts. Acceptance by backbone and comparison.",
    }, {k: result[k] for k in ("trust", "internal")}


if __name__ == "__main__":
    io.save(DEST, *report())
