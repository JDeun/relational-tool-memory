"""R6123. Independently reconstruct the routing certificate by sum interpolation."""

from fractions import Fraction as F
from itertools import pairwise

import numpy as np
import rtm_identifier_verify as replay
import rtm_repair_oracle_bound as bound

score = bound.score
data = score.data
io = data.io
PINS = data.PINS


def best_by_total(gains):
    """Check the best relaxed objective as a function of total gain, not cap."""
    n = len(gains)
    lo = F(n, 100)
    if sum(gains) < lo:
        return None
    ends = sorted(
        {lo}
        | {
            sum(min(g, t) for g in gains)
            for t in gains
            if sum(min(g, t) for g in gains) > lo
        }
    )

    def evaluate(total):
        free = list(gains)
        fixed = []
        while free:
            common = (total - sum(fixed)) / len(free)
            tight = [x for x in free if x < common]
            if not tight:
                fixed.extend([common] * len(free))
                break
            fixed.extend(tight)
            free = [x for x in free if x >= common]
        assert len(fixed) == n and sum(fixed) == total
        # Rearranged paired sample-variance test, using unnormalized sums.
        spread = sum((n * x - total) ** 2 for x in fixed)
        return ((n - 1) * total * total * n - 4 * spread) / n

    best = max(map(evaluate, ends))
    for a, b in pairwise(ends):
        v0, vh, v1 = [evaluate(t) for t in (a, (a + b) / 2, b)]
        # Parameter t runs from 0 to 1 within this interval.
        quad = 2 * (v0 + v1 - 2 * vh)
        linear = v1 - v0 - quad
        if quad < 0:
            t = -linear / (2 * quad)
            if 0 < t < 1:
                best = max(best, evaluate(a + (b - a) * t))
    return best


def verify(v, s, z):
    for c, m in np.ndindex(4, 2):
        x = v["prob"][c, m] if c < 3 else np.concatenate(v["prob"][:, m], axis=1)
        labels = v["target"][c] if c < 3 else v["target"].reshape(36, 4)
        if c < 3:
            for j, group in enumerate(score.SETS):
                low, high = x[list(group)].min(0), x[list(group)].max(0)
                ideal = np.where(labels, high, low)
                loss = np.square(ideal - labels)
                np.testing.assert_array_equal(loss, s["minLoss"][c, m, j])
                ok = (ideal >= 0.5) == labels
                np.testing.assert_array_equal(ok, s["canCorrect"][c, m, j])
                outcomes = [ok | (np.arange(4) == t) for t in range(4)]
                best = np.stack(outcomes).sum(-1).max(0)
                np.testing.assert_array_equal(best, s["after"][c, m, j])
                np.testing.assert_array_equal(
                    (ok | v["site"][c, m]).sum(-1), s["matched"][c, m, j]
                )
        rows = []
        for k, t in np.ndindex(labels.shape):
            p = [F(float(value)) for value in x[:, k, t]]
            wrong = [1 - a if labels[k, t] else a for a in p]
            rows.append([r * r - min(wrong[:4]) ** 2 for r in wrong[4:]])
        sums = [sum(col) for col in zip(*rows, strict=True)]
        idx = sums.index(min(sums))
        assert idx + 4 == z["control"][c, m]
        gain = [
            sum(r[idx] for r in rows[t : t + 4]) / 4 for t in range(0, len(rows), 4)
        ]
        result = best_by_total(gain)
        if result is None:
            assert not z["enough"][c, m] and not z["possible"][c, m]
        else:
            assert result == F(z["objective"][c, m])
            assert bool(z["possible"][c, m]) == (result > 0)
            cap = F(z["cap"][c, m])
            vector = [min(g, cap) for g in gain]
            n = len(vector)
            assert sum(vector) >= F(n, 100)
            assert result == (n + 3) * sum(vector) ** 2 - 4 * n * sum(
                t * t for t in vector
            )


def main():
    for n, mod in ((6120, data), (6121, score), (6122, bound)):
        replay.compare(mod.DEST, PINS[n], mod.report()[1])
    v, s, z = [
        io.load(mod.DEST, PINS[n])
        for n, mod in ((6120, data), (6121, score), (6122, bound))
    ]
    verify(v, s, z)
    print("Necessary gates, three sets then pooled", z["possible"].tolist())
    print(
        "Before, matched, best one-probe counts",
        [s[k].sum((0, 3)).tolist() for k in ("before", "matched", "after")],
    )


if __name__ == "__main__":
    main()
