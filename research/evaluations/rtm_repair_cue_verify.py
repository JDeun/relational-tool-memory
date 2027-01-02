"""R6135. Audit each ablation directly from saved answers and intervention logs."""

from fractions import Fraction as F
from math import sqrt

import numpy as np
import rtm_identifier_verify as replay
import rtm_repair_cue_score as score

effects = score.effects
cues = effects.cues
io = score.io
PINS = score.PINS


def gate(x, fixed):
    n = len(x)
    s = sum(x)
    return (
        n >= 12
        and 20 * s >= n
        and (n + 3) * s * s > 4 * n * sum(v * v for v in x)
        and sum(fixed) >= 0
    )


def verify(v, a, raw, labels, c, e, z):
    for m, arch, g in np.ndindex(2, 2, 6):
        joint, base = ((0, 1), (8, 9))[arch]
        chosen = c["mask"][m, g]
        rows = []
        counts = np.zeros((3, 2), int)
        for k in range(36):
            items = []
            for t in range(4):
                if not chosen[k, t]:
                    continue
                y = labels[k, t]
                pj, pe = (v["prob"][m, j, k, t] for j in (joint, base))
                first = int((pj >= 0.5) == y) - int((pe >= 0.5) == y)
                own = int(raw["receipt"][m, joint, k, t] == "") - int(
                    raw["receipt"][m, base, k, t] == ""
                )
                fixed = 0 if v["buy"][m, 3, k, t] else first
                items.append((first, own, fixed, (pe - y) ** 2 - (pj - y) ** 2))
                for j, d in enumerate((first, own, fixed)):
                    if d:
                        counts[j, int(d < 0)] += 1
            if items:
                rows.append(
                    [
                        F(sum(col), len(col)) if j < 3 else sum(col) / len(col)
                        for j, col in enumerate(zip(*items, strict=True))
                    ]
                )
        np.testing.assert_array_equal(counts, e["counts"][m, :, arch, g])
        n = len(rows)
        assert n == z["pairs"][m, g]
        passed = gate([r[0] for r in rows], [r[2] for r in rows])
        assert passed == bool(z["passed"][m, arch, g])
        if n:
            for j, col in enumerate(zip(*rows, strict=True)):
                avg = sum(col) / n
                se = (
                    sqrt(sum((x - avg) ** 2 for x in col) / (n * (n - 1)))
                    if n > 1
                    else 0.0
                )
                np.testing.assert_allclose(
                    [float(avg), se],
                    [z["mean"][m, j, arch, g], z["se"][m, j, arch, g]],
                    rtol=0,
                    atol=1e-12,
                )
    for i, name in enumerate(cues.data.data.MODELS):
        vals = a[name][48:].reshape(36, 4, 10)
        np.testing.assert_array_equal(vals[..., 1], c["projection"][i])
        np.testing.assert_array_equal(
            (np.abs(vals[..., 0]) < 0.1) & ~c["mask"][i, 1], c["mask"][i, 2]
        )


def main():
    mods = ((6132, cues), (6133, effects), (6134, score))
    for n, mod in mods:
        replay.compare(mod.DEST, PINS[n], mod.report()[1])
    c, e, z = [io.load(mod.DEST, PINS[n]) for n, mod in mods]
    group = effects.group
    v = io.load(group.plan.DEST, PINS[6127])
    raw = io.load(group.actions.DEST, PINS[6128])
    labels = io.load(group.DEST, PINS[6129])["target"]
    a = io.load(cues.data.DEST, PINS[6124])
    verify(v, a, raw, labels, c, e, z)
    print("Weak distinct cases", e["cases"][:, 2], "pairs", z["pairs"][:, 2])
    print(
        "Rescued/harmed",
        e["counts"][:, 0, :, 2].tolist(),
        "gate",
        z["candidate"].tolist(),
    )


if __name__ == "__main__":
    main()
