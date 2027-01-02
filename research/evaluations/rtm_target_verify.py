"""R5998. Replay two new cohorts and check assignment counts by independent subset sums."""

from collections import Counter
from math import comb

import numpy as np
import rtm_clause_cost_audit as audit
import rtm_identifier_verify as replay
import rtm_target_score as s

p = s.plan
d = p.d


def distribution(row, k):
    # Descending iteration adds one labeled item at a time, including duplicates.
    groups = [Counter() for _ in range(k + 1)]
    groups[0][0] = 1
    for x in row:
        for n in range(k, 0, -1):
            groups[n].update({a + int(x): b for a, b in groups[n - 1].items()})
    np.testing.assert_equal(sum(groups[k].values()), comb(len(row), k))
    return groups[k]


def verify(v, r):
    idx = np.argsort(p.mix())
    np.testing.assert_array_equal(r["choice"], np.take(v["decisions"], idx, axis=4))
    gaps = []
    for b in range(2):
        gaps.append(
            audit.check(
                *(r[k][:, b] for k in ("choice", "bit", "action", "status", "pair"))
            )
        )
    old = d.io.load(p.old.DEST, d.PINS[5990])
    for i in range(2):
        rows = []
        low, high = old["reliability"][i, 1]
        for j in range(2):
            axes = v["axes"][i, j]
            conflict = np.any(np.sign(axes[1]) != np.sign(axes[2]), axis=-1)
            np.testing.assert_array_equal(
                conflict[idx], np.repeat(~r["agree"][i, j], 4)
            )
            for h in range(4):
                slope = (-6, -2, 2, 6)[h] / 7
                expected = 0.5 + slope * np.sign(axes[0].prod(-1)) * (
                    np.where(conflict, low, high) - 0.5
                )
                np.testing.assert_allclose(
                    v["sender"][i, j, 0, h], expected, atol=1e-12, rtol=0
                )
            a = r["pair"][i, j]
            diff = a[2] - a[1]
            k = int(conflict.sum() // 4)
            rows.append(distribution(np.rint(diff[0] * 640000).astype(int), k))
            mean = a[1].mean(-1) + k / 24 * diff.mean(-1)
            np.testing.assert_allclose(
                mean, r["groupCost"][i, j, 9], rtol=0, atol=1e-12
            )
        base = r["pair"][i]
        target = round(float((base[:, 0, 0] - base[:, 1, 0]).sum()) * 640000)
        n = sum(
            m * u
            for x, m in rows[0].items()
            for y, u in rows[1].items()
            if x + y <= target
        )
        total = sum(rows[0].values()) * sum(rows[1].values())
        np.testing.assert_equal([n, total], r["tail"][i].tolist())
        accept = n / total < 0.025
        for c in (3, 5, 9):
            saving = r["cost"][i, c] - r["cost"][i, 0]
            accept = accept and saving[0] >= 0.005 and min(saving[1:]) >= -0.005 - 1e-12
            accept = accept and r["rates"][i, c, 0, 2] + 1e-12 >= r["rates"][i, 0, 0, 2]
            if c != 9:
                paired = (base[:, c, 0] - base[:, 0, 0]).ravel()
                se = np.linalg.norm(paired - paired.mean()) / np.sqrt(48 * 47)
                accept = accept and saving[0] > 2 * se
        if accept != r["keep"][i]:
            raise ValueError("Wrong adoption status")
    return max(gaps)


def breakdown(v, r):
    """Post hoc diagnostic only. Count situations once, using the canonical order."""
    out = []
    for i in range(2):
        for b in range(2):
            x = np.take(v["axes"][i, b], np.argsort(p.mix()), axis=1)[:, ::4]
            if np.any(x == 0):
                raise ValueError("Tie in role or event")
            correct = x.prod(-1) > 0
            np.testing.assert_array_equal(
                r["correct"][i, b], np.repeat(correct, 4, axis=-1)
            )
            agree = r["agree"][i, b]
            out.append(
                [
                    *(x[0] > 0).sum(0),
                    ((x[0] < 0).all(-1)).sum(),
                    agree.sum(),
                    (agree & ~correct.any(0)).sum(),
                    correct[0, ~agree].sum(),
                ]
            )
    return np.array(out)


def main():
    for n, mod in ((5993, p.text), (5996, p), (5997, s)):
        replay.compare(mod.DEST, d.PINS[n], mod.report()[1])
    v = d.io.load(p.DEST, d.PINS[5996])
    r = d.io.load(s.DEST, d.PINS[5997])
    err = verify(v, r)
    print(
        "Role, event, two errors, agree, shared miss, correct in conflict",
        breakdown(v, r).tolist(),
    )
    print(
        "Checked",
        r["status"].size,
        "outcomes and rank counts",
        r["tail"].tolist(),
        "max cost gap",
        err,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
