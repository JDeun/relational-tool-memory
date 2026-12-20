"""R6091. Recompute inspection positions and mistake ceilings without receipts."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_repair_conflict_score as score

plan = score.plan
PINS = score.PINS
io = score.io


def verify(v, z, target):
    for a in (*v.values(), *z.values()):
        if a.ndim >= 2 and a.shape[:2] == (2, 3):
            np.testing.assert_array_equal(a[:, 0], a[:, 2])
    for i, m, k in np.ndindex(2, 3, 12):
        p = v["prob"][i, m, :, k]
        base = [min(range(4), key=lambda r, row=row: abs(row[r] - 0.5)) for row in p]
        conflict = [r for r in range(4) if (p[0, r] >= 0.5) != (p[1, r] >= 0.5)]
        conflict_pick = (
            max(conflict, key=lambda r: abs(p[0, r] - p[1, r])) if conflict else base[0]
        )
        for j, chosen in enumerate(base + [conflict_pick]):
            np.testing.assert_array_equal(
                np.flatnonzero(v["buy"][i, m, j, k]), [chosen]
            )
            good = (p >= 0.5) == target[k]
            good[:, chosen] = True
            np.testing.assert_array_equal(good, z["exact"][i, m, :, j, k])
    errors = ((v["prob"] >= 0.5) != target).sum(-1)
    maximum = 48 - np.maximum(0, errors - 1).sum(-1)
    np.testing.assert_array_equal(maximum, z["bound"])
    if np.any(z["correct"] > maximum[..., None]):
        raise ValueError("Exceeded one-check upper bound")
    np.testing.assert_array_equal(
        z["useful"] - z["harmful"], z["before"][:, :, 0] - z["before"][:, :, 1]
    )
    gain = z["exact"][:, :2, 0, 3].sum((-1, -2)) - z["exact"][:, :2, 0, 0].sum((-1, -2))
    np.testing.assert_array_equal(
        (gain.min(1) >= 0) & (gain.max(1) > 0), z["candidate"]
    )


def main():
    for n, mod in ((6089, plan), (6090, score)):
        replay.compare(mod.DEST, PINS[n], mod.report()[1])
    v = io.load(plan.DEST, PINS[6089])
    z = io.load(score.DEST, PINS[6090])
    verify(v, z, score.data.schedule()[12:] < 2)
    print(
        "Verified",
        z["probe"].size,
        "checks and",
        z["exact"].size,
        "repairs. Candidate",
        z["candidate"],
    )


if __name__ == "__main__":
    main()
