"""R6004. Reconstruct paired signs, exact tails, costs and adoption decisions."""

from math import comb

import numpy as np
import rtm_clause_cost_audit as cost
import rtm_identifier_verify as replay
import rtm_polar_score as s

p = s.plan
d = p.d


def verify(v, r):
    idx = np.argsort(p.base.mix())
    np.testing.assert_array_equal(r["choice"], np.take(v["decisions"], idx, axis=5))
    for j in (0, 1):
        z = np.take(v["words"][j], idx, axis=1)
        np.testing.assert_array_equal(z[..., 0], 1 - 2 * j)
        np.testing.assert_array_equal(z[..., 1], np.tile([1, -1], (2, 48)))
    errs = []
    for j, b in np.ndindex(2, 2):
        errs.append(
            cost.check(
                *(r[k][:, j, b] for k in ("choice", "bit", "action", "status", "pair"))
            )
        )
    # Reorient all four surface orderings, keeping one vote per situation.
    x = np.take(v["axes"], idx, axis=4)
    fields = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    oriented = x.reshape(2, 2, 2, 3, 24, 4, 2) * fields
    np.testing.assert_allclose(
        oriented, np.repeat(oriented[..., :1, :], 4, axis=-2), atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        oriented[:, 0, ..., 0], oriented[:, 1, ..., 0], atol=1e-12, rtol=0
    )
    for i, m in np.ndindex(2, 3):
        x, y = oriented[i, :, :, m, :, :, 1].mean(-1).reshape(2, 48)
        np.testing.assert_allclose(r["event"][i, :, m], [x, y], atol=1e-12, rtol=0)
        n = int((x * y < 0).sum())
        k = int(((x < 0) & (y > 0)).sum())
        alt = sum(comb(n, j) for j in range(k + 1)) / 2**n
        np.testing.assert_equal(r["p"][i, m], alt)
        if m == 0:
            success = alt < 0.025 and (x > 0).sum() - (y > 0).sum() >= 12
            if success != r["confirmed"][i]:
                raise ValueError("Paired prediction mismatch")
    for i in (0, 1):
        passed = True
        for c in (1, 2, 6):
            gap = (r["pair"][i, :, :, c] - r["pair"][i, :, :, 0]).sum(0) / 2
            a = gap[:, 0].ravel()
            err = np.linalg.norm(a - a.mean()) / np.sqrt(47 * 48)
            passed = passed and a.mean() >= 0.005 and a.mean() > 2 * err
            passed = passed and gap[:, 1:].mean((0, 2)).min() >= -0.005 - 1e-12
            passed = (
                passed
                and r["freq"][i, :, :, c, 0, :, 2].mean() + 1e-12
                >= r["freq"][i, :, :, 0, 0, :, 2].mean()
            )
        if passed != r["keep"][i]:
            raise ValueError("Adoption mismatch")
    return max(errs)


def main():
    for n, mod in ((5999, p.text), (6002, p), (6003, s)):
        replay.compare(mod.DEST, d.PINS[n], mod.report()[1])
    v = d.io.load(p.DEST, d.PINS[6002])
    r = d.io.load(s.DEST, d.PINS[6003])
    print(
        "Verified",
        r["status"].size,
        "outcomes, maximum cost difference",
        verify(v, r),
        "paired hits",
        r["eventHits"][:, :, 0].tolist(),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
