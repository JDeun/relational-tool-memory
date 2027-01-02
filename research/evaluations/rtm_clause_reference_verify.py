"""R5986. Audit each branch and reconstruct the joint standard and target risks."""

import numpy as np
import rtm_clause_cost_audit as audit
import rtm_clause_reference_score as score
import rtm_identifier_verify as replay

d = score.d


def verify(v, r):
    np.testing.assert_array_equal(r["reference"], np.tile([0, 1], (4, 1)))
    np.testing.assert_array_equal(r["targeted"][..., 2], 0)
    # First reconstruct all counterfactual world losses conditional on each bit.
    losses = np.array([0, 100, 200, 65])
    cost = (losses[r["status"]] + 6).reshape(2, 9, 2, 4, 24, 4, 4, 4)
    ba = np.outer([-30, -10, 10, 30], [1, -1, -1, 1])
    ba = 35 + np.array([1, -1, 0])[:, None, None] * ba
    w = np.stack([np.full_like(ba, 17), 70 - ba, ba, np.full_like(ba, 13)], -1)
    by_bit = np.einsum("mabhnoft,whot->mabwn", cost, w) / (10000 * 64)
    for bit in (0, 1):
        audit.check(
            *(r[k][:, :, bit] for k in ("choice", "bit", "action", "status")),
            by_bit[:, :, bit],
        )
    same = (by_bit[:, :, 0, 0] + by_bit[:, :, 1, 1]) / 2
    opposite = (by_bit[:, :, 0, 1] + by_bit[:, :, 1, 0]) / 2
    panel = np.stack([(1 - e) * same + e * opposite for e in v["error"]], axis=2)
    err = float(np.max(abs(panel - r["pair"])))
    if not err <= 1e-12:
        raise ValueError("Reference likelihood mismatch")
    expected = panel.mean(-1)
    np.testing.assert_allclose(
        expected, r["rates"] @ np.array([0, 1, 2, 0.65]) + 0.06, rtol=0, atol=1e-12
    )
    for j, n in enumerate(v["n"]):
        np.testing.assert_allclose(
            n * r["shared"][..., j], n * expected + 0.06, rtol=0, atol=1e-11
        )
        np.testing.assert_allclose(
            n * r["local"][..., j], (n - 1) * 0.4375 + 0.12, rtol=0, atol=1e-11
        )
    for idx, avg in np.ndenumerate(expected):
        n = r["minimum"][idx]
        if n == -1:
            if avg < 0.4375 - 1e-12:
                raise ValueError("Missed a finite crossover")
        elif not (
            n >= 1
            and (n - 1) * (0.4375 - avg) <= 0.3775 + 1e-10
            and n * (0.4375 - avg) > 0.3775 + 1e-10
        ):
            raise ValueError("Nonminimal crossover")
    for i in (0, 1):
        good = True
        for j in (3, 4, 5, 6):
            diff = panel[i, j, 1] - panel[i, 0, 1]
            se = np.sqrt(((diff - diff.mean()) ** 2).sum() / 552)
            good = (
                good
                and diff.mean() >= 0.005
                and diff.mean() > 2 * se
                and r["rates"][i, 0, 1, 2] <= r["rates"][i, j, 1, 2] + 1e-12
            )
        if good != r["candidate"][i]:
            raise ValueError("Decision mismatch")
    return err


def main():
    for n, module in ((5984, score.plan), (5985, score)):
        replay.compare(module.DEST, d.PINS[n], module.report()[1])
    v = d.io.load(score.plan.DEST, d.PINS[5984])
    r = d.io.load(score.DEST, d.PINS[5985])
    err = verify(v, r)
    print(
        "Verified",
        r["status"].size,
        "reference outcomes and",
        r["minimum"].size,
        "crossings. Maximum error",
        err,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
