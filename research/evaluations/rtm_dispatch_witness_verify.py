"""R5975. Verify minimax certificates, standard interventions and group break-even points."""

import numpy as np
import rtm_dispatch_verify as counter
import rtm_dispatch_witness_score as score
import rtm_identifier_verify as replay

plan = score.plan
d = score.d


def certify(cert, v, r):
    bits, outcomes = counter.counterfactuals()
    status = outcomes[:, :, :, 0]
    fee = np.array([0, 6, 6, 6])
    losses = np.array([0, 100, 200, 65])
    states = np.arange(4)
    for f in range(4):
        rows = []
        for k, a, b in score.p.STEPS:
            action = np.where(bits[f, k], b, a)
            rows.append(fee[k] + losses[status[f, states, action]])
        np.testing.assert_array_equal(cert["cost100"][f], rows)
        expected = np.array(rows) @ np.array([17, 35, 35, 13])
        if expected.min() != cert["bound10000"][f]:
            raise ValueError("Incorrect lower bound")
        k, a, b = cert["winner"][f]
        risks = fee[k] + losses[status[f, states, np.where(bits[f, k], b, a)]]
        if risks[1] != risks[2] or risks @ [17, 35, 35, 13] != expected.min():
            raise ValueError("No symmetric attaining policy")
    np.testing.assert_array_equal(r["reference"], np.tile([0, 1], (4, 1)))
    np.testing.assert_array_equal(r["targeted"][..., 2], 0)
    check = np.zeros_like(r["pair"])
    for f in range(4):
        k, a, b = np.moveaxis(r["choice"][..., f, :], -1, 0)
        expected = bits[f, k]
        action = np.where(expected, b[..., None], a[..., None])
        y = outcomes[f, states, action, np.repeat(np.arange(24), 2)[:, None]]
        for key, x in (("bit", expected), ("action", action), ("status", y)):
            np.testing.assert_array_equal(x, r[key][..., f, :])
        c = fee[k][..., None] + losses[y]
        # Average the two equally likely reference readings first. Conditional
        # agreement weights are integers over 1400 when error is in percent.
        for j, pct in enumerate((0, 10, 25, 50, 90)):
            for branch in (0, 1):
                error = pct if branch == 0 else 100 - pct
                hits = np.array([1, 5, 9, 13])
                correct = hits * (100 - error) + (14 - hits) * error
                ba = 70 * np.where(
                    np.arange(48) % 2, 1400 - correct[:, None], correct[:, None]
                )
                w = np.stack(
                    [np.full_like(ba, 23800), 98000 - ba, ba, np.full_like(ba, 18200)],
                    -1,
                )
                cost = (c[:, :, branch] * w).sum((-1, 2))
                check[:, :, j] += cost.reshape(2, 9, 24, 2).sum(-1) / (
                    140000 * 100 * 4 * 2 * 2 * 4
                )
    err = float(np.max(abs(check - r["pair"])))
    if not err <= 1e-12:
        raise ValueError("Reference mixture mismatch")
    mean = check.mean(-1)
    for j, n in enumerate(v["n"]):
        np.testing.assert_allclose(
            r["shared"][..., j] * n, mean * n + 0.06, atol=1e-11, rtol=0
        )
        np.testing.assert_allclose(
            r["local"][..., j] * n, (n - 1) * 0.4375 + 0.12, atol=1e-11, rtol=0
        )
    for index, avg in np.ndenumerate(mean):
        n = r["minimum"][index]
        if n == -1:
            if avg < 0.4375 - 1e-12:
                raise ValueError("Missed a finite crossover")
        elif not (
            n >= 1
            and (n - 1) * (0.4375 - avg) <= 0.3775 + 1e-11
            and n * (0.4375 - avg) > 0.3775 + 1e-11
        ):
            raise ValueError("Nonminimal crossover")
    return err


def main():
    for n, module in ((5972, plan.mirror), (5973, plan), (5974, score)):
        replay.compare(module.DEST, d.PINS[n], module.report()[1])
    r = d.io.load(score.DEST, d.PINS[5974])
    v = d.io.load(plan.DEST, d.PINS[5973])
    cert = d.io.load(plan.mirror.DEST, d.PINS[5972])
    err = certify(cert, v, r)
    print(
        "Verified",
        r["status"].size,
        "branch outcomes,",
        r["minimum"].size,
        "crossings and",
        r["pair"].size,
        "pair costs. Maximum error",
        err,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
