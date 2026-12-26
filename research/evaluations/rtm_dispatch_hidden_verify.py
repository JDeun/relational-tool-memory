"""R5971. Verify hidden-state probe normal equations and independently score repairs."""

import numpy as np
import rtm_dispatch_hidden_score as job
import rtm_dispatch_transfer_verify as prior

h = job.h
d = h.d


def verify(x, dual, score, sign):
    design = x[:40].reshape(20, 2, -1)
    mat = design[:, 0] - design[:, 1]
    w = dual @ mat
    residual = (mat @ w - 2 * sign) @ mat + 0.25 * w
    err = max(np.max(abs(residual)), np.max(abs(x @ w - score)))
    if not np.isfinite(err) or err > 1e-10:
        raise ArithmeticError("Not the paired ridge optimum")
    return float(err)


def main():
    for n, mod in ((5969, h), (5970, job)):
        prior.replay.compare(mod.DEST, d.PINS[n], mod.report()[1])
    plan = d.io.load(h.DEST, d.PINS[5969])
    cost = d.io.load(job.DEST, d.PINS[5970])
    checks = []
    for i in (0, 1):
        v, off = h.load(i)
        for j, s in enumerate([1, -1, 1]):
            for k, z in enumerate(h.blocks(v, off, j)):
                np.testing.assert_allclose(z[:40].mean(0), 0, atol=1e-12)
                np.testing.assert_allclose(np.sum(z[:40] ** 2), 40, atol=1e-12)
                checks.append(
                    verify(z, plan["dual"][i, j, k], plan["margins"][i, k, j % 2], s)
                )
    old = d.io.load(d.DEST, d.PINS[5966])
    for k in ("margins", "scale", "validation", "decisions", "prob", "sender"):
        np.testing.assert_array_equal(plan[k][:, 4:7], old[k][:, [0, 4, 6]])
    err = prior.check(plan, cost, job.CONTROLS)
    np.testing.assert_array_equal(cost["prediction"], cost["delta"][:, 4, 0] >= 0.01)
    print(
        "Checked",
        len(checks),
        "paired fits, max residual",
        max(checks),
        "and",
        cost["status"].size,
        "outcomes with max risk error",
        err,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
