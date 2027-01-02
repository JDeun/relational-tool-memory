"""R5819. Refine the numerical brackets without changing the decision problem."""

import numpy as np
import rtm_failure_log_pool as pool

REG = "556ce2067b48cdf887d6080454e3def2ccd6430f"
SOURCE = "73564ec940eac8d25841c828766b6ff0c4ecba2eb29ecbbf846e8bb657973215"
DEST = pool.DEST.with_name("rtm-autoresearch-5819-failure-log-refine.json")


def decide(lo, hi, fee):
    if (
        lo.shape != hi.shape
        or lo.shape[-1:] != fee.shape
        or not np.all(lo <= hi + pool.EPS)
    ):
        raise ValueError("Invalid interval comparison")
    return np.where(fee + pool.EPS < lo, 1, np.where(fee - pool.EPS > hi, 0, -1))


def report():
    previous = pool.single.task.load(pool.DEST, SOURCE)
    old = previous["decision"]
    paid = previous["paid"]
    old_cols = np.rint(np.array(pool.single.Q) * 1000).astype(int)
    np.testing.assert_array_equal(
        old,
        decide(
            previous["lower"][:, old_cols].T, previous["upper"][:, old_cols].T, paid
        ),
    )
    n = np.arange(1, 65)
    np.testing.assert_allclose(
        paid, pool.single.risk(1, 1) + pool.single.task.FEE / n, atol=1e-13, rtol=0
    )
    grid, lower, upper = pool.solve(3000, 64)
    np.testing.assert_allclose(grid[::3], previous["grid"], rtol=0, atol=1e-15)
    if (
        (lower[:, ::3] > previous["upper"] + 1e-12)
        | (upper[:, ::3] < previous["lower"] - 1e-12)
    ).any():
        raise ArithmeticError("Incompatible value intervals")
    cols = np.rint(3000 * np.array(pool.single.Q)).astype(int)
    lo, hi = lower[:, cols].T, upper[:, cols].T
    decision = decide(lo, hi, paid)
    np.testing.assert_array_equal(decision[old >= 0], old[old >= 0])
    exact = (
        0.07499479287689506  # independent two-log integration in test_failure_log_pool
    )
    assert lo[2, 1] <= exact <= hi[2, 1]
    targets = [
        [
            pool.single.Q[i],
            int(j + 1),
            float(lo[i, j]),
            float(hi[i, j]),
            float(paid[j]),
            int(decision[i, j]),
        ]
        for i, j in zip(*np.where(old < 0), strict=True)
    ]
    return (
        {
            "run": 5819,
            "registration": REG,
            "source": SOURCE,
            "q": pool.single.Q,
            "unchanged": int((old >= 0).sum()),
            "preference": [n[row == 1].tolist() for row in decision],
            "refined": targets,
            "unresolved": int((decision == -1).sum()),
            "passed": bool((decision[old < 0] == 0).all()),
            "axes": "refined=[q,count,lower,upper,paid,decision]; lower and upper=count,grid; decision=q,count; 1 pay, 0 share, -1 unresolved",
        },
        {
            "grid": grid,
            "lower": lower,
            "upper": upper,
            "paid": paid,
            "decision": decision,
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    pool.single.task.save(DEST, *report())
