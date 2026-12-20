"""R6326. Verify count laws by recurrence and recompute the policy values directly."""

import numpy as np
import rtm_repair_fifth_budget as budget
import rtm_repair_fifth_check as audit

switch = budget.switch
dep = budget.dep
PINS = budget.PINS
io = budget.io
DEST = dep.policy.file(6326, "confirm")


def recursion(n, q):
    dist = np.ones((1, 1))
    for _ in range(n):
        result = np.zeros(np.array(dist.shape) + 1)
        result[1:, :-1] += (0.375 + q) * dist
        result[:-1, :-1] += (0.625 - 2 * q) * dist
        result[:-1, 1:] += q * dist
        dist = result
    return dist


def verify_sizes(t):
    for n, q in enumerate(t["rates"]):
        matrix = recursion(32, q)
        a, _, c = t["counts"].T
        np.testing.assert_allclose(matrix[a, c], t["weights"][n], atol=1e-13, rtol=0)
        np.testing.assert_allclose(
            matrix.sum(0), audit.enumerate_counts(q), atol=1e-13, rtol=0
        )
        np.testing.assert_allclose(
            matrix[a, c] @ t["conditional"].T,
            t["probability"][:, n],
            atol=1e-12,
            rtol=0,
        )
    np.testing.assert_allclose(t["probability"][:, 1], 0.05, atol=1e-12, rtol=0)
    for idx, stat in enumerate((c, t["weights"][3] / t["weights"][1])):
        ordered = np.argsort(stat)
        if (np.diff(t["conditional"][idx, ordered]) < 0).any():
            raise ValueError("Likelihood order")


def report():
    t = io.load(switch.DEST, PINS[6324])
    b = io.load(budget.DEST, PINS[6325])
    x = io.load(dep.policy.DEST, PINS[6316])
    z = io.load(dep.score.world.DEST, PINS[6317])
    verify_sizes(t)
    errors = np.zeros((2, 2, 3, 8))
    for i, j, e in np.ndindex(2, 2, 3):
        choice = x["choice"][i, j, 0]
        risk = choice[..., None] == z["high"][:, :, None, :]
        prob = np.where(risk, 0.5, 0.125)
        weight = z["law"][e] / 192
        mass = np.stack([(weight * (1 - prob)).sum(-1), (weight * prob).sum(-1)], -1)
        p = x["confidence"][i, j, 0]
        for m, q in enumerate(t["rates"]):
            loss = np.stack(
                [
                    (weight * (0.625 - prob - q)).sum(-1),
                    np.broadcast_to(weight.sum(-1) * q, prob.shape[:-1]),
                ],
                -1,
            )
            low, high = [
                audit.maximum(dep.posterior(p, c), mass, loss) for c in (1 / 16, 1 / 8)
            ]
            vals = np.r_[low, high, low + (high - low) * t["probability"][:, m]]
            errors[i, j, e, m] = abs(vals - b["values"][i, j, m, :, e]).max()
    if errors.max() > 1e-10:
        raise ValueError("Rate mismatch")
    prior = io.load(dep.DEST, PINS[6321])
    for n in (0, 1):
        avg = b["average"]
        v = avg[:, :, :, n + 2]
        base = avg[:, :, :, 0]
        diff = v - base
        random = prior["rates"][:, :, 0, 0].mean(-1)
        checks = np.stack(
            [
                diff[:, :, 3] >= 0.005,
                diff[:, :, 1] >= -0.002,
                v[:, :, :4].min(-1) >= random,
                diff[:, :, :4].mean(-1) >= 0.002,
                diff[:, :, 4:].mean(-1) > 0,
                v[:, :, 4:].min(-1) >= random,
            ],
            -1,
        )
        np.testing.assert_array_equal(checks, b["checks"][:, :, n])
        np.testing.assert_array_equal(checks.all(-1), b["passed"][:, :, n])
    return {
        "run": 6326,
        "registration": switch.REG,
        "sources": [PINS[i] for i in (6316, 6317, 6321, 6324, 6325)],
        "layout": "Maximum absolute error across routing rules by model, seed, world, rate.",
    }, {"errors": errors}


if __name__ == "__main__":
    io.save(DEST, *report())
