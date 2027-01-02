"""R7510. Exact utility for one repeat call shared by two requests."""

import numpy as np
import rtm_repair_memoconflict_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7510, "score")
LOCK = "1a21e08aa0764cb07de5f335d1807bcbf9866afd6e37c6efb4ca22027b73d235"
COMMIT = "c5cee4944bae0f9e420186b8e5e657cabcb200bd"


def marginal(v, past, probe):
    # Accumulate the expected credit *mass* for each observed state on one task.
    mass = np.zeros(4)
    utility = np.zeros((3, 32, 8, 4, 5))
    for w, a, b in np.ndindex(2, 2, 2):
        state = 2 * a + b
        prob = 0.5 * (1 - past if w == a else past) * (1 - probe if w == b else probe)
        mass[state] += prob
        both = v[..., a, b, 0]
        clean = v[..., w, b, 0]
        wrong = v[..., 1 - w, b, 0]
        noisy = 0.9 * clean + 0.1 * wrong
        modes = np.stack(
            [clean, noisy, 0.5 * (both + noisy), both, v[..., a, b, 2]], -1
        )
        utility[..., state, :] += prob * (1 + (1 - 2 * w) * modes) / 2
    np.testing.assert_allclose(mass.sum(), 1, rtol=0, atol=1e-13)
    return mass, utility


def evaluate(z):
    v, pick = z["votes"], z["pick"]
    if (
        v.shape != (3, 32, 8, 2, 2, 3)
        or not np.isin(v, (-1, 0, 1)).all()
        or pick.shape != (3, 16, 8, 4, 4, 5)
        or not np.isin(pick, (0, 0.5, 1)).all()
        or not np.array_equal(z["rates"], p.RATES)
        or not np.array_equal(z["methods"], p.METHODS)
    ):
        raise ValueError("Invalid predictions, budget or rates")
    scores = np.zeros((3, 3, 5, 7))
    for j, (a, b) in enumerate(p.RATES):
        mass, u = marginal(v, a, b)
        reference = u.sum(3).mean((1, 2))
        # Baseline is both stale + probe, then only the chosen request changes.
        delta = u[..., :3] - u[..., 3:4]
        left = np.einsum("rsilm,rsilkt,k->rmt", delta[:, :16], pick, mass)
        right = np.einsum("rsikm,rsilkt,l->rmt", delta[:, 16:], 1 - pick, mass)
        scores[:, :, j, :5] = reference[:, None, 3, None] + (left + right) / (32 * 8)
        scores[:, :, j, 5:] = reference[:, None, 3:]
        np.testing.assert_allclose(
            scores[:, :, j, 1],
            0.5 * (reference[:, :3] + reference[:, 3:4]),
            atol=1e-13,
            rtol=0,
        )
    avg = scores.mean(2)
    gains = avg[..., :1] - avg[..., 1:]
    valid = (
        (gains[:, 0, 0] >= 0.01 - 1e-12)
        & (gains[:, 0, 2:4] > 1e-12).all(1)
        & (gains[:, 1:, 0] >= -1e-12).all(1)
    )
    return {
        "expected": scores,
        "means": avg,
        "gain": gains,
        "valid": valid,
        "prediction": scores[:, 0, 4, 0] - scores[:, 0, 4, 1] >= 0.01 - 1e-12,
    }


def report():
    if LOCK != PINS[7509]:
        raise ValueError("Unfrozen actions")
    return {
        "run": 7510,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Reader, perfect/noisy/half-copy repeat, rate pair and seven policies. The two tools have independent worlds and errors. Paired verification has a budget of one repeat per pair.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
