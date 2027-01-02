"""R6018. Fixed-action break-even rates for two direct competing predictions."""

import numpy as np
import rtm_doubt_score as test
import rtm_patch_weights as independent

d = test.d
DEST = d.file(6018, "doubt-boundary")


def evaluate(status, switch, error):
    w = independent.weights(switch, error)
    total = np.zeros((2, 2, 48))
    loss = np.array([0.0, 1.0, 2.0, 0.65])
    for bit, h, j, state in np.ndindex(2, 4, 4, 4):
        y = status[:, 2:4, :, bit, h, j::4, :, state].reshape(2, 2, 48, 4)
        total += loss[y].sum(-1) * w[bit, h, j, state] / 64
    return total[:, 1] - total[:, 0]


def crossing(a, b):
    if not np.isfinite([a, b]).all() or a * b >= 0:
        raise ValueError("No unique interior crossing")
    return a / (a - b)


def report():
    raw = d.io.load(test.DEST, d.PINS[6016])
    status = raw["status"]
    z = np.stack([evaluate(status, a, b) for a, b in np.ndindex(2, 2)], 1).reshape(
        2, 2, 2, 48
    )

    def gain(s, e):
        return np.einsum("mijn,i,j->mn", z, [1 - s, s], [1 - e, e])

    for j, (a, b, flip) in enumerate(test.CASES):
        if not flip:
            np.testing.assert_allclose(
                gain(a, b),
                raw["pair"][:, 3, j] - raw["pair"][:, 2, j],
                atol=1e-12,
                rtol=0,
            )
    slopes = np.stack(
        [
            np.stack([gain(*point).mean(-1) for point in line], 1)
            for line in (((0, 0.25), (1, 0.25)), ((0.25, 0), (0.25, 1)))
        ],
        axis=1,
    )
    roots = np.array([[crossing(*row) for row in model] for model in slopes])
    error = []
    for i, j in np.ndindex(2, 2):
        a, b = (roots[i, j], 0.25) if j == 0 else (0.25, roots[i, j])
        error.append(abs(evaluate(status, a, b)[i].mean()))
    if max(error) > 1e-12:
        raise ArithmeticError("Observed cost crossover mismatch")
    return {
        "run": 6018,
        "postHoc": True,
        "registration": test.plan.feed.REG,
        "source": d.PINS[6016],
        "axes": "Endpoints: model, varying role displacement or probe error with other rate 25%, low/high endpoint. Savings are reference alone minus direct combination. All decisions frozen at R6015.",
    }, {
        "gain": z,
        "endpoints": slopes,
        "crossing": roots,
        "residual": np.array(error).reshape(2, 2),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())
