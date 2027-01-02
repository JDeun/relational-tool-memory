"""R6410. Optimize inspection from the posterior without seeing the true drift."""

from fractions import Fraction

import numpy as np
import rtm_repair_focus_adapt as adapt

history = adapt.history
drift = adapt.drift
score = drift.score
PINS = score.PINS
io = score.io
DEST = score.data.file(6410, "direct")


def exact_mean(n, h):
    # The majority predicts correctness with probability (461-297*r)/625.
    grid = [round(20 * float(r)) for r in drift.GRID]
    q = [461 * 20 - 297 * i for i in grid]
    weights = [m**h * (625 * 20 - m) ** (n - h) for m in q]
    return Fraction(
        sum(i * w for i, w in zip(grid, weights, strict=True)), 20 * sum(weights)
    )


def signed_mass(c, z):
    label = 1 - 2 * z["target"]
    w = z["weight"] * label
    reply = c["answers"]
    return np.stack([w @ (reply == d).T for d in (0, 1)], axis=-1)


def decision(stable, switched, mu):
    # Exact integer comparisons even when a posterior is close to a tie.
    diff = (mu.denominator - mu.numerator) * stable.astype(
        object
    ) + mu.numerator * switched.astype(object)
    utility = np.abs(diff).sum(-1)
    best = utility == utility.max(-1, keepdims=True)
    return best, np.sign(diff).astype(np.int8)


def evaluate(stable, switched, total, n, h):
    mu = exact_mean(n, h)
    mask, y = decision(stable, switched, mu)
    pick = mask / mask.sum(-1, keepdims=True)
    edge = np.array(
        [((x * y).sum(-1) * pick).sum() / total for x in (stable, switched)]
    )
    return str(mu), mask, y, 0.5 + 0.5 * edge


def report():
    c, z, _, _, _, p, _ = score.inputs()
    raw = io.load(score.DEST, PINS[6402])
    d = io.load(drift.DEST, PINS[6407])
    h = io.load(history.DEST, PINS[6408])
    a = io.load(adapt.DEST, PINS[6409])
    sign = (np.sign(p["text"]) * (1 - 2 * raw["topic"])).mean(-1)
    stable = signed_mass(c, z)
    switched = stable[d["switch"]]
    total = z["weight"].sum()
    result = {}
    direction = []
    for n in history.COUNTS:
        estimates = [evaluate(stable, switched, total, n, j) for j in range(n + 1)]
        mean, mask, y, ends = map(np.stack, zip(*estimates, strict=True))
        np.testing.assert_allclose(
            [float(Fraction(x)) for x in mean], h[f"mean{n}"], rtol=0, atol=1e-13
        )
        # Evaluate the estimated policies under the *true* population.
        blended = (1 - drift.GRID[:, None]) * ends[:, 0] + drift.GRID[:, None] * ends[
            :, 1
        ]
        direction.append((h[f"mass{n}"] * blended).sum(1))
        result.update(
            {f"exact{n}": mean, f"mask{n}": mask, f"sign{n}": y, f"ends{n}": ends}
        )
    direction = np.stack(direction)
    values = 0.61375 + 0.4275 * sign[:, :, None, None] * (direction - 0.5)
    reference = values.mean(-1).max(1)
    advantage = a["rate"][:, :, 0, :, :, 0].mean(-1) - reference[:, None]
    return {
        "run": 6410,
        "registration": drift.REG,
        "sources": [PINS[n] for n in (6376, 6378, 6400, 6402, 6407, 6408, 6409)],
        "layout": "Estimated posterior mean as exact fraction, actions and decisions per count, direction accuracy by size and true drift. Two-output scores by model, direct text reader, size and drift. Advantage compares the adaptive primary with the best single direct reader over all drifts.",
    }, {
        **result,
        "direction": direction,
        "rate": values,
        "advantage": advantage,
        "passed": advantage >= 0.01 - 1e-12,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
