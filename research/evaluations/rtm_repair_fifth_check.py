"""R6323. Independently recover conditional probabilities and count mixtures."""

import numpy as np
import rtm_repair_fifth_transfer as transfer

dep = transfer.dep
io = dep.io
PINS = dep.PINS
DEST = dep.policy.file(6323, "check")


def enumerate_counts(q):
    pmf = np.ones(1)
    for _ in range(32):
        pmf = np.convolve(pmf, np.array([1 - q, q]))
    return pmf


def maximum(priority, mass, error_mass):
    ix = np.argsort(priority.ravel(), kind="stable")
    order = priority.ravel()[ix]
    starts = np.flatnonzero(np.r_[True, np.diff(order) != 0])
    prob = np.add.reduceat(mass.ravel()[ix], starts)
    err = np.add.reduceat(error_mass.ravel()[ix], starts)
    if not (prob > 0).all():
        raise ValueError("Remove unsupported ranks first")
    cumulative = prob.cumsum()
    selected = np.diff(np.r_[0.0, cumulative**4])
    return 1 - err.sum() + 0.25 * (selected @ (err / prob))


def report():
    x = io.load(dep.policy.DEST, PINS[6316])
    z = io.load(dep.score.world.DEST, PINS[6317])
    a = io.load(dep.DEST, PINS[6321])
    b = io.load(transfer.DEST, PINS[6322])
    weights = np.stack([enumerate_counts(q) for q in dep.JOINT])
    np.testing.assert_allclose(weights, a["weight"], rtol=0, atol=1e-12)
    errors = []
    for i, j, e in np.ndindex(2, 2, 3):
        high = x["choice"][i, j, 0, ..., None] == z["high"][:, :, None, :]
        prob0 = np.where(high, 0.5, 0.125)
        w = z["law"][e] / (48 * 4)
        mass = np.stack([np.sum((1 - prob0) * w, -1), np.sum(prob0 * w, -1)], -1)
        forecast = 0.125 + 0.375 * x["confidence"][i, j, 0]

        def rule(rate, forecast=forecast):
            return np.stack(
                [(0.625 - forecast - rate) / (1 - forecast), rate / forecast], -1
            )

        for n, q in enumerate(dep.JOINT):
            residual = np.stack(
                [
                    np.sum((0.625 - prob0 - q) * w, -1),
                    np.sum(np.full_like(prob0, q) * w, -1),
                ],
                -1,
            )
            if abs(residual.sum() - (1 - a["rates"][i, j, n, 0, e]) / 0.75) > 1e-11:
                raise ValueError("Marginal drift")

            def run(rate, mass=mass, residual=residual, rule=rule):
                return maximum(rule(rate), mass, residual)

            values = {v: run(v) for v in np.unique(np.r_[dep.ESTIMATE, q])}
            seen = np.array([values[v] for v in dep.ESTIMATE])
            actual = np.array([values[1 / 16], values[q], seen @ weights[n]])
            errors.append(np.max(np.abs(actual - a["rates"][i, j, n, 3:, e])))
    if max(errors) > 1e-10:
        raise ValueError("Conditioning discrepancy", max(errors))
    for k, v in transfer.checks(a["rates"]).items():
        np.testing.assert_allclose(v, b[k], rtol=0, atol=1e-12)
    return {
        "run": 6323,
        "registration": dep.REG,
        "sources": [PINS[k] for k in (6316, 6317, 6321, 6322)],
        "layout": "Absolute maximum error per model, seed, world and simultaneous rate.",
    }, {"errors": np.asarray(errors).reshape(2, 2, 3, 4), "weights": weights}


if __name__ == "__main__":
    io.save(DEST, *report())
