"""R7427. Held-out copy rates and a continuous reliability floor."""

import numpy as np
import rtm_repair_auditbound_policy as p

io, PINS = p.io, p.PINS
LOCK = "2b07ae5abea613d07cfedc1dae0067312f77763d957ae79c567a56f87b923a02"
COMMIT = "03201fabc0030db1e44dda47d6ba2644c974e851"
DEST = p.file(7427, "score")


def extreme(coefficients):
    a, b, c, d = coefficients
    values = [(a, 0.0), (d, 1.0)]
    for root in np.roots(
        [3 * (d - 3 * c + 3 * b - a), 6 * (c - 2 * b + a), 3 * (b - a)]
    ):
        if abs(root.imag) < 1e-10 and 0 < root.real < 1:
            v = float(root.real)
            values.append((float(p.mix(v) @ coefficients), v))
    return min(values)


def evaluate(f):
    grid = np.arange(1, 16, 2) / 16
    take = np.einsum("sejr,sbr->sbej", f["law"], f["policy"])
    coef = 0.8 + (take - 0.5) * np.array([0.30, -0.30])[:, None]
    rates = coef @ p.mix(grid).T
    minval = np.array([extreme(x) for x in coef.reshape(-1, 4)]).reshape(2, 2, 2, 2)
    mean = rates.mean((2, 3))
    useful = (coef[:, 0].min((1, 2)) >= 0.795 - 1e-10) & (mean[:, 0] >= 0.81 - 1e-12)
    return {
        "grid": grid,
        "coefficients": coef,
        "rates": rates,
        "mean": mean,
        "minimum": minval,
        "useful": useful,
        "control": np.asarray(mean[1, 0] - mean[0, 0] >= 0.005 - 1e-12),
    }


def report():
    if LOCK != PINS[7426]:
        raise ValueError("Changed risk table")
    return {
        "run": 7427,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Allocations target three/two conflicts, constrained or free, source reliability world, then copy count or copy rate. Minimum pairs score with its copy rate.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
