"""R6442. Tight upper bounds with one shared sign and with query routing."""

import numpy as np
import rtm_repair_source_mass as src

io = src.io
PINS = src.PINS
DEST = src.file(6442, "bound")


def absolute(x, p, y, q):
    # Weighted mean |X-Y| by cumulative mass and first moment.
    order = y.argsort()
    y = y[order]
    q = q[order]
    k = np.searchsorted(y, x)
    w = np.r_[0.0, np.cumsum(q)]
    total = np.r_[0.0, np.cumsum(q * y)]
    return p @ (x * (2 * w[k] - w[-1]) + total[-1] - 2 * total[k])


def bound(mass, delta, sign):
    use = mass > 0
    p = mass[use]
    x = delta[use] / p
    same = absolute(x, p, x, p) / 2
    other = absolute(x, p, -x, p) / 2
    return np.array([same, other, max(same, other), abs(delta).sum(), delta @ sign])


def report():
    w = io.load(src.DEST, PINS[6441])
    edges = np.stack(
        [bound(m, d, w["sign"]) for m, d in zip(w["mass"], w["delta"], strict=True)]
    )
    rate = 0.61375 + 0.21375 * edges
    gain = rate[:, 4] - rate[:, 2]
    return {
        "run": 6442,
        "registration": src.REG,
        "source": PINS[6441],
        "columns": (
            "sameResponse",
            "opposedResponse",
            "bestShared",
            "optimalRoute",
            "fixedDirectionRoute",
        ),
        "layout": "Rows are drift groups. Perfect focus on both sides. Only the last column uses the frozen direction without knowledge of evaluation drift.",
    }, {
        "edge": edges,
        "rate": rate,
        "gain": gain,
        "advance": np.array((gain >= 0.01 - 1e-12).all()),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
