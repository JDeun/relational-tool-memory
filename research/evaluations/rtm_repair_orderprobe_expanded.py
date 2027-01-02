"""R6669. Give the direct envelope access to all residual strengths."""

import numpy as np
import rtm_repair_orderprobe_frontier as f
import rtm_repair_orderprobe_strength as sweep

data = f.data
io = data.io
PINS = data.PINS
DEST = data.file(6669, "expanded")


def solve(menu, limit):
    risk = menu[:, 1]
    reward = menu[:, 0]
    score, i, j, a, price = f.best(risk, reward, limit)
    actual = risk[i] * (1 - a) + risk[j] * a
    realized = reward[i] * (1 - a) + reward[j] * a
    upper = (reward - price * risk).max() + price * limit
    if (
        actual > limit + 1.0e-12
        or price < 0
        or abs(realized - score) > 1.0e-12
        or abs(score - upper) > 1.0e-12
    ):
        raise ArithmeticError("Frontier certificate failed")
    return score, i, j, a, price, actual, upper


def report():
    old = io.load(f.grid.DEST, PINS[6663])
    prior = io.load(f.DEST, PINS[6664])
    extra = io.load(sweep.DEST, PINS[6668])
    out = np.empty((*prior["score"].shape, 7))
    for idx in np.ndindex(prior["score"].shape):
        cell = idx[:-2]
        n = 26 if idx[-1] else 1
        menu = np.concatenate(
            [
                f.menu(old["point"][cell], idx[-1]),
                extra["point"][cell][..., :n, :].reshape(-1, 2),
            ]
        )
        out[idx] = solve(menu, prior["limit"][idx[:-1]])
    if (out[..., 0] < prior["score"] - 1.0e-12).any():
        raise ValueError("Weaker superset")
    return {
        "run": 6669,
        "registration": sweep.REG,
        "sources": [PINS[n] for n in (6663, 6664, 6668)],
        "layout": "Reward, two endpoint indices, second weight, price, realized loss and dual upper bound. Menu lists R6664 choices first, then linear and tanh in multiplier-major, threshold-minor order. Same eligibility as R6664.",
    }, {
        "certificate": out,
        "gain": out[..., 0] - prior["score"],
        "gap": prior["candidate"][..., 0, None, None] - out[..., 0],
        "eligible": prior["eligible"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
