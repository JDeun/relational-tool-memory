"""R8135. Bound unavoidable expected excess log loss with incomplete provenance."""

from itertools import product

import numpy as np
import rtm_repair_memooriginbound_policy as p

io, PINS = p.io, p.PINS
LOCK = "1d4e4972dd5482727518684254109c434bcfb8d01fbc3c7490dfe40af784f731"
COMMIT = "be744e4f55722146a52ed4c20a9d5221cf686858"
DEST = p.file(8135, "score")


def events():
    # Keep the four possible latent states as the innermost axis.
    rows = np.array(list(product((0, 1), repeat=6)))
    flag, observed, state = np.split(rows, 3, axis=1)
    prior = np.where(state, 1 / 4, 3 / 4).prod(1) / 4
    rate = np.where(flag[:, None, :] == np.arange(2)[None, :, None], 1 / 16, 7 / 16)
    mass = np.where((observed != state)[:, None, :], rate, 1 - rate).prod(2)
    return (mass * prior[:, None]).T


def kl(a, b):
    return (a * np.log(a / b)).sum(-1)


def risk(belief):
    if (
        belief.ndim != 2
        or belief.shape[1] != 3
        or not ((belief >= 0) & (belief <= 1)).all()
    ):
        raise ValueError("Expected shared probability and two conditional orientations")
    law = events()
    risks = np.empty((len(belief), 2))
    for i in range(0, len(belief), 4096):
        x = belief[i : i + 4096]
        w = np.column_stack((1 - x[:, 0], x[:, 0]))
        orient = x[:, 1:, None]
        cond = (1 - orient) * law[0] + orient * law[1]
        # Mix JOINT laws before conditioning on current public observations.
        mixed = (w[..., None] * cond).sum(1, keepdims=True)
        full = kl(cond, mixed)
        public = kl(
            cond.reshape(-1, 2, 16, 4).sum(-1), mixed.reshape(-1, 1, 16, 4).sum(-1)
        )
        risks[i : i + len(x)] = 2 * w * (full - public)
    if (
        not np.isfinite(risks).all()
        or risks.min() < -1e-12
        or risks.max() > 2 / np.e + 1e-12
    ):
        raise ValueError("Outside KL bounds")
    return risks


def intervals(loss):
    if loss.shape != (3, p.N, 2):
        raise ValueError("Unexpected sample count")
    estimate = loss.mean(1)
    estimate = np.column_stack((estimate, estimate.mean(1)))
    radius = (2 / np.e) * np.sqrt(np.log(2 * estimate.size / 0.05) / (2 * p.N))
    band = estimate[..., None] + radius * np.array([-1, 1])
    return {
        "estimate": estimate,
        "radius": np.array(radius),
        "band": band,
        "lowerExceeds": band[:, 2, 0] > 0.01,
        "bothPass": (band[:, :2, 1] <= 0.01).all(1),
    }


def report():
    if PINS[8134] != LOCK:
        raise ValueError("Expected a fixed calibration design")
    h = io.load(p.DEST, LOCK)
    loss = np.stack([risk(b) for b in h["belief"]])
    return {
        "run": 8135,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "budgets": p.K,
        "layout": "Excess nats under independent and shared provenance and their equal-prior average. KL chain rule integrates all current events for the first reporter. Bonferroni Hoeffding bands for nine estimates, simultaneous confidence at least 95 percent.",
    }, dict(weighted=loss, **intervals(loss))


if __name__ == "__main__":
    io.save(DEST, *report())
