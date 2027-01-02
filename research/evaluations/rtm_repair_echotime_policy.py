"""R6930. Freeze robust one-check rules for unknown cause duration."""

import numpy as np
import rtm_repair_echo_data as old
import rtm_repair_echotime_game as game

io, PINS = old.io, old.PINS
REG = "37b36bed3cf0aa26b76cdf886a0ccace6fdf1a80"
ACTIONS = tuple(
    [(0, k) for k in range(1, 10)] + [(t, k) for t in range(1, 8) for k in (8, 9)]
)
METHODS = ("stable", "uniform", "early", "timed")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-echotime-{label}.json"


DEST = file(6930, "policy")


def coefficients(law):
    # E[Y * 1(signal=z)] for each requested side. Before the probe we
    # cannot condition on z, so use its marginal times the passive mean.
    moments = np.empty((8, 23, 8, 2, 2))
    for i, (t, k) in enumerate(ACTIONS):
        p = law["mass"][:, k]
        now = law["first"][:, k].mean(0)
        mu = law["mu"]
        passive = p.mean(0)[:, None] * mu.mean(0)
        same = p.T @ mu / 2
        switched = p.T @ mu[::-1] / 2
        for j in range(8):
            moments[j, i, :t] = passive
            moments[j, i, t] = now
            for u in range(t + 1, 8):
                moments[j, i, u] = switched if t <= j < u else same
    return moments


def forecast(weak, moments):
    if not np.isfinite(weak).all() or not ((weak >= 0) & (weak <= 1)).all():
        raise ValueError("Invalid semantic probabilities")
    belief, index = np.unique(weak, return_inverse=True)
    results = []
    for p in belief:
        coef = moments @ np.array([1 - p, p])
        models = [game.solve(coef, i) for i in range(4)]
        results.append([np.stack(x) for x in zip(*models, strict=True)])
    return {
        "belief": belief,
        "index": index.reshape(weak.shape),
        **{
            k: np.stack(v)
            for k, v in zip(
                ("mass", "signed", "prior", "value"),
                zip(*results, strict=True),
                strict=True,
            )
        },
    }


def report():
    law = io.load(old.file(6926, "law"), PINS[6926])
    weak = io.load(old.file(6927, "policy"), PINS[6927])["weak"]
    return {
        "run": 6930,
        "registration": REG,
        "sources": [PINS[6926], PINS[6927]],
        "methods": METHODS,
        "actions": ACTIONS,
        "layout": "Action pairs are zero-based intervention time, R6926 action. Each belief has four rules. Signed is the marginal action probability times the conditional sign by event and signal. Before testing, both signs are identical. Column j changes after j+1 conflicts except j=7 which never changes.",
    }, forecast(weak, coefficients(law))


if __name__ == "__main__":
    io.save(DEST, *report())
