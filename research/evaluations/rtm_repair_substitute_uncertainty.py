"""R6585. Bootstrap full paired paths within group and high-risk side."""

import numpy as np
import rtm_repair_substitute_score as score

io = score.io
PINS = score.PINS
stream = score.stream
DEST = stream.file(6585, "uncertainty")
SEED = 658501
N = 10000


def contrast(rate):
    other = np.concatenate(
        [rate[:, :, 1:], rate[:, :, score.policy.FLAGS].max(2, keepdims=True)], axis=2
    )
    return rate[:, :, :1] - other


def report():
    y = io.load(score.DEST, PINS[6582])
    p = y["path"]
    rng = np.random.default_rng(SEED)
    w = np.zeros((N, 2, 48))
    for side in range(2):
        w[:, :, side::2] = rng.multinomial(24, np.full(24, 1 / 24), size=(N, 2))
    reps = contrast(
        (w.reshape(N, -1) @ p.reshape(-1, 96).T / 96).reshape(N, *p.shape[:-2])
    )
    center = contrast(p.mean((-1, -2))[None])[0]
    return {
        "run": 6585,
        "registration": stream.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[6582]],
        "seed": SEED,
        "reps": N,
        "comparators": [*score.policy.RULES[1:], "bestFlag"],
        "layout": "Model, comparator, scenario. Average the two groups and then reselect best flag method on each paired draw. Descriptive intervals conditional on these questions, tools, budgets and mechanisms. Gates use separate groups.",
    }, {"center": center, "interval": np.quantile(reps, [0.025, 0.975], axis=0)}


if __name__ == "__main__":
    io.save(DEST, *report())
