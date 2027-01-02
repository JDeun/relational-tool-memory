"""R6618. Paired issue-level bootstrap, conditional on fixed wording."""

import numpy as np
import rtm_repair_criteria_score as score

io = score.io
PINS = score.PINS
DEST = score.data.file(6618, "uncertainty")
SEED = 661801
REPS = 10000


def report():
    z = io.load(score.data.DEST, PINS[6611])
    y = io.load(score.DEST, PINS[6615])
    rng = np.random.default_rng(SEED)
    acc = y["correct"].mean((-1, -2))
    methods = np.stack([acc[:, 2], acc[:, 2] - acc[:, 1], acc[:, 2] - acc[:, 6]], 1)
    cells = []
    for k in range(2):
        ix = z["language"] == k
        rows = methods[..., ix]
        draw = rng.multinomial(12, np.full(12, 1 / 12), size=REPS)
        cells.append(rows @ draw.T / 12)
    sample = np.stack(cells, 3)
    center = np.stack([y["rates"][:, 2, :, :, 3], *np.moveaxis(y["delta"], 1, 0)], 1)
    return {
        "run": 6618,
        "registration": score.data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[n] for n in (6611, 6615)],
        "seed": SEED,
        "reps": REPS,
        "layout": "By model, middle product accuracy or delta vs single or text, wording, language. Each resample keeps all four cues and both wordings together for each of 12 issues per language. Conditional on the same tools, languages and templates.",
    }, {"center": center, "interval": np.quantile(sample, [0.025, 0.975], axis=-1)}


if __name__ == "__main__":
    io.save(DEST, *report())
