"""R6426. Separate within-pair ordering from one-request decisions."""

import numpy as np
import rtm_repair_reweight_opposite as opposite

score = opposite.score
io = score.io
PINS = score.PINS
DEST = score.data.file(6426, "rank")


def compare(text, pairs):
    x, y = (text[..., pairs[:, i]] for i in range(2))
    a, b = np.sign(x), np.sign(y)
    return np.stack([0.5 + (a - b) / 4, (1 + a * b) / 2, (1 + np.sign(x - y)) / 2], -1)


def report():
    rows = []
    for chooser, k, table, l in [
        (score.prior.policy.DEST, 6400, score.prior.DEST, 6402),
        (score.policy.DEST, 6418, score.DEST, 6419),
    ]:
        x = io.load(chooser, PINS[k])["text"]
        pairs = io.load(table, PINS[l])["pairs"]
        rows.append(compare(x, pairs))
    per = np.stack(rows)
    means = per.mean(-2)
    passed = (means[1, :, :, 2] - means[1, :, :, 0] >= 0.1 - 1e-12).sum(-1) >= 3
    u = io.load(opposite.DEST, PINS[6425])
    diagnostic = passed & (u["share"][:, :, 0] > 0.5).all(1)
    return {
        "run": 6426,
        "registration": opposite.REG,
        "sources": [PINS[n] for n in (6400, 6402, 6418, 6419, 6425)],
        "layout": "Earlier vs later tickets. By model, reader and pair. Single accuracy, same-action probability and ordering (two tickets required). Diagnostic only.",
    }, {"pair": per, "means": means, "candidate": diagnostic}


if __name__ == "__main__":
    io.save(DEST, *report())
