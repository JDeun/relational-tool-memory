"""R6454. Separate histories that agree on direction from those that conflict."""

import numpy as np
import rtm_repair_ordered_score as score

io = score.io
PINS = score.PINS
DEST = score.data.file(6454, "conflict")


def partition(choices, topic, c, xy):
    same = np.sign(xy[..., 0]) == np.sign(xy[..., 1])
    if (xy == 0).any() or not (same.sum(-1) == 2).all():
        raise ValueError("Expected two signs of each type")
    values = []
    for mask in (same, ~same):
        delta = c * mask[..., None] * 2
        values.append(score.scores(choices, topic, delta)[0])
    return np.stack(values, -1)


def report():
    _, z, choices, c = score.inputs()
    v = io.load(score.sample.source.previous.score.channel.DEST, PINS[6412])
    y = io.load(score.DEST, PINS[6452])
    xy = v["part"][z["eval"]].sum(-1)
    split = partition(choices, y["topic"], c, xy)
    np.testing.assert_allclose(split.mean(-1), y["rate"], atol=1e-12, rtol=0)
    delta = split[:, :, 0, None] - split[:, :, [2, 3]]
    return {
        "run": 6454,
        "registration": score.data.REG,
        "sources": [PINS[n] for n in (6412, 6441, 6445, 6448, 6451, 6452)],
        "layout": "Last axis equal or opposite signs of the two frozen history direction estimates. Equal signs imply opposite actions across topics. Delta uses ordered minus swapped or no-focus predictions.",
    }, {"rate": split, "delta": delta}


if __name__ == "__main__":
    io.save(DEST, *report())
