"""R6132. Partition held inputs from text and hidden geometry, before labels."""

import numpy as np
import rtm_repair_group_data as data
import rtm_repair_select_verify as fractions

io = data.io
PINS = data.PINS
REG = "bed30133d91e23eadad4f3ee2d2dd9476ce669dd"
DEST = data.data.file(6132, "cue-data")
GROUPS = (
    "all",
    "sameHistory",
    "weakDistinct",
    "conflict",
    "remainingStrong",
    "notRepeated",
)


def groups(messages, projection):
    if projection.shape != (2, 36, 4) or messages.shape != (36, 6):
        raise ValueError("Unexpected cohort size")
    ratios = np.empty((36, 4, 2))
    weak = np.zeros((36, 4), bool)
    for k, j in np.ndindex(36, 4):
        a, b = (fractions.ratio(messages[k, 2 + j], h) for h in messages[k, :2])
        weak[k, j] = abs(a - b) * 10 < 1
        ratios[k, j] = [float(a), float(b)]
    delta = ratios[:, :, 0] - ratios[:, :, 1]
    same = np.broadcast_to((messages[:, 0] == messages[:, 1])[:, None], weak.shape)
    novel = ~(messages[:, 2:, None] == messages[:, None, :2]).any(-1)
    disagree = projection * delta < 0
    masks = np.stack(
        np.broadcast_arrays(
            np.ones_like(same),
            same,
            weak & ~same,
            ~weak & disagree,
            ~weak & ~disagree,
            novel,
        ),
        axis=1,
    )
    if not (masks[:, 1:5].sum(1) == 1).all():
        raise ValueError("Overlapping groups")
    return masks, ratios


def report():
    f = io.load(data.DEST, PINS[6124])
    x = [
        io.load(data.data.file(n, tag), PINS[n])["messages"][-12:]
        for n, tag, _, _ in data.SOURCES
    ]
    projection = np.stack([f[name][48:, 1].reshape(36, 4) for name in data.data.MODELS])
    masks, ratios = groups(np.concatenate(x), projection)
    return {
        "run": 6132,
        "registration": REG,
        "sources": [PINS[n] for n in (6079, 6096, 6110, 6124)],
        "groups": GROUPS,
        "layout": "Input-only partitions. All and notRepeated overlap the four mutually exclusive groups. Weak is strict absolute difference below one tenth, evaluated as rational numbers.",
    }, {"mask": masks, "similarity": ratios, "projection": projection}


if __name__ == "__main__":
    io.save(DEST, *report())
