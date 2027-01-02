"""R9082. Choose eight probes from historical co-changes only."""

import numpy as np
import rtm_repair_memodaydispatch_data as data


def pick(history):
    if history.shape != (64, 24) or not np.isin(history, [0, 1]).all():
        raise ValueError("Expected 64 binary histories")
    d = (history[:, None] != history).sum(-1)
    keep = [int(d.sum(-1).argmin())]
    for _ in range(7):
        gap = d[:, keep].min(-1)
        gap[keep] = -1
        keep.append(int(gap.argmax()))
    return d, np.asarray(keep)


def fit(history, random):
    d, far = map(np.stack, zip(*(pick(row) for row in history), strict=True))
    chosen = np.stack([far, random], axis=1)
    if not (
        (np.diff(np.sort(chosen, axis=-1), axis=-1) > 0).all()
        and np.isin(chosen, np.arange(64)).all()
    ):
        raise ValueError("Need eight distinct probes")
    return {"distance": d, "chosen": chosen}


def report():
    obs = data.read(9081)
    return {
        "run": 9082,
        "registration": data.REG,
        "sources": [data.PINS[9081]],
        "layout": "Addresses picked from each history before reading answers. Greedy farthest from the medoid, then a seeded random control.",
    }, fit(obs["history"], obs["random"])


if __name__ == "__main__":
    data.io.save(data.file(9082, "fit"), *report())
