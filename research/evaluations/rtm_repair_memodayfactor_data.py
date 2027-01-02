"""R8803. Matched ordered suffixes outside the entire training set."""

import numpy as np
import rtm_repair_memodaybranch_data as prior

io, PINS, NAMES, MODELS, ARMS = (
    prior.io,
    prior.PINS,
    prior.NAMES,
    prior.MODELS,
    prior.ARMS,
)
REG = "59ae593c4a43211dc56d03cd6456d29253e98898"
SEED = 880302
TIES = 880303


def file(n, label):
    if n not in range(8803, 8810) or NAMES[n - 8803] != label:
        raise ValueError("Invalid single-state trial")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayfactor-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8803]), PINS[n])


def unseen(train):
    rng = np.random.default_rng(880301)
    offers = np.full((64, 4, 2), -1, np.int64)
    for template in range(8):
        for order in (0, 1):
            ids = range(8 * template, 8 * (template + 1))
            used = {
                tuple(train[i, j])
                for i in ids
                for j in range(16)
                if (i // 2 + j) % 2 == order
            }
            free = [
                (a, b)
                for a in range(8)
                for b in range(8)
                if a != b and (a, b) not in used
            ]
            test = [(i, j) for i in ids for j in range(4) if (i // 2 + j) % 2 == order]
            for (i, j), k in zip(
                test, rng.choice(len(free), len(test), replace=False), strict=True
            ):
                offers[i, j] = free[k]
    if np.any(offers < 0):
        raise ValueError("Missing order")
    return offers


def labels():
    from rtm_repair_memodaytransfer_service import labels as reveal

    source = reveal(SEED)["source"]
    future = read(8803)["future"]
    return {"source": source, "target": future[np.arange(64), :, source]}


def report():
    from rtm_repair_memodayonestate_data import read as prior_read
    from rtm_repair_memodaytransfer_service import inputs

    obs = inputs(SEED, TIES)
    obs["future"] = unseen(prior_read(8778)["train"])
    return {
        "run": 8803,
        "registration": REG,
        "sources": [PINS[8778]],
        "seeds": [880301, SEED, TIES],
        "layout": "Same orders in four conditions. Training suffix keys excluded by template, displayed source order and ordered pair. Only primary probes kept.",
    }, {k: v[0] if k in ("choice", "calls", "probe") else v for k, v in obs.items()}


if __name__ == "__main__":
    io.save(file(8803, "data"), *report())
