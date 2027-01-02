"""R8778. Train on delivery notices and evaluate different locker sources."""

import numpy as np
import rtm_repair_memodaybranch_data as prior

io, PINS, NAMES, MODELS, ARMS = (
    prior.io,
    prior.PINS,
    prior.NAMES,
    prior.MODELS,
    prior.ARMS,
)
REG = "6a27f3e294c319070b568376ac25dc286010425a"
SEED = 877802
TIES = 877803


def file(n, label):
    if n not in range(8778, 8785) or NAMES[n - 8778] != label:
        raise ValueError("Invalid single-state trial")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayonestate-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8778]), PINS[n])


def report():
    from rtm_repair_memodaytransfer_service import inputs

    rng = np.random.default_rng(877801)
    a = rng.integers(8, size=(64, 16))
    train = np.stack([a, (a + rng.integers(1, 8, size=a.shape)) % 8], axis=-1)
    obs = inputs(SEED, TIES)
    return {
        "run": 8778,
        "registration": REG,
        "sources": [],
        "seeds": [877801, SEED, TIES],
        "layout": "Training ordered delivery candidates and independent locker offers. Only 24 eligible SQL observations, no clean labels.",
    }, {
        "train": train,
        **{k: v[0] if k in ("calls", "probe", "choice") else v for k, v in obs.items()},
    }


if __name__ == "__main__":
    io.save(file(8778, "data"), *report())
