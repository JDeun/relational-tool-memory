"""R8826. Matched platform probes with blinded nested reporting errors."""

import numpy as np
import rtm_repair_memodaybranch_data as prior

io, PINS, NAMES, MODELS = prior.io, prior.PINS, prior.NAMES, prior.MODELS
ARMS = (
    "off",
    "copyA",
    "copyB",
    "explicitA",
    "explicitB",
    "oppositeFirst",
    "oppositeSecond",
    "restoredFirst",
    "restoredSecond",
)
REG = "773ef27086c002d9fee23d542df07b905c722cbd"
SEED = 882601
TIES = 882602


def file(n, label):
    if n not in range(8826, 8833) or NAMES[n - 8826] != label:
        raise ValueError("Invalid serving trial")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayplatform-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8826]), PINS[n])


def labels():
    from rtm_repair_memodaytransfer_service import labels as answer

    return answer(SEED)


TIMED = (
    "direct",
    "checked",
    "uniform",
    "consensus",
    "explicitConsensus",
    "offConsensus",
    "copy",
    "pair",
)


def corrupt(probe, calls, rng):
    selected = np.flatnonzero(calls)
    if len(selected) != 24 or probe.shape != (64, 3):
        raise ValueError("Expected 24 discriminating probes")
    order = rng.permutation(selected)
    out = np.stack([probe.copy() for _ in range(3)])
    for data, k in zip(out, (0, 6, 18), strict=True):
        ids = order[:k]
        data[ids, 2] = probe[ids, :2].sum(-1) - probe[ids, 2]
    return out


def report():
    from rtm_repair_memodaytransfer_service import inputs

    obs = inputs(SEED, TIES)
    calls = obs["calls"][0]
    return {
        "run": 8826,
        "registration": REG,
        "sources": [],
        "seeds": [SEED, TIES, 882603],
        "layout": "Identical departure platforms under 0,6,18 corrupted replies out of the same 24 probes. Only the public observations for each regime enter its allocation.",
    }, {k: obs[k] for k in ("histories", "changed", "future")} | {
        "calls": calls,
        "probe": corrupt(obs["probe"][0], calls, np.random.default_rng(882603)),
    }


if __name__ == "__main__":
    io.save(file(8826, "data"), *report())
