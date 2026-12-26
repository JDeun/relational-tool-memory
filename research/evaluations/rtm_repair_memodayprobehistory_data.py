"""R9333. Identical noisy reports, four different current rules."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayscalelog_data as scale
from rtm_prefix_locks import PINS
from rtm_repair_memodayscalelog_store import Store

REG = "711294efdfff3f8fb65b4126b20a20a3036e3ae2"
NAMES = ["data", "measure", "policy", "score", "verify"]


def file(n, label):
    if n not in range(9333, 9338) or label != NAMES[n - 9333]:
        raise ValueError("Invalid memodayprobehistory stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayprobehistory-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9333]), PINS[n])


WORLDS = ("change", "sensor", "independent", "institution")
SIZES = (16, 256, 4096)


def generate(route, seed):
    rng = np.random.default_rng(seed)
    old = rng.choice(np.array([-1, 1], dtype=np.int8), size=32)
    affected = np.zeros(32, dtype=bool)
    for start in (0, 16):
        affected[start + rng.choice(16, 8, replace=False)] = True
    tie = rng.permutation(32)
    keys, actions = scale.history(route, old, 4096, rng)
    actions[-8:, affected] ^= 1
    joined = (keys[..., 1] == route[:, 1]) == (actions[..., 1] == 1)
    totals = np.stack(
        [Store(route, keys[-n:], actions[-n:], True).totals() for n in SIZES]
    )
    truth = np.tile(old, (4, 1))
    truth[0, affected] *= -1
    truth[2, affected & (rng.random(32) < 0.5)] *= -1
    truth[3, affected & (np.arange(32) // 16 == rng.integers(2))] *= -1
    return {
        "oldTruth": old,
        "affected": affected,
        "tie": tie,
        "totals": totals,
        "truth": truth,
        "packed": np.packbits(joined, axis=-1),
    }


def report():
    route = scale.read(9329)["route"]
    streams = [generate(route, 9333000 + i) for i in range(128)]
    return {
        "run": 9333,
        "registration": REG,
        "sources": [PINS[9329]],
        "seedRange": [9333000, 9333127],
        "worlds": WORLDS,
        "suffixes": SIZES,
        "layout": "128 independent histories. Each has one shared observation stream and four counterfactual current mappings. Packed bits indicate a positive reconstructed source direction.",
    }, {k: np.stack([x[k] for x in streams]) for k in streams[0]} | {"route": route}


if __name__ == "__main__":
    io.save(file(9333, "data"), *report())
