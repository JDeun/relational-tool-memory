"""R9338. New histories with unnamed groups crossing both institutions."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayprobehistory_data as previous
from rtm_prefix_locks import PINS

REG = "a209386f372d58fc865fc8972936664df2a03b3e"
NAMES = ["data", "measure", "policy", "score", "verify"]


def file(n, label):
    if n not in range(9338, 9343) or label != NAMES[n - 9338]:
        raise ValueError("Invalid memodaylatentgroup stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaylatentgroup-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9338]), PINS[n])


WORLDS = ("persistent", "reassigned", "independent", "all", "sensor", "institution")


def partition(rng):
    return np.concatenate([rng.permutation(16) < 8 for _ in (0, 1)])


def generate(route, seed):
    raw, latent = np.random.SeedSequence(seed).spawn(2)
    bank = previous.generate(route, raw)
    rng = np.random.default_rng(latent)
    group = partition(rng)
    rotated = partition(rng)
    change = rng.integers(2, size=(32, 2))[:, group.astype(int)]
    incidents = change ^ (rng.random((32, 32)) < 0.15)
    episodes = (2 * incidents - 1).astype(np.int8)
    truth = np.tile(bank["oldTruth"], (6, 1))
    for j, split in enumerate((group, rotated)):
        truth[j, bank["affected"] & (split == rng.integers(2))] *= -1
    truth[2:] = bank["truth"][[2, 0, 1, 3]]
    return bank | {
        "totals": bank["totals"][-1],
        "truth": truth,
        "episodes": episodes,
        "hidden": group,
        "rotated": rotated,
    }


def report():
    route = previous.scale.read(9329)["route"]
    histories = [generate(route, 9338000 + i) for i in range(128)]
    return {
        "run": 9338,
        "registration": REG,
        "sources": [PINS[9329]],
        "seedRange": [9338000, 9338127],
        "worlds": WORLDS,
        "layout": "Child zero generates paired histories and child one generates old changes and two private partitions. No partition labels go to the reader.",
    }, {k: np.stack([h[k] for h in histories]) for k in histories[0]} | {"route": route}


if __name__ == "__main__":
    io.save(file(9338, "data"), *report())
