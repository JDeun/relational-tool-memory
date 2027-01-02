"""R9124. Histories disclose a geometry, but never the live rollout direction."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayreflect_data as previous
from rtm_prefix_locks import PINS

REG = "685c8f8eb08d64065d9f684035a2c6c7b0f34cb0"
NAMES = ("data", "policy", "score", "verify")
ARMS = ("three", "two", "spaced", "snapshot", "local")
REGIMES = ("line", "oneException", "newOrder")


def file(n, label):
    if n not in range(9124, 9128) or NAMES[n - 9124] != label:
        raise ValueError("Invalid rollout stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaywal-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9124]), PINS[n])


def layout(seed):
    rng = np.random.default_rng(seed)
    rank = rng.permutation(32)
    cuts = rng.permutation(np.arange(1, 32))
    history = (rank[None] >= cuts[:, None]) ^ rng.integers(2, size=(31, 1))
    single = rng.integers(32, size=32)
    moved = rng.permutation(32)

    def cases(order):
        x = (order[None] >= np.arange(1, 33)[:, None]).astype(np.int8)
        return np.concatenate([x, 1 - x])

    line = cases(rank)
    exception = line.copy()
    exception[np.arange(64), np.tile(single, 2)] ^= 1
    return history.astype(np.int8), np.stack([line, exception, cases(moved)])


def report():
    obs = previous.read(9119)
    past = (previous.read(9121)["direction"][0, 0, ::2] > 0).astype(int)
    history, change = zip(*(layout(9124000 + i) for i in range(8)), strict=True)
    return {
        "run": 9124,
        "registration": REG,
        "sources": [PINS[9119], PINS[9121]],
        "seed": 9124000,
        "layout": "8 layouts, 31 past cuts on 32 addresses. Service alone receives one of three current regimes and 64 direction maps. Positive action for the first tenant as historical reference and two-hop codes shared with the panel.",
    }, {
        "past": past,
        "codes": obs["left"][0, ::2],
        "history": np.stack(history),
        "change": np.stack(change),
    }


if __name__ == "__main__":
    io.save(file(9124, "data"), *report())
