"""R9329. Keep all raw experiences and prepare reversible edits at three scales."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaytransferpair_data as transfer
from rtm_prefix_locks import PINS
from rtm_repair_memodaytenantflip_policy import direction

REG = "8e249a44271d4da64849a15764aaa66d26ba5e2e"
NAMES = ["data", "measure", "score", "verify"]


def file(n, label):
    if n not in range(9329, 9333) or label != NAMES[n - 9329]:
        raise ValueError("Invalid memodayscalelog stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayscalelog-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9329]), PINS[n])


def history(route, truth, n, rng):
    idx = rng.integers(2, size=(n, 32, 1), dtype=np.int8) ^ np.arange(2, dtype=np.int8)
    keys = np.take_along_axis(route[None], idx, axis=2)
    positive = (truth > 0) ^ (rng.random((n, 32)) < 0.2)
    actions = (positive[..., None] == idx).astype(np.int8)
    return keys, actions


def report():
    bank = transfer.read(9323)
    route = bank["left"][:, ::4].reshape(32, 2).astype(np.int32)
    truth = direction(bank)[0, :, ::4].reshape(32)
    keys, actions = history(route, truth, 4096, np.random.default_rng(932901))
    sizes = np.array([16, 256, 4096])
    rows = np.empty((3, 4, 8), dtype=np.int64)
    addresses = np.empty_like(rows)
    rng = np.random.default_rng(932902)
    for i, n in enumerate(sizes):
        for j in range(4):
            rows[i, j, :4] = rng.integers(n - 8, size=4)
            rows[i, j, 4:] = rng.integers(n - 8, n, size=4)
            addresses[i, j] = rng.choice(32, size=8, replace=False)
    return {
        "run": 9329,
        "registration": REG,
        "sources": [PINS[9323]],
        "seeds": [932901, 932902],
        "layout": "Nested suffixes of a paired history at 32 institutional addresses. Edit offsets are relative to each suffix. Four recent and four older records per edit, followed by reversal.",
    }, {
        "route": route,
        "keys": keys,
        "actions": actions,
        "sizes": sizes,
        "rows": rows.repeat(2, axis=1),
        "addresses": addresses.repeat(2, axis=1),
    }


if __name__ == "__main__":
    io.save(file(9329, "data"), *report())
