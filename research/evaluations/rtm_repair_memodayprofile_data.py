"""R8546. Counterbalance identical requests across four inference methods."""

import numpy as np
import rtm_repair_memodaykeys_data as prior

io, PINS, MODELS, NAMES = prior.io, prior.PINS, prior.MODELS, prior.NAMES
REG = "e5cf6709ebaf0eabe92792b07a8b278f4a173c0e"
ARMS = ("bestDirect", "internal", "attention", "headDirect")
INDICES = ((3, 0, 13, 15), (8, 0, 13, 15))
SETTINGS = ("full1", "full8", "cached1", "cached8")
SEED = 854601


def file(n, label):
    if n not in range(8546, 8553) or label != NAMES[n - 8546]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayprofile-{label}.json"


def read(n):
    if n not in range(8546, 8553):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8546]), PINS[n])


def schedule(rng, n):
    rows = []
    for _ in range(n // 4):
        first = rng.permutation(4)
        rows.extend(np.roll(first, i) for i in rng.permutation(4))
    return np.stack(rows)


def report():
    public, orders = prior.read(8539), prior.read(8540)
    out = {k: public[k] for k in ("prompts", "places")}
    for key in ("test_offers", "test_sku", "test_archive", "test_observed"):
        out[key] = orders[key]
    rng = np.random.default_rng(SEED)
    unique = np.unique(public["marked"], return_index=True)[1]
    if len(unique) != 128:
        raise ValueError("Unexpected number of distinct role bindings")
    for b, idx in (("1", unique), ("8", np.arange(256))):
        out["p" + b] = rng.permutation(idx)
        out["o" + b] = rng.permutation(np.tile(np.arange(32), len(idx) // 32))
    for setting in SETTINGS:
        out[setting] = schedule(rng, 128 if setting.endswith("1") else 32)
    return {
        "run": 8546,
        "registration": REG,
        "sources": [PINS[8539], PINS[8540]],
        "arms": ARMS,
        "seed": SEED,
        "indices": INDICES,
        "layout": "Raw notices, archived SQL replies and order features only. Four-row rotation blocks. Sort paired eight-request inputs by both token lengths per tokenizer.",
    }, out


if __name__ == "__main__":
    io.save(file(8546, "data"), *report())
