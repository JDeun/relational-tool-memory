"""R8577. Counterbalance identical requests across four inference methods."""

import numpy as np
import rtm_repair_memodayrank_data as prior
from rtm_repair_memodayprofile_data import schedule

io, PINS, MODELS, NAMES = prior.io, prior.PINS, prior.MODELS, prior.NAMES
REG = "62209e869dff566ce7ea1fd9063af4e1306b222e"
ARMS = ("linearF", "rankWrite", "rankCopy", "signCopy")
INDICES = ((10, 0, 14, 20),) * 2
SETTINGS = ("full1", "full8", "cached1", "cached8")
SEED = 857701


def file(n, label):
    if n not in range(8577, 8584) or label != NAMES[n - 8577]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaylatency-{label}.json"


def read(n):
    if n not in range(8577, 8584):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8577]), PINS[n])


def report():
    public, orders = prior.read(8570), prior.read(8571)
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
        "run": 8577,
        "registration": REG,
        "sources": [PINS[8570], PINS[8571]],
        "arms": ARMS,
        "seed": SEED,
        "indices": INDICES,
        "layout": "Raw notices, archived SQL replies and order features only. Four-row rotation blocks. Sort paired eight-request inputs by both token lengths per tokenizer.",
    }, out


if __name__ == "__main__":
    io.save(file(8577, "data"), *report())
