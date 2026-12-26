"""R8221. Budget for 32 checks per 128 requests, without seeing any actual reply."""

import numpy as np
import rtm_repair_memosplit_data as p
from rtm_repair_memoauditroute_policy import READERS, before
from rtm_repair_memobudgetask_rank import priorities
from rtm_repair_memodispute_features import beliefs

REG = "7e722be8c61fa2b91d484ccea96ee6f6088f8598"
io, PINS = p.io, p.PINS
STRATEGIES = ("gain", "balance", "gap", "uniform")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memobudgetask-{label}.json"


DEST = file(8221, "policy")


def freeze(d, x, h, j):
    rank = priorities(x["peak"][128:], x["probe"][128:])
    a = h["actions"][j]
    np.testing.assert_array_equal(a[:, 0, :, 7:9], a[:, 1, :, 7:9])
    base = before(d, dict(emb=x["emb"], **beliefs(x["emb"], d["bits"], d["train"])))
    unchecked = np.concatenate((a[:, 0, :, 7:9], base), axis=2)
    checked = np.concatenate((a[..., :1], a[..., 8:]), axis=3)
    table = np.concatenate((unchecked[:, None], checked), axis=1)
    return {"rank": rank, "table": table}


def report():
    d = io.load(p.DEST, PINS[8215])
    h = io.load(p.file(8218, "policy"), PINS[8218])
    rows = [
        freeze(d, io.load(p.file(j + 8216, name), PINS[j + 8216]), h, j)
        for j, name in enumerate(p.MODELS)
    ]
    return {
        "run": 8221,
        "registration": REG,
        "sources": [PINS[n] for n in range(8215, 8219)],
        "readers": READERS,
        "strategies": STRATEGIES,
        "layout": "Rank without labels. Branches are unchecked, reply zero and reply one. Ties use fixed row order. Uniform is an exact expectation.",
    }, {k: np.stack([v[k] for v in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
