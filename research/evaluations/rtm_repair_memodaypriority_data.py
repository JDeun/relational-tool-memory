"""R8998. Distinct diagnostic probes for groups with a hidden reliable position."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaypriority_sql as sql
from rtm_prefix_locks import PINS

REG = "9d6117b4e9e8fa3c71f300f5f00b60e3e40bc9d2"
NAMES = ("data", "fit", "policy", "score", "verify")
ARMS = ("off", "learned", "rotated", "direct90", "oracle")
RATES = (0.9, 0.7, 0.5)


def file(n, label):
    if n not in range(8998, 9003) or NAMES[n - 8998] != label:
        raise ValueError("Unknown priority stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaypriority-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8998]), PINS[n])


def labels(seeds):
    return np.array([[sql.labels(s, r) for s in seeds] for r in range(3)])


def sample(n, base, nreg):
    seeds = np.random.default_rng(base).integers(1, 2**31, size=n)
    rng = np.random.default_rng(base + 1)
    a = np.stack([rng.permutation(8)[:3] for _ in range(n * 8)]).reshape(n, 8, 3)
    rng = np.random.default_rng(base + 2)
    h = np.empty((nreg, n, 64, 2, 3), dtype=np.int64)
    y = np.empty((nreg, n, 8, 3, 3), dtype=np.int64)
    for w, seed in enumerate(seeds):
        mask = rng.permutation([True] * 6 + [False] * 18).reshape(8, 3)
        for r in range(nreg):
            with sql.Service(seed, r) as service:
                h[r, w] = service.history()
                for g, t in np.ndindex(8, 3):
                    y[r, w, g, t] = service.query(8 * g + a[w, g, t], 0, mask[g, t])
    return {"seeds": seeds, "history": h, "actions": a, "observed": y}


def report():
    train = sample(1024, 899801, 1)
    test = sample(256, 899804, 3)
    if np.unique(np.r_[train["seeds"], test["seeds"]]).size != 1280:
        raise ValueError("Repeated world")
    train["source"] = np.stack([sql.labels(s, 0) for s in train["seeds"]])
    return {
        "run": 8998,
        "registration": REG,
        "sources": [],
        "seeds": list(range(899801, 899807)),
        "layout": "Conflicting receipts at fixed version. Rates 90/70/50 percent. Three distinct probes per group, equal interventions and noise across methods. Training source only.",
    }, test | {"train_" + k: v for k, v in train.items()}


if __name__ == "__main__":
    io.save(file(8998, "data"), *report())
