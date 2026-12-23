"""R9019. Hide the preference reliability schedule from training and inference."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaypriority_sql as sql
from rtm_prefix_locks import PINS

REG = "3114ff41df63c82feb02bff6b27aee94f0b2de48"
NAMES = ("data", "fit", "policy", "score", "verify")
ARMS = ("adaptive", "erased", "static", "uniform", "markov")


def file(n, label):
    if n not in range(9019, 9024) or NAMES[n - 9019] != label:
        raise ValueError("Unknown sequential stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaytrail-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9019]), PINS[n])


def train_rates():
    rng = np.random.default_rng(901901)
    rates = np.empty((96, 24), dtype=np.int64)
    rates[:, 0] = rng.integers(3, size=96)
    for d in range(1, 24):
        rates[:, d] = (
            rates[:, d - 1] + rng.choice(3, size=96, p=[0.94, 0.03, 0.03])
        ) % 3
    return rates


def test_rates():
    phases = np.array([[0, 2, 0], [0, 1, 0], [2, 0, 2], [0, 0, 0]])
    return phases.repeat(32, 0).repeat(12, 1)


def truth(seeds, rates):
    return np.stack(
        [sql.labels(s, r) for s, r in zip(seeds.flat, rates.flat, strict=True)]
    ).reshape(*seeds.shape, 64)


def labels(seeds):
    return truth(seeds, test_rates())


def observe(seeds, rates, base):
    rng = np.random.default_rng(base + 1)
    a = np.stack([rng.permutation(8)[:3] for _ in range(seeds.size * 8)]).reshape(
        *seeds.shape, 8, 3
    )
    rng = np.random.default_rng(base + 2)
    h = np.empty((*seeds.shape, 8, 8), dtype=np.int8)
    y = np.empty(a.shape, dtype=np.int8)
    for idx in np.ndindex(seeds.shape):
        errors = rng.permutation([True] * 6 + [False] * 18).reshape(8, 3)
        with sql.Service(seeds[idx], rates[idx]) as db:
            history = db.history()[:, 0]
            h[idx] = np.where(history[:, 1] == history[:, 2], 1, -1).reshape(8, 8)
            for g, t in np.ndindex(8, 3):
                _, b, reply = db.query(8 * g + a[idx][g, t], 0, errors[g, t])
                y[idx][g, t] = 1 if reply == b else -1
    return {"seeds": seeds, "h": h, "actions": a, "y": y}


def report():
    from rtm_repair_memodaypacked_data import read as third
    from rtm_repair_memodaypriority_data import read as old
    from rtm_repair_memodayprobevalue_data import read as fourth
    from rtm_repair_memodayvetopeer_data import read as second

    train, test = train_rates(), test_rates()
    u = np.random.default_rng(901902).integers(1, 2**31, size=train.shape)
    v = np.random.default_rng(901905).integers(1, 2**31, size=test.shape)
    pre = old(8998)
    prior = np.r_[
        pre["train_seeds"],
        pre["seeds"],
        second(9003)["seeds"],
        third(9007)["seeds"],
        fourth(9014)["seeds"],
    ]
    seeds = np.r_[u.ravel(), v.ravel()]
    if np.intersect1d(prior, seeds).size or np.unique(seeds).size != seeds.size:
        raise ValueError("Evaluation overlap")
    training = observe(u, train, 901902) | {"source": truth(u, train)}
    return {
        "run": 9019,
        "registration": REG,
        "sources": [PINS[n] for n in (8998, 9003, 9007, 9014)],
        "seeds": list(range(901901, 901908)),
        "layout": "96 training and 128 evaluation streams. No exposed regimes or held-out source labels. First historical sign (second always opposite), distinct diagnostic addresses and actual returned signs.",
    }, observe(v, test, 901905) | {"train_" + k: t for k, t in training.items()}


if __name__ == "__main__":
    io.save(file(9019, "data"), *report())
