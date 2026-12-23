"""R9081. Blinded incident histories and twin causes over older backbone traces."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayanchorread_data as anchor
import rtm_repair_memodayimpact_data as impact
from rtm_prefix_locks import PINS

REG = "309c248769d98b1a541621dd00e142cdaa8d47a0"
NAMES = ("data", "fit", "policy", "score", "verify")
ARMS = ("shared", "own", "random", "past", "skip", "late", "erased", "privileged")
CONDITIONS = ("stable", "split", "redrawn", "individual")
MODELS = ("qwen", "gemma")


def file(n, label):
    if n not in range(9081, 9086) or label != NAMES[n - 9081]:
        raise ValueError("Bad stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaydispatch-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9081]), PINS[n])


def truth():
    return anchor.layout()[0]


def world(seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(64)
    old = order // 8
    history = rng.integers(2, size=(8, 24))[old] ^ (rng.random((64, 24)) < 0.10)
    past = rng.integers(2, size=64)
    groups = np.stack([old, order // 4, rng.permutation(64) // 8, np.arange(64)])
    change = np.stack([rng.integers(2, size=int(g.max()) + 1)[g] for g in groups])
    current = past ^ change
    return {
        "history": history,
        "past": past,
        "screen": 1 - past,
        "groups": groups,
        "source": np.stack((current, 1 - current), axis=1),
        "random": rng.choice(64, 8, replace=False),
    }


def report():
    rows = [world(9081000 + i) for i in range(96)]
    obs = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    panel = impact.read(8938)["pred"]
    if panel.shape != (2, 3, 3, 2, 64, 4) or not np.isin(panel, [0, 1]).all():
        raise ValueError("Missing recorded outcomes")
    return {
        "run": 9081,
        "registration": REG,
        "sources": [PINS[n] for n in (8931, 8934, 8938)],
        "seed": 9081000,
        "conditions": CONDITIONS,
        "models": MODELS,
        "layout": "96 layouts, 4 environments, complementary causes. Historical change fingerprints and current screen held fixed. Groups and source are simulator-only.",
    }, obs | {
        "panel": panel,
        "erased": anchor.read(8931)["pred"][:, 5],
        "weights": impact.read(8934)["weights"],
    }


if __name__ == "__main__":
    io.save(file(9081, "data"), *report())
