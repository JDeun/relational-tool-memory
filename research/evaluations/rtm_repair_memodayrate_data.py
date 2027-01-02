"""R9024. Held-out source worlds, identical development language and readers."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "ccd8338fabc3c4a7582b07e289f191e4b80f92c1"
NAMES = ("data", "extra", "qwen", "gemma", "policy", "score", "verify")
ARMS = ("direct", "internal", "late", "erased", "single")
MODELS = ("qwen", "gemma")


def file(n, label):
    if n not in range(9024, 9031) or NAMES[n - 9024] != label:
        raise ValueError("Unknown rate stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayrate-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9024]), PINS[n])


def labels(seeds):
    from rtm_repair_memodaypacked_data import labels as clean

    return clean(seeds)


def query(db, actions, errors):
    history = db.history()
    y = np.empty((8, 3, 3), dtype=np.int64)
    for g in range(8):
        for t in range(3):
            y[g, t] = db.query(8 * g + int(actions[g, t]), 0, errors[g, t])
    return history, y


def report():
    from rtm_repair_memodaypacked_data import read as old
    from rtm_repair_memodaypriority_data import read as learned
    from rtm_repair_memodayvetopeer_data import read as priority

    text = old(9007)
    train = learned(8998)
    seeds = np.random.default_rng(902401).integers(1, 2**31, size=4)
    prior = np.r_[
        train["train_seeds"], train["seeds"], priority(9003)["seeds"], text["seeds"]
    ]
    if np.unique(seeds).size != 4 or np.isin(seeds, prior).any():
        raise ValueError("Duplicate source environment")
    rng = np.random.default_rng(902402)
    actions = np.stack([rng.permutation(8)[:3] for _ in range(32)]).reshape(4, 8, 3)
    rng = np.random.default_rng(902403)
    errors = np.stack(
        [rng.permutation([True] * 6 + [False] * 18) for _ in range(4)]
    ).reshape(4, 8, 3)
    obs = {
        k: v
        for k, v in text.items()
        if k in ("questions", "reports", "refs") or k.startswith(("qwen_", "gemma_"))
    }
    return {
        "run": 9024,
        "registration": REG,
        "sources": [PINS[n] for n in (8998, 8999, 9003, 9007)],
        "seeds": [902401, 902402, 902403],
        "layout": "New SQL worlds and errors for the simulator. Same readers and bilingual development text as R9007.",
    }, obs | {
        "seeds": seeds,
        "actions": actions,
        "errors": errors,
        "params": learned(8999)["params"],
    }


if __name__ == "__main__":
    io.save(file(9024, "data"), *report())
