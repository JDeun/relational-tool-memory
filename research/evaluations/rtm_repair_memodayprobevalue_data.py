"""R9014. Seal the environment and tie order independently of learned priorities."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaypriority_data as orig
from rtm_prefix_locks import PINS

labels = orig.labels

REG = "ae9c76e4ab57d0636e628c2b6fc8fafe7787e868"
NAMES = ("data", "fit", "policy", "score", "verify")
ARMS = ("learned", "random", "reversed", "off", "mixture", "oracle", "matched")
RATES = orig.RATES


def file(n, label):
    if n not in range(9014, 9019) or NAMES[n - 9014] != label:
        raise ValueError("Unexpected probe value stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayprobevalue-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9014]), PINS[n])


def design(n):
    seeds = np.random.default_rng(901401).integers(1, 2**31, size=n)
    rng = np.random.default_rng(901402)
    a = np.stack([rng.permutation(8)[:3] for _ in range(8 * n)]).reshape(n, 8, 3)
    rng = np.random.default_rng(901403)
    noise = np.stack(
        [rng.permutation([True] * 6 + [False] * 18) for _ in range(n)]
    ).reshape(n, 8, 3)
    rng = np.random.default_rng(901404)
    order = np.stack([rng.permutation(8) for _ in range(n)])
    return {"seeds": seeds, "actions": a, "corrupt": noise, "order": order}


def report():
    from rtm_repair_memodaypacked_data import read as packed
    from rtm_repair_memodayvetopeer_data import read as protected

    old = orig.read(8998)
    obs = design(512)
    past = np.r_[
        old["train_seeds"],
        old["seeds"],
        protected(9003)["seeds"],
        packed(9007)["seeds"],
    ]
    if np.intersect1d(past, obs["seeds"]).size or np.unique(obs["seeds"]).size != 512:
        raise ValueError("Repeated evaluation seeds")
    return {
        "run": 9014,
        "registration": REG,
        "sources": [PINS[n] for n in (8998, 9003, 9007)],
        "seeds": list(range(901401, 901405)),
        "layout": "Environment seeds, three ordered local addresses per group, six errors per 24 potential positions for environment only and randomized group tie order. No labels or service responses.",
    }, obs


if __name__ == "__main__":
    io.save(file(9014, "data"), *report())
