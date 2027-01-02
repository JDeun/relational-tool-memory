"""R8980. Two held-out mixed policy migrations with bilingual tool reports."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "3d99fc2c2763b318a25b1261b3f6a3c9cc681100"
NAMES = ("data", "extra", "qwen", "gemma", "policy", "score", "verify")
MODELS = ("qwen", "gemma")
ARMS = ("off", "aligned", "analytic", "external")


def file(n, label):
    if n not in range(8980, 8987) or NAMES[n - 8980] != label:
        raise ValueError("Bad service stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayservice-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8980]), PINS[n])


def labels(seeds):
    from rtm_repair_memodayalignment_data import labels as rebuild

    return {"target": rebuild(seeds)["target"][1].reshape(16, 32)}


def report():
    import rtm_repair_memodayalignment_data as prev
    import rtm_repair_memodaycohort_data as train
    import rtm_repair_memodaymigration_data as orig

    seeds = np.random.default_rng(898001).integers(1, 2**31, size=2)
    old = prev.read(8973)
    earlier = np.r_[old["seeds"], train.read(8968)["seeds"], orig.read(8964)["seeds"]]
    if np.intersect1d(seeds, earlier).size or len(np.unique(seeds)) != 2:
        raise ValueError("Repeated world")
    rng = np.random.default_rng(898002)
    corrupt = np.array(
        [rng.permutation([True] * 6 + [False] * 18) for _ in seeds]
    ).reshape(16, 3)
    rng = np.random.default_rng(898003)
    order = np.stack([rng.permutation(4) for _ in range(16)])
    frozen = {
        k: v
        for k, v in old.items()
        if k.startswith(("qwen_", "gemma_")) or k in ("questions", "reports")
    }
    return {
        "run": 8980,
        "registration": REG,
        "sources": [PINS[n] for n in (8964, 8968, 8973)],
        "seeds": [898001, 898002, 898003],
        "layout": "Two mixed environments, eight groups each. Error flags used only by SQL service. Four paths per group in randomized order. Same reports and heads.",
    }, frozen | {"seeds": seeds, "corrupt": corrupt, "order": order}


if __name__ == "__main__":
    io.save(file(8980, "data"), *report())
