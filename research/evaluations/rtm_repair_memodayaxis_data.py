"""R8991. Hold out two source worlds for an intervention on known report texts."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "cce8c9ad64b97fb7338eb57fc3aa185a41f56d6d"
MODELS = ("qwen", "gemma")
NAMES = ("data", "extra", "qwen", "gemma", "policy", "score", "verify")
ARMS = ("plain", "internal", "external", "erased", "swapped", "late", "analytic")


def file(n, label):
    if n not in range(8991, 8998) or NAMES[n - 8991] != label:
        raise ValueError("Unknown axis stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayaxis-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8991]), PINS[n])


def labels(seeds):
    from rtm_repair_memodayalignment_data import labels as reconstruct

    return reconstruct(seeds)["target"][1]


def report():
    import rtm_repair_memodayalignment_data as prev
    import rtm_repair_memodaycohort_data as training
    import rtm_repair_memodaymigration_data as old
    import rtm_repair_memodayorderless_data as test
    import rtm_repair_memodaypairedhint_data as hints
    import rtm_repair_memodayservice_data as timed
    from rtm_repair_memodayservice_policy import reference

    seeds = (899101, 899102, 899103)
    new = old.design(2, *seeds)
    earlier = np.concatenate(
        [
            src.read(n)["seeds"]
            for src, n in [
                (old, 8964),
                (training, 8968),
                (prev, 8973),
                (timed, 8980),
                (test, 8987),
            ]
        ]
    )
    if np.intersect1d(earlier, new["seeds"]).size:
        raise ValueError("Duplicate evaluation seeds")
    obs = reference({"seeds": new["seeds"], "corrupt": new["corrupt"].reshape(16, 3)})
    return {
        "run": 8991,
        "registration": REG,
        "sources": [PINS[n] for n in (8955, 8964, 8968, 8973, 8980, 8987)],
        "seeds": seeds,
        "layout": "Reused questions and balanced reference pairs. Two new mixed source worlds and only three actual SQL probes per eight policies. No targets.",
    }, hints.read(8955) | {
        k: obs[k] for k in ("history", "changed", "actions", "replies")
    } | {"seeds": new["seeds"]}


if __name__ == "__main__":
    io.save(file(8991, "data"), *report())
