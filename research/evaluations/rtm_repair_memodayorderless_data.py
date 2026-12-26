"""R8987. Fresh paired transitions with histories exchangeable by design."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "c2e74f7835d8c8d88bbf184570286603b078fa51"
NAMES = ("data", "policy", "score", "verify")
ARMS = ("original", "reversed", "corrected", "correctedReversed", "analytic")
REGIMES = ("shared", "mixed", "independent")


def file(n, label):
    if n not in range(8987, 8991) or NAMES[n - 8987] != label:
        raise ValueError("Unknown order test")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayorderless-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8987]), PINS[n])


def labels(seeds):
    import rtm_repair_memodaymigration_data as orig

    return orig.labels(seeds)["source"]


def report():
    import rtm_repair_memodayalignment_data as aligned
    import rtm_repair_memodaycohort_data as train
    import rtm_repair_memodaymigration_data as orig
    import rtm_repair_memodayservice_data as served

    seeds = (898701, 898702, 898703)
    obs = orig.design(256, *seeds)
    earlier = np.r_[
        orig.read(8964)["seeds"],
        train.read(8968)["seeds"],
        aligned.read(8973)["seeds"],
        served.read(8980)["seeds"],
    ]
    if np.intersect1d(earlier, obs["seeds"]).size:
        raise ValueError("Repeated seed")
    return {
        "run": 8987,
        "registration": REG,
        "sources": [PINS[n] for n in (8964, 8968, 8973, 8980)],
        "seeds": seeds,
        "layout": "Held-out, paired transition regimes. Tree actions depend only on sums of the two historical votes and on observed diagnostic replies.",
    }, aligned.rollout(obs)


if __name__ == "__main__":
    io.save(file(8987, "data"), *report())
