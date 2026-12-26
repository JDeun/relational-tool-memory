"""R8968. Generate a separate supervised mixed-regime training partition."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "a8b058506ae716655ea4b543d06e249ac8ac54aa"
NAMES = ("data", "fit", "policy", "score", "verify")
ARMS = ("full", "off", "shuffled", "separate", "analytic", "independent")
REGIMES = ("shared", "mixed", "independent")


def file(n, label):
    if n not in range(8968, 8973) or label != NAMES[n - 8968]:
        raise ValueError("Unknown cohort stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaycohort-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8968]), PINS[n])


def training(obs, held):
    from rtm_repair_memodaymigration_policy import priors
    from rtm_repair_memodaymigration_sql import Service, labels
    from rtm_repair_memodaymigration_tree import plan

    if np.intersect1d(obs["seeds"], held).size:
        raise ValueError("Overlapping training and evaluation worlds")
    prior, _ = priors(obs["history"], obs["changed"])
    _, trees = plan(prior, "free")
    rows, targets = [], []
    for w, seed in enumerate(obs["seeds"]):
        actions = np.empty((8, 3), dtype=np.int64)
        responses = np.empty((8, 3, 3), dtype=np.int64)
        with Service(seed, 1) as db:
            for g in range(8):
                node = 0
                times = [0] * 8
                for t in range(3):
                    a = int(trees[w, g, node])
                    row = db.query(g * 8 + a, times[a], obs["corrupt"][w, g, t])
                    times[a] += 1
                    actions[g, t] = a
                    responses[g, t] = row
                    node = 2 * node + 1 + int(row[1] == row[2])
        rows.append((actions, responses))
        targets.append(labels(seed, 1)["source"])
    return {k: obs[k] for k in ("seeds", "history", "changed")} | {
        "actions": np.stack([a for a, _ in rows]),
        "observed": np.stack([r for _, r in rows]),
        "y": np.stack(targets),
    }


def report():
    import rtm_repair_memodaymigration_data as old

    seeds = (896801, 896802, 896803)
    obs = old.design(1024, *seeds)
    return {
        "run": 8968,
        "registration": REG,
        "sources": [PINS[8964]],
        "seeds": seeds,
        "layout": "1024 independent training worlds, mixed regime only. Free mixed-prior planner queries three orders per group. Old receipts, flags, actions, observations, supervised source labels. No prior or posterior is an input feature.",
    }, training(obs, old.read(8964)["seeds"])


if __name__ == "__main__":
    io.save(file(8968, "data"), *report())
