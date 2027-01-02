"""R8973. Hold out fresh group transitions and query the actual selected orders."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "2f24f945c9674cad03634804007691b265f7bdfd"
REGIMES = ("shared", "mixed", "independent")
ARMS = ("off", "full", "aligned", "analytic", "external", "independent")
NAMES = ("data", "extra", "qwen", "gemma", "policy", "score", "verify")
MODELS = ("qwen", "gemma")


def file(n, label):
    if n not in range(8973, 8980) or NAMES[n - 8973] != label:
        raise ValueError("Unknown alignment stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayalignment-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8973]), PINS[n])


def labels(seeds):
    from rtm_repair_memodaymigration_data import labels as clean
    from rtm_repair_memodaynewexit_data import layout

    source = clean(seeds)["source"]
    truth = layout()[0]
    return {"source": source, "target": truth[np.arange(64), :, source]}


def rollout(obs):
    from rtm_repair_memodaymigration_policy import priors
    from rtm_repair_memodaymigration_sql import Service
    from rtm_repair_memodaymigration_tree import plan

    prior, _ = priors(obs["history"], obs["changed"])
    _, trees = plan(prior, "free")
    n = len(obs["seeds"])
    actions = np.empty((3, n, 8, 3), dtype=np.int64)
    observed = np.empty((*actions.shape, 3), dtype=np.int64)
    for r, w in np.ndindex(3, n):
        with Service(obs["seeds"][w], r) as db:
            for g in range(8):
                idx = 0
                count = [0] * 8
                for t in range(3):
                    a = trees[w, g, idx]
                    reply = db.query(8 * g + a, count[a], obs["corrupt"][w, g, t])
                    count[a] += 1
                    actions[r, w, g, t] = a
                    observed[r, w, g, t] = reply
                    idx = 2 * idx + 1 + int(reply[2] == reply[1])
    return {k: obs[k] for k in ("seeds", "history", "changed")} | {
        "actions": actions,
        "observed": observed,
        "trees": trees,
    }


def report():
    import rtm_repair_memodaycohort_data as net
    import rtm_repair_memodaymigration_data as old
    import rtm_repair_memodaynewexit_data as panels

    seeds = (897301, 897302, 897303)
    obs = old.design(128, *seeds)
    previous = np.r_[net.read(8968)["seeds"], old.read(8964)["seeds"]]
    if np.intersect1d(obs["seeds"], previous).size:
        raise ValueError("World overlap")
    frozen = panels.read(8948)
    rows = {
        k: v
        for k, v in frozen.items()
        if k.startswith(("qwen_", "gemma_")) or k in ("questions", "reports")
    }
    return {
        "run": 8973,
        "registration": REG,
        "sources": [PINS[n] for n in (8948, 8964, 8968)],
        "seeds": seeds,
        "layout": "New source worlds, reused bilingual texts and readouts. Only SQL observations of the mixed free planner are provided. Three regimes share histories, first three queries per group are sequential.",
    }, rows | rollout(obs)


if __name__ == "__main__":
    io.save(file(8973, "data"), *report())
