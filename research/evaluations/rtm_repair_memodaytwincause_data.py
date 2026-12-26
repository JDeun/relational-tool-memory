"""R9037. Identical observed histories from two different hidden causes."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS
from rtm_repair_memodaytwincause_sql import Service, generate

REG = "df32ccca4fb3e6c2b664942554fe281390d76160"
NAMES = ("data", "fit", "policy", "score", "verify")
RATES = ((0.45, 0.05), (0.35, 0.15), (0.55, 0.05), (0.30, 0.30))
ARMS = (
    "learned",
    "noTransfer",
    "random",
    "trainingPrior",
    "knownPrior",
    "samePlan",
    "observationsOnly",
)


def file(n, label):
    if n not in range(9037, 9042) or NAMES[n - 9037] != label:
        raise ValueError("Unexpected stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaytwincause-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9037]), PINS[n])


def actions(n, seed):
    a = np.random.default_rng(seed).permuted(np.tile(np.arange(8), (n, 1)), axis=1)
    return np.sort(a[:, :2], axis=1)


def diff(old, report):
    if old.shape != report.shape or old.ndim != 3 or old.shape[1:] != (8, 8):
        raise ValueError("Expected two groups of histories")
    d = old ^ report
    if not np.all(d == d[..., :1]):
        raise ValueError("Inconsistent within-group switches")
    return d[..., 0]


def report():
    n = 8192
    a = actions(n, 903702)
    with Service(generate(n, 903701, *RATES[0])) as db:
        old, r = db.observe()
        checked = db.check(a)
        truth = db.truth()
    return {
        "run": 9037,
        "registration": REG,
        "sources": [],
        "seeds": [903701, 903702],
        "layout": "Training only. Two paired worlds share history, public diagnostics and two randomly selected control inputs. Truth from a separate SQL query.",
    }, {"old": old, "report": r, "actions": a, "checked": checked, "truth": truth}


if __name__ == "__main__":
    io.save(file(9037, "data"), *report())
