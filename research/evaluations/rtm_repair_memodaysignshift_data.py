"""R9042. Blind signed relations learned from control inputs, without clean target labels."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaysignshift_sql as sql
from rtm_prefix_locks import PINS
from rtm_repair_memodaytwincause_data import diff

REG = "0745d13a9548d27a1488ffc0b34aeecdf2f78516"
NAMES = ("data", "fit", "policy", "score", "verify")
ARMS = ("adaptive", "frozen", "none", "fresh", "bayes", "restart")
RATES = ((0.45, 0.05), (0.45, 0.05), (0.45, 0.05), (0.35, 0.15))


def file(n, label):
    if n not in range(9042, 9047) or NAMES[n - 9042] != label:
        raise ValueError("Unexpected stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaysignshift-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9042]), PINS[n])


def structure(seed, r):
    group, sign = sql.graph(seed + 1)
    if r == 2:
        return sql.graph(seed + 3)
    return group, sql.reverse(group, sign, seed + 2) if r in (1, 3) else sign


def observe(n, seed, rates, relation, paired):
    with sql.Service(sql.hidden(n, seed, *rates, *relation)) as db:
        old, report = db.observe()
        a = sql.probes(old, report, seed + 1)
        reply = db.check(a)
    return {"d": diff(old, report), "a": a, "y": reply if paired else reply[0]}


def stack(items):
    return {k: np.stack([r[k] for r in items]) for k in items[0]}


def collect():
    history = []
    recent = []
    test = []
    for j in range(24):
        seed = 90420000 + j * 1000
        history.append(observe(384, seed + 10, RATES[0], structure(seed, 0), False))
        for r, rates in enumerate(RATES):
            start = seed + 100 * (r + 1)
            relation = structure(seed, r)
            recent.append(observe(96, start + 10, rates, relation, False))
            test.append(observe(128, start + 12, rates, relation, True))
    out = stack(history)
    for prefix, rows in (("new_", recent), ("test_", test)):
        for k, v in stack(rows).items():
            out[prefix + k] = v.reshape(24, 4, *v.shape[1:]).swapaxes(0, 1)
    return {k: v.astype(np.int8) for k, v in out.items()}


def report():
    return {
        "run": 9042,
        "registration": REG,
        "sources": [],
        "seed": 90420000,
        "layout": "Only discrepancy bits, selected probes and their responses. 24 structures. History and adaptation omit all labels and second-twin responses. Evaluation replays two monitors against identical observations.",
    }, collect()


if __name__ == "__main__":
    io.save(file(9042, "data"), *report())
