"""R9408. Exact prefix laws conditioned on past activity and the environment."""

from math import comb

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayblindmirror_data as previous
from rtm_prefix_locks import PINS
from rtm_repair_memodayeighthvalue_fit import candidate, rank

REG = "db25f93dac36ab97c4067068df9b237a4fabaf87"
NAMES = ["data", "score", "verify"]


def file(n, label):
    if n not in range(9408, 9411) or label != NAMES[n - 9408]:
        raise ValueError("Invalid memodaymirrorbound stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaymirrorbound-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9408]), PINS[n])


BITS = 1 << np.arange(7)
WORDS = (np.arange(128)[:, None] & BITS) > 0


def laws(affected, group, institution):
    if any(
        a.shape != (7,) or a.dtype != np.bool_ for a in (affected, group, institution)
    ):
        raise ValueError("Expected boolean membership on seven sites")
    prob = np.zeros((6, 128))
    for j, mask in ((0, group), (5, institution)):
        for side in (False, True):
            prob[j, (affected & (mask == side)) @ BITS] += 0.5
    prob[3, affected @ BITS] = 1
    prob[4, 0] = 1
    valid = ~WORDS[:, ~affected].any(1)
    prob[2, valid] = 2.0 ** (-int(affected.sum()))
    prob[1, valid] = 1
    for tenant in (False, True):
        subset = affected & (institution == tenant)
        size = int(subset.sum())
        count = WORDS[:, subset].sum(1)
        options = np.array([comb(16 - size, 8 - k) for k in range(size + 1)])
        prob[1] *= options[count] / comb(16, 8)
    return prob


def strict(bank, live, i):
    order, old, now = rank(bank["totals"][i], bank["tie"][i])
    masks = np.stack((np.arange(32) < 16, live["group"][i]))
    first = np.zeros((128, 32), np.int8)
    first[:, order[:7]] = np.where(WORDS, -1, 1) * bank["oldTruth"][i, order[:7]]
    return np.array([candidate(a, order, old, now, masks)[0] for a in first], np.int8)


def report():
    bank, live = previous.read(9404), previous.read(9405)
    sites = live["order"][:, :7]
    affected = np.take_along_axis(bank["affected"], sites, axis=1)
    group = np.take_along_axis(bank["hidden"], sites, axis=1)
    prob = np.stack([laws(affected[i], group[i], sites[i] < 16) for i in range(128)])
    choice = np.stack([strict(bank, live, i) for i in range(128)])
    return {
        "run": 9408,
        "registration": REG,
        "sources": [PINS[k] for k in (9404, 9405)],
        "layout": "Probability of each true seven-bit change word by history and world. Strict suspect rank by observable change word, or -1.",
    }, {"prob": prob, "choice": choice, "affected": affected}


if __name__ == "__main__":
    io.save(file(9408, "data"), *report())
