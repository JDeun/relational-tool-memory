"""R7345. Distinguish rule identification from assigning a label to a rule."""

import numpy as np
import rtm_repair_ruleprobe_data as src
from rtm_repair_ruleprobe_programs import pack, predict
from rtm_repair_ruleprobe_tools import execute

io, PINS = src.io, src.PINS
REG = "7d55d22291c87ce1cc05de1f4d433b3c22b01074"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-rulefactor-{label}.json"


DEST = file(7345, "policy")


def decompose(polarity, out, reply):
    equal = (out == reply).all(1)
    swap = (out == reply[::-1]).all(1)
    full = 4 * equal + swap
    same = (polarity[:, None] == polarity[None, :]).all(-1)
    average = (same @ full) / same.sum(1)
    return np.stack([np.ones(len(out)), equal | swap, average, full])


def scores(polarity, signs, channels, matches):
    prior = 1 + 6 * (polarity[None] == signs[:, None]).all(-1)
    weight = prior[:, None, :] * channels[None]
    mass = np.einsum("hmk,qka->hqma", weight, matches)
    a, b = np.moveaxis(mass, -1, 0)
    ratio = np.divide(
        a - b, a + b, out=np.zeros_like(a, dtype=float), where=(a + b) > 0
    )
    support = (a + b)[0, :, 3] > 0
    fallback = np.where(support, ratio[:, :, 3], ratio[:, :, 0])
    return np.concatenate((ratio, fallback[..., None]), axis=-1), support


def policy(d):
    # All inputs here are prior outcomes, tool-test results or current requests.
    plausible, old = src.plan(d["historyExample"], d["probes"])
    active = old["chosen"][:, 2]
    if not np.array_equal(old["chosen"], d["chosen"]):
        raise ValueError("Changed design")
    observed = src.observe(d["probes"], np.tile(np.arange(4), (16, 1)), execute)
    np.testing.assert_array_equal(
        observed[np.arange(16)[:, None], d["chosen"]], d["observed"]
    )
    score = np.empty((4, 4, 2, 128, 5))
    survivors = np.empty((4, 16), dtype=int)
    supported = np.empty((4, 128), dtype=bool)
    slot = d["index"][:, :2] @ np.array([2, 1])
    for s, (pairs, polarity) in enumerate(plausible):
        tickets = slot == s
        signs = d["receipt"][old["reindex"][s]] * src.STATES[:4]
        match = np.stack(
            [predict(x)[pairs] == pack(y) for x, y in d["example"][tickets]]
        )
        for j in range(4):
            out = predict(d["probes"][s, j])[pairs]
            reply = np.array([pack(y) for y in observed[s, j]])
            for swap in (0, 1):
                channels = decompose(polarity, out, reply[::-1] if swap else reply)
                values, support = scores(polarity, signs, channels, match)
                score[j, :, swap][:, tickets] = values
                if not swap:
                    survivors[j, s] = np.count_nonzero(channels[3])
                    supported[j, tickets] = support
                else:
                    np.testing.assert_array_equal(supported[j, tickets], support)
    return {
        "observed": observed,
        "score": score,
        "supported": supported,
        "survivors": survivors,
        "active": active,
    }


def inputs():
    return io.load(src.DEST, PINS[7339])


def report():
    return {
        "run": 7345,
        "registration": REG,
        "sources": [PINS[7339]],
        "layout": "Four separate worlds of 32 actual calls, one per candidate index. Score by candidate, receipt signs, returned pair swapped, request and method (history, unsigned, direction, full, history if no support).",
    }, policy(inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
