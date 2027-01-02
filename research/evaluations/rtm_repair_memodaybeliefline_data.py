"""R9128. Conditional change probabilities for three possible rollback mechanisms."""

from fractions import Fraction
from itertools import product
from math import comb

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS
from rtm_repair_memodaywal_route import inspect

REG = "0dba0ab2d5175d48292c0859bfc126d05214363f"
NAMES = ("data", "policy", "qwen", "actions", "score", "verify")
ARMS = ("soft", "hard", "line", "guard", "majority", "direct17", "erased")
REGIMES = ("line", "oneException", "newOrder", "twoExceptions")


def file(n, label):
    if n not in range(9128, 9134) or NAMES[n - 9128] != label:
        raise ValueError("Invalid belief stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaybeliefline-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9128]), PINS[n])


def shuffled(h):
    # Given the number that changed, a particular ordered bit stream of h
    # successes on the eight distinct sites is hypergeometric without C(8,h).
    prob = joint = Fraction(0)
    for n in range(h, 25 + h):
        mass = Fraction(1 if n in (0, 32) else 2, 64)
        mass *= Fraction(comb(24, n - h), comb(32, n))
        prob += mass
        joint += mass * Fraction(n - h, 24)
    return float(prob), float(joint)


def compile_paths():
    axis = np.arange(32)
    masks = (axis[None, :] >= np.arange(1, 33)[:, None]).astype(int)
    line = np.concatenate([masks, 1 - masks])
    paths = np.array(list(product((0, 1), repeat=8)))
    rank = np.empty_like(paths)
    like = np.empty((256, 3))
    p = np.empty((256, 32))
    guess = np.zeros((256, 4, 32), np.int8)
    for j, bits in enumerate(paths):
        stream = iter(bits)
        response, record = inspect(
            axis, lambda sites, stream=stream: [next(stream) for _ in sites], 0
        )
        sampled = record[:, 0]
        rank[j] = sampled
        d = (line[:, sampled] != bits).sum(1)
        good = line[d == 0]
        near = line[d == 1]
        a, b = shuffled(int(bits.sum()))
        like[j] = len(good) / 64, (24 * len(good) + len(near)) / 2048, a
        # Of 24 unobserved exceptions, 23 retain the queried prediction and
        # one reverses it. A one-error path spent its exception in the probes.
        mass = (
            good.sum(0) / 64 + (22 * good.sum(0) + len(good) + near.sum(0)) / 2048 + b
        )
        p[j] = mass / like[j].sum()
        p[j, sampled] = bits
        majority = np.full(32, int(bits.sum() > 4))
        majority[sampled] = bits
        guess[j] = np.stack(
            [
                np.round(p[j], 12) > 0.5,
                response,
                response if len(good) else majority,
                majority,
            ]
        )
    np.testing.assert_allclose(like.sum(0), 1, atol=1e-12)
    return {
        "ranks": rank,
        "bits": paths,
        "likelihood": like,
        "posterior": p,
        "candidate": guess,
    }


def report():
    return {
        "run": 9128,
        "registration": REG,
        "sources": [PINS[9125]],
        "layout": "All possible three-wave inspection paths. Observation ranks, bits, likelihood by line/exception/shuffle, posterior change by rank under equal hypothesis priors. Decisions: thresholded posterior, single boundary, contradiction guard and majority. Exact ties keep old.",
    }, compile_paths()


if __name__ == "__main__":
    io.save(file(9128, "data"), *report())
