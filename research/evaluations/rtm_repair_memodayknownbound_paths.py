"""R9507. Exact likelihoods and excess correct for misaligned reference errors."""

from fractions import Fraction as F
from itertools import product

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayknown_theory as prior
from rtm_prefix_locks import PINS

REG = "4a4161224a0dd6a6fa518d48928bb12e03809bd6"
NAMES = ("paths", "verify")


def file(n, label):
    if n not in (9507, 9508) or label != NAMES[n - 9507]:
        raise ValueError("Invalid certificate")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayknownbound-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9507]), PINS[n])


def path(bits, fixed):
    state = prior.FIRST
    for bit in bits:
        ref = prior.solve(state, fixed)[1]
        state = prior.advance(state, ref, bit)
    return state


def local(q, err):
    """Joint masses of a target being persistent or changed and its reply."""
    return ((1 - q, q), ((1 - q) * (1 - err), q * err), ((1 - q) * err, q * (1 - err)))


def joint(state, scenario):
    t, d, c, e = state
    result = [[F(0), F(0)] for _ in range(3)]
    for q, err in prior.REGIMES:
        control = (err, F(13, 64), q)[scenario]
        rows = local(q, err)
        prob = (
            sum(rows[1]) ** (t - d)
            * sum(rows[2]) ** d
            * control**e
            * (1 - control) ** (c - e)
            / 2
        )
        for i, (keep, flip) in enumerate(rows):
            result[i][0] += prob * keep / (keep + flip)
            result[i][1] += prob * flip / (keep + flip)
    return result


def evaluate(fixed):
    gains = [F(0)] * 3
    mass = []
    rows = []
    for bits in product((0, 1), repeat=8):
        state = path(bits, fixed)
        t, d, c, e = state
        rows.append(state)
        pick = [p > F(1, 2) for p in prior.belief(c, e)[0]]
        prob = []
        for s in range(3):
            j = joint(state, s)
            prob.append(sum(j[0]))
            gains[s] += sum(
                n * (b - a)
                for n, (a, b), change in zip((32 - t, t - d, d), j, pick, strict=True)
                if change
            )
        mass.append(prob)
    return rows, mass, gains


def report():
    theory = prior.read(9501)
    policies = (-1, int(theory["best"]), 0)
    rows, mass, gain = map(list, zip(*(evaluate(k) for k in policies), strict=True))
    probability = F(1, 10) / gain[0][0]
    if not 0 <= probability <= 1:
        raise ValueError("Infeasible mixing weight")
    margins = [probability * x for x in gain[0]]
    return {
        "run": 9507,
        "registration": REG,
        "sources": [PINS[9501], PINS[9505]],
        "arms": prior.ARMS,
        "scenarios": prior.SCENARIOS,
        "layout": "Policy by eight-bit transcript in lexicographic order. Terminal (t,d,c,e), exact ordered reply probabilities, expected gains vs keeping old, worst expected loss. Mixture plays adaptive with the given probability and otherwise keeps old.",
    }, {
        "state": np.array(rows),
        "mass": np.array(mass, dtype=str),
        "gain": np.array(gain, dtype=str),
        "worstLoss": np.array([-min(x) for x in gain], dtype=str),
        "mix": np.array(str(probability)),
        "mixedGain": np.array(margins, dtype=str),
    }


if __name__ == "__main__":
    io.save(file(9507, "paths"), *report())
