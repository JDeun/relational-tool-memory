"""NAOS. Separate mechanism prevalence from successful event linkage."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product

ENVS = {"A": (Q(1, 4), Q(1)), "B": (Q(3, 4), Q(1, 3))}
MODES = ("call", "event", "history")


def links(alpha, eta, mode, events):
    """Each link refers to its own original event. A miss draws a fresh J."""
    shared = mode == "history" or (mode == "event" and events == 1)
    if mode not in MODES or events not in (1, 2):
        raise ValueError("link scope or event count")
    weights = defaultdict(Q)
    weights[0, 0] = 1 - alpha
    for bits in product((0, 1), repeat=1 if shared else 2):
        hits = sum(bits)
        weights[bits * 2 if shared else bits] += (
            alpha * eta**hits * (1 - eta) ** (len(bits) - hits)
        )
    return weights


def event(s, mask):
    """Sum over original J, integrating each independent fresh J analytically."""
    rows = defaultdict(Q)
    for j, prob in ((1, Q(3, 4)), (-1, Q(1, 4))):
        # Conditioned on S, a new J has expected sign 1/2.
        rates = [43 + (6 * j if retained else 3) * s for retained in (1, *mask)]
        for x in product((0, 1), repeat=len(rates)):
            mass = prob
            for bit, rate in zip(x, rates, strict=True):
                mass *= Q(rate if bit else 50 - rate, 50)
            rows[x] += mass
    return rows


def law(alpha, eta, mode, events):
    rows = defaultdict(Q)
    for (first, second), weight in links(alpha, eta, mode, events).items():
        for s in (-1, 1):
            if events == 1:
                for x, prob in event(s, (first, second)).items():
                    rows[x] += weight * prob / 2
            else:
                # One h per word. Stationarity makes S7 uniform at either h.
                for h in (Q(1, 8), Q(7, 8)):
                    for t in (-1, 1):
                        mass = weight * (h if s != t else 1 - h) / 4
                        left = event(s, (first,))
                        right = event(t, (second,))
                        for x, p in left.items():
                            for y, q in right.items():
                                rows[x + y] += mass * p * q
    if sum(rows.values()) != 1 or min(rows.values()) < 0:
        raise ArithmeticError("invalid probability")
    return rows


def moment(rows, indices):
    total = Q(0)
    for x, mass in rows.items():
        for i in indices:
            mass *= Q(50 * x[i] - 43, 6)
        total += mass
    return total


def observe(one, two):
    # Y has mean V conditional on the sign reaching the recorder.
    e01 = moment(one, (0, 1))
    e12 = moment(one, (1, 2))
    e4 = moment(two, (0, 1, 2, 3))
    if (
        e01 != moment(one, (0, 2))
        or e01 != moment(two, (0, 1))
        or e01 != moment(two, (2, 3))
    ):
        raise ArithmeticError("inconsistent pair marginal")
    return {"y01": e01, "y12": e12, "y0123": e4}


def identify(obs, mode):
    # A repeated read gives conditional product 1 on a link and 1/4 on a miss.
    a = (4 * obs["y01"] - 1) / 3
    within = (4 * obs["y12"] - 1) / 3
    across = (16 * obs["y0123"] - 1 - 6 * a) / 9
    if within != (across if mode == "call" else a) or (
        mode == "history" and across != a
    ):
        raise ArithmeticError("link moment")
    if not a or mode == "history":
        return {"alpha_eta": a, "identified": False}
    # With independent link trials across events, across = alpha * eta**2.
    return {
        "alpha_eta": a,
        "identified": True,
        "alpha": a * a / across,
        "eta": across / a,
    }


def compare(a, b):
    tv = sum(abs(a[x] - b[x]) for x in a) / 2
    correct = sum(max(a[x], b[x]) for x in a) / 2
    if a.keys() != b.keys() or correct != (1 + tv) / 2:
        raise ArithmeticError("total variation")
    return {"tv": tv, "hit": correct}


def study():
    result = {}
    for mode in MODES:
        out = {}
        data = {}
        for name, (alpha, eta) in ENVS.items():
            one = law(alpha, eta, mode, 1)
            two = law(alpha, eta, mode, 2)
            obs = observe(one, two)
            estimate = identify(obs, mode)
            if estimate["identified"] and (estimate["alpha"], estimate["eta"]) != (
                alpha,
                eta,
            ):
                raise ArithmeticError("parameter recovery")
            out[name] = {**obs, **estimate}
            data[name] = (one, two)
        out["one"] = compare(data["A"][0], data["B"][0])
        out["two"] = compare(data["A"][1], data["B"][1])
        result[mode] = out
    return result


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
