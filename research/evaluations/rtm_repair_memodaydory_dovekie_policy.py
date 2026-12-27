"""DOVEKIE. Commit a sequential check policy for one signed prediction path.

The adaptive tree maximizes worst-case net gain over keeping the current
answer. Forced one- and two-call controls maximize worst-case absolute net
subject to their call budgets, as in TANDEM. The objective of each tree
is affine in the unknown overlap, so its minimum is at an endpoint. At
fixed drift and calibration, call probabilities do not vary with overlap.
Use all 38 trees and resolve ties by fewer expected calls then tree text.
"""

from fractions import Fraction as Q
from functools import lru_cache
from math import lcm

import numpy as np
import rtm_repair_memodaydory_tandem_policy as tp
from rtm_repair_memodaydory_gudgeon_policy import memory

NAMES = ("safe", "independent", "robust", "driftOnly", "joint")
_RULES = {tree: tp._action(tree) for tree in tp._TREES}
_FIRST = tuple(tree for tree, (_, counts) in _RULES.items() if counts == (1,) * 4)
_ALWAYS = tuple(tree for tree, (_, counts) in _RULES.items() if counts == (2,) * 4)


@lru_cache(maxsize=512)
def _table(laws):
    """Memoize by complete immutable laws, never by score bucket alone."""
    if len(laws) not in (1, 2) or any(len(law) != 4 for law in laws):
        raise ValueError("one or two laws over four potential signal pairs")
    scale = lcm(*(p.denominator for law in laws for row in law for p in row))
    # Integer ranks in units of 1/(64*scale), including a cost per call.
    endpoints = []
    for law in laws:
        if any(min(row) < 0 or len(row) != 2 for row in law):
            raise ValueError("invalid correction probabilities")
        pairs = tuple(tuple(int(p * scale) for p in row) for row in law)
        masses = tuple(sum(row) for row in pairs)
        if sum(masses) != scale or (endpoints and masses != endpoints[0][0]):
            raise ValueError("overlap may not change signal probabilities")
        endpoints.append((masses, pairs, sum(row[0] for row in pairs)))

    absolute, relative = {}, {}
    for tree, (bits, counts) in _RULES.items():
        calls = sum(n * mass for n, mass in zip(counts, masses, strict=True))
        net, gain = [], []
        for _, pairs, keep in endpoints:
            hits = sum(row[b] for row, b in zip(pairs, bits, strict=True))
            value = 64 * hits - calls
            net.append(value)
            gain.append(value - 64 * keep)
        absolute[tree] = (-min(net), calls, tree)
        relative[tree] = (-min(gain), calls, tree)

    adaptive = min(relative, key=relative.get)
    first = min(_FIRST, key=absolute.get)
    always = min(_ALWAYS, key=absolute.get)
    bits, counts = _RULES[adaptive]
    assert relative[adaptive][0] <= 0
    return (
        int(counts[0] > 0),
        int(counts[0] == 2),
        int(counts[2] == 2),
        *_RULES[first][0][::2],
        *_RULES[always][0],
        *bits,
    )


def _alternatives(d, errors, sensor):
    """Error rates are P(E=1 | D=0) and P(E=1 | D=1) in this stratum."""
    e0, e1 = errors
    e = (1 - d) * e0 + d * e1
    low, high = max(Q(0), e + d - 1), min(e, d)
    x = d * e1

    def law(overlap):
        return tp._law(e, d, overlap, sensor)

    joint = law(x)
    return {
        "safe": _table((joint, law((x + high) / 2))),
        "independent": _table((law(e * d),)),
        "robust": _table((law(low), law(high))),
        "driftOnly": _table((tp._law(Q(0), d, Q(0), sensor),)),
        "joint": _table((joint,)),
    }


def policies(training, ht, hv, oof, query):
    """Return five int64 arrays [requests, modes, 13] before seeing any signals.

    Scores already incorporate the inferred polarity. The training target
    is polarity-adjusted by TANDEM's fit. Nothing flips the scores again.
    """
    oof, query = np.asarray(oof), np.asarray(query)
    for scores, history in ((oof, ht), (query, hv)):
        if (
            scores.shape != (len(history["tools"]), 2)
            or scores.dtype != np.float64
            or not np.isfinite(scores).all()
        ):
            raise ValueError(
                "finite float64 signed scores in local mode order required"
            )
    cutoffs, errors = tp._fit(training, memory(ht), tp._rates(ht), oof)
    rates = tp._rates(hv)
    calibration = tuple(tp._sensor(rows) for rows in hv["cal"])
    result = {name: np.empty((*query.shape, 13), dtype=np.int64) for name in NAMES}
    memo = {}
    for i, tool in enumerate(hv["tools"]):
        if not 0 <= tool < len(calibration):
            raise ValueError("unknown tool")
        for mode in (0, 1):
            d = rates[i, mode]
            if d not in cutoffs:
                raise ValueError("unknown drift stratum")
            high = int(abs(query[i, mode]) >= cutoffs[d])
            key = d, errors[d, high], calibration[tool]
            if key not in memo:
                memo[key] = _alternatives(*key)
            for name, table in memo[key].items():
                result[name][i, mode] = table
    return result
