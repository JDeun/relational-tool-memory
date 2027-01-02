"""TANDEM. Commit each signal tree using historical pairs and this request alone."""

from collections import Counter
from fractions import Fraction as Q
from itertools import product

import numpy as np
import rtm_repair_memodaydory_bridle as br
from rtm_repair_memodaydory_gudgeon_policy import memory

_BITS = (0, 1)
_LEAF = ("0", "1")
_TWO = ("00", "01", "10", "11")
_BRANCH = _LEAF + _TWO
_TREES = _LEAF + tuple(a + "/" + b for a, b in product(_BRANCH, repeat=2))
_COST = Q(1, 64)


def _sensor(calibration):
    """P(signal1, signal2 | disturbance), including correlated measurement errors."""
    counts = Counter(tuple(row) for row in calibration)
    if any(len(k) != 3 or set(k) - set(_BITS) for k in counts):
        raise ValueError("Invalid probe calibration")
    rows = []
    for d in _BITS:
        row = [counts[d, a, b] for a, b in product(_BITS, repeat=2)]
        if not sum(row):
            raise ValueError("Missing calibration level")
        rows.append(tuple(Q(n, sum(row)) for n in row))
    return tuple(rows)


def _law(e, d, x, sensor):
    """Return joint masses of each signal pair and the necessary XOR correction."""
    # For D=0, the correction is E. For D=1, the correction is 1-E.
    zero = (1 - e - d + x, e - x)
    one = (x, d - x)
    if min(*zero, *one) < 0:
        raise ValueError("Impossible overlap")
    return tuple(
        tuple(a * zero[y] + b * one[y] for y in _BITS)
        for a, b in zip(*sensor, strict=True)
    )


def _action(tree):
    """One adaptive action and a call count for each potential signal pair."""
    if tree in _LEAF:
        return (int(tree),) * 4, (0,) * 4
    branches = tree.split("/")
    outcomes = tuple(
        int(bit) for branch in branches for bit in branch.ljust(2, branch[0])
    )
    calls = tuple(len(branch) for branch in branches for _ in _BITS)
    return outcomes, calls


def _table(laws):
    """Optimize the worst net hit rate over one point or two feasible endpoints."""

    def rank(tree):
        bits, counts = _action(tree)
        payoffs = []
        for law in laws:
            hits = sum(row[b] for row, b in zip(law, bits, strict=True))
            calls = sum(sum(row) * n for row, n in zip(law, counts, strict=True))
            payoffs.append(hits - _COST * calls)
        # Marginal signal distribution is fixed across the two couplings.
        return -min(payoffs), calls, tree

    ranks = {tree: rank(tree) for tree in _TREES}
    adaptive = min(_TREES, key=ranks.get)
    first = min((a + "/" + b for a, b in product(_LEAF, repeat=2)), key=ranks.get)
    always = min((a + "/" + b for a, b in product(_TWO, repeat=2)), key=ranks.get)
    bits, counts = _action(adaptive)
    return (
        int(counts[0] > 0),
        int(counts[0] == 2),
        int(counts[2] == 2),
        *_action(first)[0][::2],
        *_action(always)[0],
        *bits,
    )


def _alternatives(d, errors, sensor):
    e0, e1 = errors
    e = (1 - d) * e0 + d * e1

    # Preserve both error marginals even for the independence comparison.
    def law(x):
        return _law(e, d, x, sensor)

    return {
        "joint": _table((law(d * e1),)),
        "independent": _table((law(d * e),)),
        "robust": _table((law(max(Q(0), e + d - 1)), law(min(e, d)))),
    }


def _rates(history):
    rates = []
    for modes, refs in zip(history["events"], history["refs"], strict=True):
        row = []
        for events, ref in zip(modes, refs, strict=True):
            rel = br.infer(events, ref)
            if rel is None or not rel.tested:
                raise ValueError("Unresolved disturbance prior")
            row.append(rel.drift)
        rates.append(row)
    return np.asarray(rates, dtype=object)[np.asarray(history["tools"], dtype=np.int64)]


def _binary(data, shape):
    x = np.asarray(data)
    if x.shape != shape or x.dtype.kind not in "biu" or not np.isin(x, _BITS).all():
        raise ValueError("Expected paired binary training observations")
    return x.astype(np.int64)


def _fit(training, estimates, rates, oof):
    forced = _binary(training["forced"], oof.shape)
    drift = _binary(training["drift"], oof.shape)
    clean = np.take_along_axis(forced, estimates[..., 0], axis=1)
    if "observed" in training and not np.array_equal(training["observed"], clean):
        raise ValueError("Forced and selected training outcomes disagree")
    error = (oof > 0) != (clean ^ estimates[..., 1])
    magnitude = np.abs(oof)
    cutoffs, errors = {}, {}
    for d in set(rates.flat):
        group = rates == d
        cutoffs[d] = np.median(magnitude[group])
        high = magnitude >= cutoffs[d]
        for bucket in _BITS:
            pair = []
            for observed in _BITS:
                selected = group & (high == bucket) & (drift == observed)
                # Half-weight per rendering, then add one success and one failure.
                pair.append(Q(int(error[selected].sum()) + 2, int(selected.sum()) + 4))
            errors[d, bucket] = tuple(pair)
    return cutoffs, errors


def policies(training, ht, hv, oof, query):
    """Return 13 committed decisions per held-out row and mode for four policies."""
    oof, query = np.asarray(oof), np.asarray(query)
    for scores, history in ((oof, ht), (query, hv)):
        if (
            scores.shape != (len(history["tools"]), 2)
            or scores.dtype.kind != "f"
            or not np.isfinite(scores).all()
        ):
            raise ValueError("Expected finite signed scores in local mode order")
    cutoffs, errors = _fit(training, memory(ht), _rates(ht), oof)
    rates = _rates(hv)
    calibration = [_sensor(rows) for rows in hv["cal"]]
    baseline = memory(hv)[:, :, 2:].copy()
    result = {k: np.empty_like(baseline) for k in ("joint", "independent", "robust")}
    memo = {}
    for i, t in enumerate(hv["tools"]):
        for m in _BITS:
            d = rates[i, m]
            if d not in cutoffs:
                raise ValueError("Unknown disturbance stratum")
            high = int(abs(query[i, m]) >= cutoffs[d])
            key = (d, high, calibration[t])
            if key not in memo:
                memo[key] = _alternatives(d, errors[d, high], calibration[t])
            for name, table in memo[key].items():
                result[name][i, m] = table
    result["driftOnly"] = baseline
    return result
