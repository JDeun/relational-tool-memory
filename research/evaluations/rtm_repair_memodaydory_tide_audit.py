"""Scalar public Tide audit, independent of the generator and policy code.

Policy comparisons share the same four-mode law. For each decision only
its chosen response enters the posterior. The separate consistency check
requires a common explanation for released calls and the true target.
"""

from collections import Counter
from fractions import Fraction
from itertools import combinations

SEEDS = ("992101", "992102")
POLICIES = ("internal", "folded", "direct", "fixed", "zero", "mixture", "flat")
_N = 576


def _keys(obj, names):
    if type(obj) is not dict or obj.keys() != set(names):
        raise ValueError("Unexpected public Tide keys")


def _digits(s, n, alphabet):
    if type(s) is not str or len(s) != n or set(s) - set(alphabet):
        raise ValueError("Malformed public decision string")


def _index(u, size):
    return type(u) is int and 0 <= u < size


def _call(record, u, s):
    if (
        type(record) is not list
        or len(record) != 3
        or not _index(record[2], 2)
        or type(record[0]) is not int
        or record[0] != u
        or type(record[1]) is not int
        or record[1] != s
    ):
        raise ValueError("Wrong input, setting or result")
    return record[2]


def _effect(pair, u):
    if type(pair) is not list or len(pair) != 2:
        raise ValueError("A check must have both settings")
    return int(_call(pair[0], u, 0) != _call(pair[1], u, 1))


def _worlds(row):
    _keys(row, ("n", "x", "old", "anchor", "initial", "options"))
    n, x, opts = row["n"], row["x"], row["options"]
    if type(n) is not int or not 4 <= n <= 7:
        raise ValueError("Invalid number of variables")
    limit = 2**n
    if not _index(x, limit) or x in (0, limit - 1):
        raise ValueError("Invalid target")
    anchor = _call(row["anchor"], x, 0)
    old = row["old"]
    if type(old) is not list or len(old) != n + 1:
        raise ValueError("Missing old observations")
    p = _effect(old[0], 0)
    basis = tuple(2**i for i in range(n))
    h = tuple(
        b for b, pair in zip(basis, old[1:], strict=True) if _effect(pair, b) != p
    )
    if len(h) not in (1, 2):
        raise ValueError("Invalid old rule")
    initial = row["initial"]
    if (
        type(initial) is not list
        or not initial
        or type(initial[0]) is not list
        or not initial[0]
        or not _index(initial[0][0], limit)
    ):
        raise ValueError("Invalid initial observation")
    r = initial[0][0]
    d = _effect(initial, r)
    if (
        r in (x, 0)
        or type(opts) is not list
        or len(opts) != 3
        or any(not _index(u, limit) or u in (x, r) for u in opts)
        or len(set(opts)) != 3
        or 0 not in opts
        or not any((x ^ u) in basis for u in opts if u)
    ):
        raise ValueError("Illegal Tide inputs")

    def parity(m, u):
        return sum(bool(b & u) for b in m) % 2

    # Enumerate by subsets rather than encoded masks. Each satisfying subset
    # fixes q at the initial observation. An old rule may also occur as fresh.
    masks = list(combinations(basis, 1)) + list(combinations(basis, 2))
    swaps = [j for j in masks if len(j) == len(h) and set(j).isdisjoint(h)]
    mass = Counter({(j, q): Fraction(1, 8 * len(masks)) for j in masks for q in (0, 1)})
    for j in swaps:
        mass[j, p] += Fraction(1, 4 * len(swaps))
    for q in (p, 1 - p):
        mass[h, q] += Fraction(1, 4)
    worlds = []
    for (j, q), w in mass.items():
        if (q + parity(j, r)) % 2 == d:
            effects = tuple((q + parity(j, u)) % 2 for u in opts)
            worlds.append(((anchor + q + parity(j, x)) % 2, effects, w))
    old_target = (anchor + p + parity(h, x)) % 2
    return old_target, worlds


def _profile(worlds, flat=False):
    # Conditioning a uniform fresh law leaves equal mass on surviving rules.
    weights = [(y, e, Fraction(1) if flat else w) for y, e, w in worlds]
    total = sum(w for _, _, w in weights)
    prior = sum(y * w for y, _, w in weights) / total
    risks = []
    post = []
    for k in range(3):
        risk = Fraction(0)
        branches = {}
        for d in (0, 1):
            subset = [(y, w) for y, e, w in weights if e[k] == d]
            branch = sum(w for _, w in subset)
            if branch:
                prob = sum(w * y for y, w in subset) / branch
                branches[d] = prob
                risk += sum(w * (y - prob) ** 2 for y, w in subset) / total
        risks.append(risk)
        post.append(branches)
    return prior, risks, risks.index(min(risks)), post


def _validate(history, probes, choices, predictions, targets):
    if any(type(c) is not list or len(c) != _N for c in (history, probes, targets)):
        raise ValueError("Wrong validation split or length")
    if any(not _index(y, 2) for y in targets):
        raise ValueError("Invalid validation label")
    _keys(choices, SEEDS)
    _keys(predictions, SEEDS)
    for seed in SEEDS:
        _keys(choices[seed], POLICIES)
        for actions in choices[seed].values():
            _digits(actions, 2 * _N, "012")
        pred = predictions[seed]
        if (
            type(pred) is not dict
            or not {"mixture", "flat", "oracleAtInternal"} <= pred.keys()
        ):
            raise ValueError("Missing Bayesian predictions")
        for record in pred.values():
            _keys(record, ("bits", "defer"))
            for text in record.values():
                _digits(text, 2 * _N, "01")


def _visited(i, row, probes, choices, worlds, target):
    visited = {
        s[k]
        for policies in choices.values()
        for s in policies.values()
        for k in (2 * i, 2 * i + 1)
    }
    _keys(probes, visited)
    effects = {
        int(k): _effect(pair, row["options"][int(k)]) for k, pair in probes.items()
    }
    if not any(
        y == target and all(e[k] == d for k, d in effects.items()) for y, e, _ in worlds
    ):
        raise ValueError("Released checks and target are inconsistent")
    return effects


def _verify(index, pred, prob):
    positive = prob > Fraction(1, 2)
    deferred = Fraction(1, 4) <= prob <= Fraction(3, 4)
    if pred["bits"][index] != str(int(positive)) or pred["defer"][index] != str(
        int(deferred)
    ):
        raise ValueError(
            "Bayesian prediction or deferral disagrees with public evidence"
        )


def _trust(prob, old_target):
    return prob if old_target else 1 - prob


def _update(metrics, prob, trust, old, target):
    after = _trust(prob, old)
    metrics["posteriorRisk"] += prob * (1 - prob)
    metrics["brier"] += (prob - target) ** 2
    metrics["saturated"] += int(prob in (0, 1))
    metrics["uncertain"] += int(prob not in (0, 1))
    metrics["correct"] += int((prob > Fraction(1, 2)) == target)
    metrics["deferred"] += int(Fraction(1, 4) <= prob <= Fraction(3, 4))
    metrics["trustBelowHalf"] += int(after < Fraction(1, 2))
    metrics["trustDeclined"] += int(after < trust)


def audit(history, probes, choices, predictions, targets):
    """Check sealed choices and outputs. Policy counts include both languages."""
    _validate(history, probes, choices, predictions, targets)
    base = Counter()
    results = {seed: {name: Counter() for name in POLICIES} for seed in SEEDS}
    for i, row in enumerate(history):
        target = targets[i]
        old, worlds = _worlds(row)
        observed = _visited(i, row, probes[i], choices, worlds, target)
        prior, risks, best, post = _profile(worlds)
        _, _, flat_best, flat_post = _profile(worlds, flat=True)
        trust = _trust(prior, old)
        base["correct"] += int((prior > Fraction(1, 2)) == target)
        base["oldCorrect"] += int(old == target)
        base["trustBelowHalf"] += int(trust < Fraction(1, 2))
        base["trustEqualHalf"] += int(trust == Fraction(1, 2))
        base["trustBelowOne"] += int(trust < 1)
        base["brier"] += (prior - target) ** 2
        for seed in SEEDS:
            actions = choices[seed]
            pred = predictions[seed]
            for k in (2 * i, 2 * i + 1):
                if (
                    int(actions["mixture"][k]) != best
                    or int(actions["flat"][k]) != flat_best
                ):
                    raise ValueError("Incorrect Bayesian action or tie break")
                for policy, s in actions.items():
                    arm = int(s[k])
                    d = observed[arm]
                    prob = post[arm][d]
                    if policy == "flat":
                        _verify(k, pred["flat"], flat_post[arm][d])
                    elif policy in ("mixture", "internal"):
                        label = "mixture" if policy == "mixture" else "oracleAtInternal"
                        _verify(k, pred[label], prob)
                    metrics = results[seed][policy]
                    metrics["priorRisk"] += prior * (1 - prior)
                    metrics["selectedRisk"] += risks[arm]
                    _update(metrics, prob, trust, old, target)

    base["brier"] = float(base["brier"] / _N)
    base["trustBelowHalfFraction"] = base["trustBelowHalf"] / _N
    for policies in results.values():
        for metrics in policies.values():
            for key in ("priorRisk", "selectedRisk", "posteriorRisk", "brier"):
                metrics[key] = float(metrics[key] / (2 * _N))
            metrics["trustDeclinedFraction"] = metrics["trustDeclined"] / (2 * _N)
    return {
        "episodes": _N,
        "rows": 2 * _N,
        "prior": dict(base),
        "seeds": {s: {k: dict(m) for k, m in v.items()} for s, v in results.items()},
    }
