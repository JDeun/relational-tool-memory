"""ARCHERFISH. Fixed mechanisms, visible U, and two counterfactual predictions.

Each new probe costs its full price. Historical revisions keep the purchased
actions fixed, even if a revised history would have induced a different plan.
Ties prefer stop, ordinary, intervention. A tied direction defaults to +1.
The mechanism implied by the selected pair is also a marginal MAP mechanism.
"""

import json
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import comb

SIGNS = (1, -1)
WORLDS = tuple(product(("U", "X"), SIGNS))
BOTH = ("ordinary", "do")
STOP = "."
FEE = Q(1, 64)
LIMIT = 4


def structural(cause, h, u, mode):
    """Set X before evaluating Y. Intervening never changes U."""
    if mode not in BOTH or cause not in ("U", "X"):
        raise ValueError("unknown mode or cause")
    x = u if mode == "ordinary" else -u
    return h * (x if cause == "X" else u)


@cache
def replay(records):
    """Unnormalized joint masses of (cause,h) and all raw (U,report) pairs."""
    weights = []
    for cause, h in WORLDS:
        mass = Q(1, 4)
        for mode, u, report in records:
            truth = structural(cause, h, u, mode)
            mass *= Q(7 if report == truth else 1, 16)  # U is uniform
        weights.append(mass)
    return tuple(weights)


def summary(records):
    return tuple(sum(u * z for op, u, z in records if op == name) for name in BOTH)


def positive(d):
    odds = Q(7) ** d
    return odds / (1 + odds)


@cache
def posterior(a, b):
    # The bijection (cause,h) -> (h, h if U else -h) gives independent
    # uniform signs a priori. Their signed evidence counts update separately.
    p, q = positive(a), positive(b)
    return (p * q, (1 - p) * (1 - q), p * (1 - q), (1 - p) * q)


def predict(a, b):
    i, j = (1 if a >= 0 else -1), (1 if b >= 0 else -1)
    return i, j, "U" if i == j else "X"


def check(records, state):
    weights = replay(records)
    prob = sum(weights)
    law = tuple(w / prob for w in weights)
    if law != posterior(*state) or summary(records) != state:
        raise ArithmeticError("posterior replay")
    i, j, guess = predict(*state)
    if law[WORLDS.index((guess, i))] != max(law):
        raise ArithmeticError("joint decision")
    by_cause = {
        c: sum(w for (v, _), w in zip(WORLDS, law) if v == c) for c in ("X", "U")
    }
    if by_cause[guess] != max(by_cause.values()):
        raise ArithmeticError("cause decision")
    if 0 in state and by_cause["U"] != Q(1, 2):
        raise ArithmeticError("single-regime aliasing")
    return i, j, guess


@cache
def solve(a, b, left, price, allowed):
    """Bellman optimization in the independent direction coordinates."""
    best, tree = max(posterior(a, b)), STOP
    if left:
        for mode in allowed:
            natural = mode == "ordinary"
            pos = Q(1, 8) + Q(3, 4) * positive(a if natural else b)
            net = -(FEE if natural else price)
            kids = []
            for z, p in zip(SIGNS, (pos, 1 - pos)):
                value, child = solve(
                    a + z * natural, b + z * (not natural), left - 1, price, allowed
                )
                net += p * value
                kids.append(child)
            if net > best:
                best, tree = net, (mode, *kids)
    return best, tree


@cache
def direct_value(law, left, price, allowed):
    """Independent structural Bellman check, retaining every latent world."""
    best = max(law)
    if left:
        for mode in allowed:
            value = -(FEE if mode == "ordinary" else price)
            for u, report in product(SIGNS, repeat=2):
                weights = tuple(
                    w * Q(7 if structural(c, h, u, mode) == report else 1, 16)
                    for (c, h), w in zip(WORLDS, law)
                )
                p = sum(weights)
                value += p * direct_value(
                    tuple(w / p for w in weights), left - 1, price, allowed
                )
            best = max(best, value)
    return best


def accuracy(n):
    """Mean fixed-sample MAP success for one initially unknown sign."""
    return sum(
        Q(comb(n, k) * 7**k, 8**n) * (1 if 2 * k > n else Q(1, 2) if 2 * k == n else 0)
        for k in range(n + 1)
    )


def fixed(price, allowed):
    def value(seq):
        i, j = seq.count("ordinary"), seq.count("do")
        return accuracy(i) * accuracy(j) - FEE * i - price * j

    plans = [s for n in range(LIMIT + 1) for s in product(allowed, repeat=n)]
    score = max(map(value, plans))
    ties = [s for s in plans if value(s) == score]
    tree = STOP
    for op in reversed(ties[0]):
        tree = (op, tree, tree)
    return score, tree, ties


def leaves(tree, records=()):
    if tree == STOP:
        yield records
    else:
        mode, pos, neg = tree
        for u, report in product(SIGNS, repeat=2):
            child = pos if u * report == 1 else neg
            yield from leaves(child, records + ((mode, u, report),))


def revise(records, index):
    """One wrong report. Undoing a change differs from removing its evidence."""
    op, u, z = records[index]
    prefix, suffix = records[:index], records[index + 1 :]
    state = summary(records)
    old = check(records, state)
    results = {}
    for name, delta, entry in (
        ("correct", -2, ((op, u, -z),)),
        ("undo", 2, ((op, u, z),)),
        ("redo", -2, ((op, u, -z),)),
        ("drop", 1, ()),
        ("reinsert", -1, ((op, u, -z),)),
    ):
        state = tuple(v + delta * u * z * (mode == op) for mode, v in zip(BOTH, state))
        pick = check(prefix + entry + suffix, state)
        results[name] = (state, pick)
    if (
        results["undo"] != (summary(records), old)
        or results["redo"] != results["correct"]
        or results["reinsert"] != results["correct"]
    ):
        raise ArithmeticError("nonreversible edit")
    return results


def evaluate(tree, price):
    out = defaultdict(Q)
    changes = {
        name: dict.fromkeys(("ordinary", "do", "cause", "either", "both"), Q())
        for name in ("correct", "drop")
    }
    restored = 0
    cause_by_truth = {"X": Q(), "U": Q()}
    total = Q()
    for records in leaves(tree):
        law = replay(records)
        mass = sum(law)
        total += mass
        i, j, guess = check(records, summary(records))
        for (c, h), w in zip(WORLDS, law):
            # The same event is evaluated in both settings. Neither target
            # is revealed until scoring. Both U signs receive equal weight.
            for u in SIGNS:
                first = i * u == structural(c, h, u, "ordinary")
                second = j * u == structural(c, h, u, "do")
                out["ordinary_hits"] += w * first / 2
                out["do_hits"] += w * second / 2
                out["joint"] += w * (first and second) / 2
            out["cause_hits"] += w * (guess == c)
            cause_by_truth[c] += 2 * w * (guess == c)
        for op in BOTH:
            out[op + "_checks"] += mass * sum(r[0] == op for r in records)
        if not records:
            out["no_edit"] += mass
        for idx in range(len(records)):
            edits = revise(records, idx)
            restored += 1
            for name, stats in changes.items():
                a, b, c = edits[name][1]
                diffs = (
                    a != i,
                    b != j,
                    c != guess,
                    a != i or b != j,
                    a != i and b != j,
                )
                for key, diff in zip(stats, diffs):
                    stats[key] += mass * diff / len(records)
    if total != 1:
        raise ArithmeticError("path mass")
    out["cost"] = FEE * out["ordinary_checks"] + price * out["do_checks"]
    out["net"] = out["joint"] - out["cost"]
    return {
        "score": dict(out),
        "cause_hits_by_truth": cause_by_truth,
        "changes": changes,
        "edit_paths_checked": restored,
        "tree": tree,
    }


def plans(price):
    result = {}
    for label, allowed in (
        ("ordinary", ("ordinary",)),
        ("do", ("do",)),
        ("both", BOTH),
    ):
        value, tree = solve(0, 0, LIMIT, price, allowed)
        row = evaluate(tree, price)
        if value != row["score"]["net"] or value != direct_value(
            (Q(1, 4),) * 4, LIMIT, price, allowed
        ):
            raise ArithmeticError("adaptation mismatch")
        result[label + "_adaptive"] = row
        best, scheduled, ties = fixed(price, allowed)
        row = evaluate(scheduled, price)
        if row["score"]["net"] != best or best > value:
            raise ArithmeticError("fixed mismatch")
        result[label + "_fixed"] = {**row, "tied_schedules": ties}
    return result


def study():
    # For any ordinary-only history, both causes give identical likelihood
    # at every h, even with perfect knowledge of the direction.
    for h, u in product(SIGNS, repeat=2):
        if structural("X", h, u, "ordinary") != structural("U", h, u, "ordinary"):
            raise ArithmeticError("ordinary aliasing")
        if structural("X", h, u, "do") == structural("U", h, u, "do"):
            raise ArithmeticError("missing intervention")
    records = (("ordinary", 1, 1), ("do", -1, -1))
    example = {"original": (summary(records), check(records, summary(records)))}
    example.update(revise(records, 1))
    return {
        "posterior_order": WORLDS,
        "revision_records": records,
        "revision_example_second_report": {
            name: {"predictions_and_cause": pick, "posterior": posterior(*state)}
            for name, (state, pick) in example.items()
        },
        "ordinary_price": FEE,
        "by_do_price": {str(p): plans(p) for p in (Q(1, 32), Q(1, 8))},
        "ordinary_only_cause_posterior": Q(1, 2),
        "tree": ["probe", "report times U positive", "report times U negative"],
        "stop": STOP,
        "ties": ["stop", "ordinary", "do"],
        "revision": "Uniform over purchased reports in each realized path. Changes versus original, no new checks. Undo and redo verified, drop removes the event.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
        )
    )
