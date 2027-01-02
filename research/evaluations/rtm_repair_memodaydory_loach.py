"""LOACH. Acquire noisy evidence about routing or polarity, with exact tie audits."""

import json
from fractions import Fraction as Q
from itertools import product
from typing import NamedTuple

BITS = tuple(product((0, 1), repeat=3))
INPUTS = tuple(product((1, -1), repeat=2))
STOP = -1
COMMANDS = (0, 1, 2)
OPTIONS = (STOP, *COMMANDS)
P = (Q(1, 4), Q(1, 2), Q(3, 4))
SHARING = (Q(0), Q(1, 2), Q(1))
ERROR = (Q(0), Q(1, 8), Q(1, 4))
FEES = (Q(0), Q(1, 8), Q(1, 2))
LENGTHS = (1, 4, 8)


def outputs(state):
    swap, flip1, flip2 = state
    return tuple(
        x[sensor ^ swap] * (1 - 2 * flip)
        for x in INPUTS
        for sensor, flip in enumerate((flip1, flip2))
    )


TABLE = tuple(map(outputs, BITS))


def prior(p, sharing):
    masses = []
    for state in BITS:
        n = sum(state)
        independent = p**n * (1 - p) ** (3 - n)
        shared = (p if n else 1 - p) if n in (0, 3) else Q()
        masses.append(sharing * shared + (1 - sharing) * independent)
    if sum(masses) != 1 or min(masses) < 0:
        raise ArithmeticError("invalid prior")
    return tuple(masses)


def observe(weights, cmd, reply, error):
    # Keep joint mass. Each repeated check uses new independent noise.
    return tuple(
        w * (1 - error if state[cmd] == reply else error)
        for state, w in zip(BITS, weights, strict=True)
    )


class Terminal(NamedTuple):
    hits: Q
    tie_count: Q
    signs: tuple


def terminal(weights, n):
    mass = sum(weights)
    hits = ties = Q()
    answers = []
    for col in range(n):
        pos = sum((w for w, v in zip(weights, TABLE, strict=True) if v[col] > 0), Q())
        neg = mass - pos
        answers.append(1 if pos >= neg else -1)
        hits += max(pos, neg)
        if pos == neg:
            ties += mass
    return Terminal(hits, ties, tuple(answers))


class Plan(NamedTuple):
    first: int
    on_zero: int
    on_one: int
    hits: Q
    calls: Q
    ties: Q

    def net(self, fee):
        return self.hits - fee * self.calls

    def order(self):
        # Fewer expected checks first, then command order. For a fixed
        # first command, this stops on any tied response branch.
        return self.calls, self.first, self.on_zero, self.on_one


def plans(weights, error, n):
    leaf = terminal(weights, n)
    policies = [Plan(STOP, STOP, STOP, leaf.hits, Q(), leaf.tie_count)]
    for first in COMMANDS:
        branches = []
        for received in (0, 1):
            branch = observe(weights, first, received, error)
            prob = sum(branch)
            if not prob:
                raise ValueError("first response has zero probability")
            stop = terminal(branch, n)
            options = {STOP: (stop.hits, Q(), stop.tie_count)}
            for follow in COMMANDS:
                children = [observe(branch, follow, z, error) for z in (0, 1)]
                if sum(map(sum, children)) != prob:
                    raise ArithmeticError("lost response mass")
                a, b = [terminal(child, n) for child in children]
                options[follow] = (a.hits + b.hits, prob, a.tie_count + b.tie_count)
            branches.append(options)
        for left, right in product(OPTIONS, repeat=2):
            h0, c0, t0 = branches[0][left]
            h1, c1, t1 = branches[1][right]
            policies.append(Plan(first, left, right, h0 + h1, 1 + c0 + c1, t0 + t1))
    return policies


def families(pool):
    fixed = [v for v in pool if v.on_zero == v.on_one]
    twice = [v for v in pool if v.on_zero != STOP and v.on_one != STOP]
    return {
        "stop": [v for v in pool if v.first == STOP],
        "once": [v for v in fixed if v.first != STOP and v.on_zero == STOP],
        "at_most_one": [v for v in fixed if v.on_zero == STOP],
        "fixed": [*fixed],
        "adaptive": pool,
        "fixed_two": [v for v in twice if v.on_zero == v.on_one],
        "adaptive_two": twice,
    }


def winners(pool, fee):
    top = max(v.net(fee) for v in pool)
    return sorted((v for v in pool if v.net(fee) == top), key=Plan.order)


def describe(best, fee):
    a = best[0]
    return {
        "commands": a[:3],
        "hits": str(a.hits),
        "calls": str(a.calls),
        "net": str(a.net(fee)),
        "optimal_plans": len(best),
        "expected_answer_ties": str(a.ties),
    }


def contrast(best, fee, suffix):
    # A fixed optimum is available iff some optimal adaptive plan uses
    # the same continuation on both branches (including stopping).
    flexible = best["adaptive" + suffix]
    a = flexible[0]
    b = best["fixed" + suffix][0]
    gain = a.net(fee) - b.net(fee)
    strict = all(v.on_zero != v.on_one for v in flexible)
    if gain < 0 or strict != (gain > 0):
        raise ArithmeticError("inconsistent nesting")
    root = [v for v in flexible if v.first == a.first]
    choices = [sorted({v[k] for v in root}) for k in (1, 2)]
    if len(root) != len(choices[0]) * len(choices[1]):
        raise ArithmeticError("continuations should optimize independently")
    if suffix and (a.calls != 2 or b.calls != 2 or gain != a.hits - b.hits):
        raise ArithmeticError("unequal forced budgets")
    return {
        "gain": str(gain),
        "first_options": sorted({v.first for v in flexible}),
        "continuations_at_selected_first": choices,
        "different": a.on_zero != a.on_one,
        "different_commands": a.on_zero != a.on_one and STOP not in a[1:3],
        "different_required": strict,
        "different_only_by_tie": a.on_zero != a.on_one and not strict,
    }


def case(p, sharing, error, n, fee, classes):
    best = {name: winners(family, fee) for name, family in classes.items()}
    return {
        "p": str(p),
        "lambda": str(sharing),
        "error": str(error),
        "questions": n,
        "fee": str(fee),
        "policies": {name: describe(wins, fee) for name, wins in best.items()},
        "optional": contrast(best, fee, ""),
        "forced": contrast(best, fee, "_two"),
    }


def summarize(rows, mode):
    values = [Q(r[mode]["gain"]) for r in rows]
    high = max(values)
    examples = [i for i, r in enumerate(rows) if r[mode]["different_commands"]]
    strict = [i for i in examples if values[i] > 0]
    return {
        "settings": len(rows),
        "strict": sum(x > 0 for x in values),
        "equal": values.count(0),
        "max_gain": str(high),
        "max_case_index": values.index(high),
        "different_continuations": sum(r[mode]["different"] for r in rows),
        "different_paid_commands": len(examples),
        "different_only_by_tie": sum(r[mode]["different_only_by_tie"] for r in rows),
        "different_paid_strict": len(strict),
        "different_paid_example_index": max(
            strict or examples, key=values.__getitem__, default=None
        ),
        "adaptive_optimum_ties": sum(
            r["policies"]["adaptive_two" if mode == "forced" else "adaptive"][
                "optimal_plans"
            ]
            > 1
            for r in rows
        ),
        "by_fee": {
            str(fee): sum(
                v > 0 for r, v in zip(rows, values, strict=True) if r["fee"] == str(fee)
            )
            for fee in FEES
        },
    }


def audit():
    rows = []
    for p, sharing, error, n in product(P, SHARING, ERROR, LENGTHS):
        classes = families(plans(prior(p, sharing), error, n))
        group = [case(p, sharing, error, n, f, classes) for f in FEES]
        if len({r["forced"]["gain"] for r in group}) != 1:
            raise ArithmeticError("common fee changed a two-check gain")
        rows.extend(group)
    if len(rows) != 243:
        raise ArithmeticError("missing setting")
    return {
        "command_order": ["swap", "flip1", "flip2"],
        "inputs": INPUTS,
        "optional": summarize(rows, "optional"),
        "forced": summarize(rows, "forced"),
        "forced_strict_distinct_fee_free": sum(
            r["forced"]["different_required"] for r in rows[::3]
        ),
        "cases": rows,
        "note": "Commands are [first, after 0, after 1], -1 means stop. Ties favor fewer expected checks, then lexicographic order. Indices refer to cases. Forced gains repeat across fees. Unreachable leaves carry no tie mass.",
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False, separators=(",", ":")))
