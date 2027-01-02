"""PIKEPERCH. Transfer of a frozen two-probe policy under changed sharing."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from typing import NamedTuple

STATES = tuple(product((0, 1), repeat=3))
COMMANDS = tuple(range(5))
STOP = -1
OPTIONS = (STOP, *COMMANDS)
RATES = (Q(1, 8), Q(7, 8))
FEES = (Q(1, 8), Q(1, 4), Q(1, 2))
TESTS = tuple((s, a, b, s ^ a, s ^ b) for s, a, b in STATES)
TARGETS = tuple(
    tuple(1 - 2 * v for v in (a, b, s ^ a, 1 ^ s ^ b)) for s, a, b in STATES
)


def prior(lam):
    """Unnormalized integer weights. Independent prior denominators are 64."""
    if not 0 <= lam <= 1:
        raise ValueError("invalid mixture")
    k, d = lam.numerator, lam.denominator
    return tuple(
        (d - k) * 3 ** (3 - sum(state)) + k * {0: 48, 3: 16}.get(sum(state), 0)
        for state in STATES
    )


def normalize(weights):
    total = sum(weights)
    return tuple(Q(v, total) for v in weights)


def observe(weights, cmd, bit):
    """A fresh independent error with probability 1/8 on every call."""
    if cmd not in COMMANDS or bit not in (0, 1):
        raise ValueError("invalid probe")
    return tuple(
        w * (7 if row[cmd] == bit else 1) for w, row in zip(weights, TESTS, strict=True)
    )


def terminal(weights, n):
    total = sum(weights)
    signs = []
    hits = 0
    for j in range(n):
        pos = sum(w for w, t in zip(weights, TARGETS, strict=True) if t[j] > 0)
        signs.append(1 if 2 * pos >= total else -1)
        hits += max(pos, total - pos)
    return hits, tuple(signs)


def predict(weights, n=4):
    return terminal(weights, n)[1]


class Plan(NamedTuple):
    first: int
    on_zero: int
    on_one: int
    answers: tuple


def command(plan, first_reply):
    if first_reply not in (0, 1):
        raise ValueError("binary reply required")
    return plan.on_one if first_reply else plan.on_zero


def answer(plan, replies):
    expected = 0 if plan.first == STOP else 1 + int(command(plan, replies[0]) != STOP)
    if len(replies) != expected or any(b not in (0, 1) for b in replies):
        raise ValueError("wrong response path")
    return plan.answers[sum(b * (2 - i) for i, b in enumerate(replies))]


class Score(NamedTuple):
    hits: Q
    all_hits: Q
    calls: Q

    def net(self, fee):
        return self.hits - fee * self.calls


@cache
def evaluate(plan, weights):
    """Replay only the probes chosen by the plan. Keep its answers unchanged."""
    n = len(plan.answers[0])
    hits = all_hits = calls = total = 0

    def visit(mass, path, cmd):
        nonlocal hits, all_hits, calls, total
        if cmd == STOP:
            predictions = answer(plan, path)
            scale = 8 ** (2 - len(path))
            for w, truth in zip(mass, TARGETS, strict=True):
                correct = sum(
                    a == b for a, b in zip(predictions, truth[:n], strict=True)
                )
                hits += scale * w * correct
                all_hits += scale * w * (correct == n)
                calls += scale * w * len(path)
                total += scale * w
            return
        for bit in (0, 1):
            visit(
                observe(mass, cmd, bit),
                path + (bit,),
                command(plan, bit) if not path else STOP,
            )

    visit(weights, (), plan.first)
    if total != sum(weights) * 64:
        raise ArithmeticError("lost probability mass")
    return Score(*(Q(v, total) for v in (hits, all_hits, calls)))


class Branch(NamedTuple):
    hits: int
    calls: int
    answers: tuple


def options(weights, n):
    """Mass after first reply still has one denominator of eight outstanding."""
    hits, a = terminal(weights, n)
    out = {STOP: Branch(8 * hits, 0, (a, a))}
    for cmd in COMMANDS:
        left, right = (terminal(observe(weights, cmd, b), n) for b in (0, 1))
        out[cmd] = Branch(left[0] + right[0], 8 * sum(weights), (left[1], right[1]))
    return out


def optimize(weights, n, fee, mode):
    if mode not in ("stop", "adaptive", "fixed", "adaptive_two", "fixed_two"):
        raise ValueError("unknown policy")
    if n not in (1, 4) or fee < 0:
        raise ValueError("unsupported objective")

    def utility(hits, calls):
        return hits * fee.denominator - calls * fee.numerator

    root = 64 * sum(weights)
    choices = []
    if not mode.endswith("_two"):
        hit, a = terminal(weights, n)
        choices.append((utility(64 * hit, 0), 0, Plan(STOP, STOP, STOP, (a,) * 4), ()))
    allowed = COMMANDS if mode.endswith("_two") else OPTIONS
    for first in () if mode == "stop" else COMMANDS:
        branches = [options(observe(weights, first, b), n) for b in (0, 1)]

        def value(i, c, branches=branches):
            b = branches[i][c]
            return utility(b.hits, b.calls)

        if mode.startswith("fixed"):
            scores = {c: value(0, c) + value(1, c) for c in allowed}
            best = tuple(c for c in allowed if scores[c] == max(scores.values()))
            winners = (best, best)
        else:
            winners = []
            for i in (0, 1):
                peak = max(value(i, c) for c in allowed)
                winners.append(tuple(c for c in allowed if value(i, c) == peak))
            winners = tuple(winners)
        # Branch probabilities are positive. A tied stop strictly reduces calls.
        a, b = (w[0] for w in winners)
        l, r = branches[0][a], branches[1][b]
        calls = root + l.calls + r.calls
        plan = Plan(first, a, b, l.answers + r.answers)
        choices.append((utility(l.hits + r.hits, calls), calls, plan, winners))
    top = min(choices, key=lambda v: (-v[0], v[1], v[2][:3]))
    return top[2], top[3], Q(top[0], root * fee.denominator)


def solve(weights, n, fee, mode="adaptive"):
    return optimize(weights, n, fee, mode)[0]


def row(old, new, n, fee):
    true = prior(new)
    policies = {}
    settings = [
        ("old", old, "adaptive"),
        ("middle", Q(1, 2), "adaptive"),
        ("oracle", new, "adaptive"),
    ]
    settings.extend(
        (mode, new, mode) for mode in ("stop", "fixed", "adaptive_two", "fixed_two")
    )
    for name, assumption, mode in settings:
        weights = prior(assumption)
        plan, ties, optimal = optimize(weights, n, fee, mode)
        if evaluate(plan, weights).net(fee) != optimal:
            raise ArithmeticError("independent path audit failed")
        scores = evaluate(plan, true)
        policies[name] = {
            "commands": plan[:3],
            "answers": plan.answers,
            "continuation_optima": ties,
            "hits": str(scores.hits),
            "all_hits": str(scores.all_hits),
            "calls": str(scores.calls),
            "net": str(scores.net(fee)),
        }

    def net(name):
        return Q(policies[name]["net"])

    gaps = {k: net("oracle") - net(k) for k in policies}
    if min(gaps.values()) < 0:
        raise ArithmeticError("exceeded true-prior optimum")
    for label, control in (("oracle", "fixed"), ("adaptive_two", "fixed_two")):
        d = policies[label]
        ties = d["continuation_optima"]
        d["strictly_different_paid_commands"] = bool(
            ties
            and not set(ties[0]).intersection(ties[1])
            and all(STOP not in x for x in ties)
        )
        d["gain_over_fixed"] = str(net(label) - net(control))
    return {
        "old": str(old),
        "actual": str(new),
        "n": n,
        "fee": str(fee),
        "policies": policies,
        "net_loss": {k: str(v) for k, v in gaps.items()},
    }


def audit():
    rows = [row(old, 1 - old, n, f) for old, n, f in product(RATES, (1, 4), FEES)]
    averages = []
    for n in (1, 4):
        for fee in (*FEES, None):
            group = [
                r for r in rows if r["n"] == n and (fee is None or r["fee"] == str(fee))
            ]
            averages.append(
                {
                    "n": n,
                    "fee": str(fee) if fee else "all",
                    "loss": {
                        k: str(sum(Q(r["net_loss"][k]) for r in group) / len(group))
                        for k in ("old", "middle")
                    },
                }
            )
    return {
        "cases": rows,
        "mean_loss": averages,
        "strict_command_case_indices": {
            name: [
                i
                for i, r in enumerate(rows)
                if r["policies"][name]["strictly_different_paid_commands"]
            ]
            for name in ("oracle", "adaptive_two")
        },
        "note": "Commands are [first, after 0, after 1], -1 means stop. Answers are ordered 00,01,10,11 with terminal branches repeated. Case indices are zero-based.",
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False, separators=(",", ":")))
