"""BASIL. Enumerate complete sign assignments for the noisy link study."""

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from fractions import Fraction
from itertools import product
from math import prod
from operator import itemgetter
from typing import NamedTuple

STOP = ("stop",)
PASSIVE = ("stop", "D+", "V+", "K+")
ACTIVE = ("stop", "D+", "D-", "V+", "V-", "K+", "K-")
COST_DENOMINATOR = 64
PRIORS = (Fraction(1, 5), Fraction(1, 2), Fraction(4, 5))
CAUSES = ("common", "forward")

type History = tuple[int, ...]
type Truth = tuple[int, int, int]


class Event(NamedTuple):
    weight: int
    truth: Truth
    history: History
    replies: dict[str, int]


class Plan(NamedTuple):
    action: str
    answers: dict[int, Truth]


def signs(positive: int, total: int = 16) -> tuple[tuple[int, int], ...]:
    return ((1, positive), (-1, total - positive))


def events(
    cause: str, q: Fraction, *, perfect: bool = False, independent: bool = False
) -> Iterator[Event]:
    """Each atom has the same implicit denominator, 4 * q.denominator * 4 * 16**9."""
    if cause not in CAUSES:
        raise ValueError(cause)
    draws = product(
        signs(1, 2),
        signs(1, 2),  # X, Y
        signs(11),
        signs(13),
        signs(12),
        signs(12),  # A, B, C errors and E
        signs(q.numerator, q.denominator),
        signs(13),
        signs(3, 4),  # L, M error, sharing
        signs(15),
        signs(15),
        signs(13),
        signs(12),  # F, final D error, V and K errors
    )
    for atom in draws:
        values, weights = zip(*atom, strict=True)
        x, y, a, b, c, e, link, m, gate, f, d, v, k = values
        u = x * e
        report = link if perfect else link * m
        share = not independent and link == gate == 1
        normal = u if share else x * f
        inverted = -u if share and cause == "forward" else normal
        yield Event(
            prod(weights),
            (x, y, x * y),
            (x * a, y * b, x * y * c, u, report),
            {
                "stop": 0,
                "D+": normal * d,
                "D-": inverted * d,
                "V+": y * v,
                "V-": y * v,
                "K+": x * y * k,
                "K-": x * y * k,
            },
        )


def option(action: str, branches: dict[int, Counter[Truth]]) -> tuple[int, Plan]:
    """Optimize answers per reply and compare actions in integer mass units."""
    answers = {}
    right = total = 0
    for reply, counts in branches.items():
        # Truth begins with (X, Y), so tuple order implements the answer tie rule.
        answer = min(counts, key=lambda truth: (-counts[truth], truth))
        answers[reply] = answer
        right += counts[answer]
        total += counts.total()
    return COST_DENOMINATOR * right - (total if action != "stop" else 0), Plan(
        action, answers
    )


def learn(
    model: Iterable[Event], actions: tuple[str, ...] = ACTIVE, *, blind: bool = False
) -> dict[History, Plan]:
    """Marginalize all unrequested replies before comparing expected scores."""
    evidence = defaultdict(lambda: {a: defaultdict(Counter) for a in actions})
    for event in model:
        history = event.history[:-1] if blind else event.history
        row = evidence[history]
        for action, branches in row.items():
            branches[event.replies[action]][event.truth] += event.weight

    policy = {}
    for history, row in evidence.items():
        choices = (option(action, branches) for action, branches in row.items())
        # max keeps the first equal score in the declared action order.
        policy[history] = max(choices, key=itemgetter(0))[1]
    return policy


def score(
    actual: Iterable[Event],
    policy: dict[History, Plan],
    stop: dict[History, Plan],
    *,
    blind: bool = False,
) -> dict[str, str]:
    counts = Counter()
    total = 0
    for event in actual:
        history = event.history[:-1] if blind else event.history
        action, answers = policy[history]
        answer = answers[event.replies[action]]
        correct = answer == event.truth
        stopped = stop[event.history].answers[0] == event.truth
        weight = event.weight
        total += weight
        counts["joint"] += weight * correct
        counts["hit"] += weight * sum(
            a == t for a, t in zip(answer, event.truth, strict=True)
        )
        counts["fixed"] += weight * (correct and not stopped)
        counts["lost"] += weight * (stopped and not correct)
        if action != "stop":
            counts["calls"] += weight
            counts[action[0]] += weight
            counts["flip"] += weight * action.endswith("-")

    rates = {
        name: Fraction(counts[name], total)
        for name in ("joint", "fixed", "lost", "calls", "flip", "D", "V", "K")
    }
    rates["hit"] = Fraction(counts["hit"], 3 * total)
    rates["net"] = rates["joint"] - rates["calls"] / COST_DENOMINATOR
    return {name: str(rate) for name, rate in rates.items()}


def compare(cause: str, q: Fraction) -> dict[str, dict[str, str]]:
    actual = list(events(cause, q))
    stop = learn(actual, STOP)
    other = "forward" if cause == "common" else "common"
    return {
        "stop": score(actual, stop, stop),
        "passive": score(actual, learn(actual, PASSIVE), stop),
        "active": score(actual, learn(actual), stop),
        "wrong": score(actual, learn(events(other, q)), stop),
        "perfect": score(actual, learn(events(cause, q, perfect=True)), stop),
        "blind": score(actual, learn(actual, blind=True), stop, blind=True),
        "independent": score(actual, learn(events(cause, q, independent=True)), stop),
    }


if __name__ == "__main__":
    scores = {cause: {str(q): compare(cause, q) for q in PRIORS} for cause in CAUSES}
    print(json.dumps({"scores": scores}, sort_keys=True))
