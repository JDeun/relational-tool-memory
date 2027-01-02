"""EGRET. Exact second-check policies from complete synthetic worlds."""

import json
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from math import prod

SIGNS = (-1, 1)
PAIRS = tuple(product(SIGNS, repeat=2))
CHECKS = ("D", "V", "K")
ACTIONS = ("none", *CHECKS)
POLICIES = (*ACTIONS, "force", "adaptive", "hidden", "fresh")
RELIABILITY = (13, 14, 11, 12, 13, 15, 12, 12)
COST = Fraction(1, 64)

type Pair = tuple[int, int]
type History = tuple[int, int, int, int, int]
type Table = dict[str, dict[int, Counter[Pair]]]


def blank() -> Table:
    return {action: defaultdict(Counter) for action in ACTIONS}


def observe(x, y, r, t, link, errors):
    a, b, c, s, u, d, v, k = errors
    later = r * t
    heard = x * later * u
    history = (x * r * a, y * r * b, r * c, t * s, heard)
    # The unused independent D error is still integrated out on copy paths.
    replies = (heard if link else x * later * d, y * later * v, later * k)
    return history, replies


def enumerate_worlds(q: Fraction) -> dict[tuple[History, int], Table]:
    """All masses share denominator 16 (fair signs and link) × q.denominator × 16**8."""
    tables = defaultdict(blank)
    for errors in product(SIGNS, repeat=8):
        weight = prod(
            p if e == 1 else 16 - p for p, e in zip(RELIABILITY, errors, strict=True)
        )
        for x, y, r, t in product(SIGNS, repeat=4):
            mass = weight * (q.numerator if t == -1 else q.denominator - q.numerator)
            for link in (0, 1):
                history, replies = observe(x, y, r, t, link, errors)
                table = tables[history, link]
                table["none"][0][x, y] += mass
                for action, reply in zip(CHECKS, replies, strict=True):
                    table[action][reply][x, y] += mass
    total = 16 * q.denominator * 16**8
    assert len(tables) == 64
    assert sum(tab["none"][0].total() for tab in tables.values()) == total
    for (history, link), tab in tables.items():
        if link:
            assert set(tab["D"]) == {history[-1]}
        for action in CHECKS:
            assert sum(tab[action].values(), Counter()) == tab["none"][0]
    return dict(tables)


def mixture(links: tuple[Table, Table]) -> Table:
    """Pool unnormalized counts before optimizing either the check or answer."""
    pooled = blank()
    for table in links:
        for action, branch in table.items():
            for reply, counts in branch.items():
                pooled[action][reply].update(counts)
    return pooled


def best_pair(counts: Counter[Pair]) -> Pair:
    return max(PAIRS, key=counts.__getitem__)


def decide(policy: str, law: Table) -> tuple[str, dict[int, Pair]]:
    def value(action):
        correct = sum(max(counts.values()) for counts in law[action].values())
        return correct - (COST * law["none"][0].total() if action != "none" else 0)

    if policy in ACTIONS:
        action = policy
    elif policy == "force":
        # The same cost applies to every candidate in this comparison.
        action = max(CHECKS, key=value)
    elif policy in ("adaptive", "hidden", "fresh"):
        action = max(ACTIONS, key=value)
    else:
        raise ValueError(policy)
    return action, {reply: best_pair(counts) for reply, counts in law[action].items()}


def tally(truth: Table, link: int, action: str, guesses: dict[int, Pair]) -> Counter:
    baseline = best_pair(truth["none"][0])
    counts = Counter()
    for reply, pairs in truth[action].items():
        guess = guesses[reply]
        x, y = guess
        for (a, b), weight in pairs.items():
            before = baseline == (a, b)
            after = guess == (a, b)
            counts["joint"] += weight * after
            counts["hits"] += weight * ((x == a) + (y == b) + (x * y == a * b))
            counts["fixed"] += weight * (after and not before)
            counts["lost"] += weight * (before and not after)
            counts["changed"] += weight * (guess != baseline)
    mass = truth["none"][0].total()
    counts["mass"] = mass
    for check in CHECKS:
        counts[check] = mass * (action == check)
    counts["copy_d"] = counts["D"] * link
    return counts


def rates(counts: Counter) -> dict[str, str]:
    mass = counts["mass"]
    rates = {
        key: Fraction(counts[key], mass)
        for key in (*CHECKS, "joint", "fixed", "lost", "changed", "copy_d")
    }
    rates["calls"] = sum(rates[check] for check in CHECKS)
    rates["hit"] = Fraction(counts["hits"], 3 * mass)
    rates["net"] = rates["joint"] - COST * rates["calls"]
    assert 3 * rates["hit"] == 1 + 2 * rates["joint"]
    assert rates["fixed"] + rates["lost"] <= rates["changed"]
    return {key: str(value) for key, value in rates.items()}


def evaluate(q: Fraction):
    tables = enumerate_worlds(q)
    totals = {name: (Counter(), Counter()) for name in POLICIES}
    for history in product(SIGNS, repeat=5):
        links = (tables[history, 0], tables[history, 1])
        hidden = mixture(links)
        for link, truth in enumerate(links):
            for name in POLICIES:
                law = {"hidden": hidden, "fresh": links[0]}.get(name, truth)
                action, guesses = decide(name, law)
                totals[name][link].update(tally(truth, link, action, guesses))
    scores = {}
    by_link = {}
    for name, (new, copy) in totals.items():
        assert new["mass"] == copy["mass"]
        scores[name] = rates(new + copy)
        by_link[name] = {"0": rates(new), "1": rates(copy)}
    return scores, by_link


def main():
    report = {"scores": {}, "conditional_on_L": {}}
    for n in (1, 2, 3):
        q = Fraction(n, 4)
        scores, by_link = evaluate(q)
        report["scores"][str(q)] = scores
        report["conditional_on_L"][str(q)] = by_link
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
