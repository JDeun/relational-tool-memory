"""BLACKCAP. Adaptive target and forced reports under two common changes."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import comb

DEVICE = (Q(3, 4), Q(7, 10), Q(4, 5))
FEES = (Q(0), Q(1, 256), Q(1, 64), Q(1, 16))
HISTORY, BUDGET = 5, 4
MODES = {"target": "T", "forced": "AB", "adaptive": "TAB", "greedy": "TAB"}
SIGNALS = tuple(product((-1, 1), repeat=2))


def devices(env):
    """World keys denote prior flip first, measurement exchange second.
    Values are (P(A), P(report A | A), P(report A | B)).
    """
    pi, u, v = env
    return {
        f"{i}{j}": (1 - pi if i else pi, *((1 - v, u) if j else (u, 1 - v)))
        for i, j in product(range(2), repeat=2)
    }


def prior(worlds, n, k):
    # Pair order within a world is target A, target B. Do not resample
    # the target when T is chosen. Include k's unconditional mass.
    return tuple(
        comb(n, k) * weight * p**k * (1 - p) ** (n - k) / len(worlds)
        for pi, x, y in worlds.values()
        for weight, p in ((pi, x), (1 - pi, y))
    )


def rates(worlds, action):
    return tuple(
        p
        for _, x, y in worlds.values()
        for p in {"A": (x, x), "B": (y, y), "T": (x, y)}[action]
    )


def stop(state):
    a, b = sum(state[::2]), sum(state[1::2])
    return (a, "a") if a >= b else (b, "b")


def split(state, ps):
    yes = tuple(m * p for m, p in zip(state, ps, strict=True))
    return yes, tuple(m - y for m, y in zip(state, yes, strict=True))


def planner(worlds, mode, fee):
    actions = {a: rates(worlds, a) for a in MODES[mode]}

    @cache
    def solve(state, left):
        mass = sum(state)
        now, answer = stop(state)
        if not left:
            return now, answer
        branches = {a: split(state, ps) for a, ps in actions.items()}
        until_next = {"stop": now}
        changes = {}
        for a, pair in branches.items():
            responses = [stop(child) for child in pair]
            until_next[a] = sum(u for u, _ in responses) - fee * mass
            changes[a] = any(
                label != answer and sum(child) > 0
                for child, (_, label) in zip(pair, responses, strict=True)
            )
        greedy = max(until_next, key=until_next.get)
        candidates = {}
        scores = {"stop": now}
        for a, pair in branches.items():
            if mode == "greedy" and a != greedy:
                continue
            yes, no = (solve(child, left - 1) for child in pair)
            scores[a] = yes[0] + no[0] - fee * mass
            candidates[a] = (yes[1], no[1])
        chosen = greedy if mode == "greedy" else max(scores, key=scores.get)
        if chosen == "stop":
            return now, answer
        # A mandatory paid action in an optimal policy must beat stopping,
        # since stopping wins ties. Distinguish the selected and all actions.
        if scores[chosen] <= now:
            raise ArithmeticError("non-beneficial intervention")
        info = {
            "choice": chosen,
            "answer_before": answer,
            "one_step_choice": greedy,
            "one_step_net_gain": (until_next[chosen] - now) / mass,
            "full_net_gain": (scores[chosen] - now) / mass,
            "chosen_cannot_change": not changes[chosen],
            "none_can_change": not any(changes.values()),
        }
        return scores[chosen], (info, *candidates[chosen])

    return solve


def encode(tree):
    if isinstance(tree, str):
        return tree
    info, yes, no = tree
    return info["choice"] + encode(yes) + encode(no)


def witnesses(tree, path=""):
    if isinstance(tree, str):
        return
    info, yes, no = tree
    if info["chosen_cannot_change"] or info["one_step_choice"] == "stop":
        yield {"path": path, **info}
    yield from witnesses(yes, path + info["choice"] + "a")
    yield from witnesses(no, path + info["choice"] + "b")


def check_world(world, trees, n, fee):
    """Hold the decisions fixed. Integrate each hidden target separately."""
    pi, x, y = world
    hits = Q(0)
    checks = dict.fromkeys("TAB", Q(0))
    events = dict.fromkeys(
        ("chosen_cannot_change", "none_can_change", "myopic_stop", "mixed"), Q(0)
    )
    total = Q(0)
    for hidden, base, target in ((0, pi, x), (1, 1 - pi, y)):
        for k, tree in enumerate(trees):
            prior_mass = base * comb(n, k) * target**k * (1 - target) ** (n - k)
            for signals in SIGNALS:
                m = prior_mass / len(SIGNALS)
                if signals[0] == signals[1]:
                    total += m
                    hits += m
                    continue
                stack = [(tree, m, frozenset(), frozenset())]
                while stack:
                    node, mass, used, flags = stack.pop()
                    if isinstance(node, str):
                        total += mass
                        hits += mass * (signals[int(node == "b")] == signals[hidden])
                        for key in flags:
                            events[key] += mass
                        if "T" in used and used.intersection("AB"):
                            events["mixed"] += mass
                        continue
                    info, yes, no = node
                    a = info["choice"]
                    p = {"T": target, "A": x, "B": y}[a]
                    checks[a] += mass
                    used = used | {a}
                    for key in ("chosen_cannot_change", "none_can_change"):
                        if info[key]:
                            flags = flags | {key}
                    if info["one_step_choice"] == "stop":
                        flags = flags | {"myopic_stop"}
                    stack.append((yes, mass * p, used, flags))
                    stack.append((no, mass * (1 - p), used, flags))
    if total != 1:
        raise ArithmeticError("incomplete forward paths")
    probes = sum(checks.values())
    return {
        "hit": hits,
        "probes": probes,
        "cost": fee * probes,
        "net": hits - fee * probes,
        **checks,
        **events,
    }


def evaluate(worlds, n, budget, fee, mode):
    solve = planner(worlds, mode, fee)
    roots = [solve(prior(worlds, n, k), budget) for k in range(n + 1)]
    solve.cache_clear()
    expected = (1 + sum(value for value, _ in roots)) / 2
    trees = [t for _, t in roots]
    by_world = {w: check_world(params, trees, n, fee) for w, params in worlds.items()}
    avg = {
        k: sum(row[k] for row in by_world.values()) / len(worlds)
        for k in next(iter(by_world.values()))
    }
    if avg["net"] != expected:
        raise ArithmeticError("forward and backward net values disagree")
    examples = []
    for k, tree in enumerate(trees):
        for record in witnesses(tree):
            examples.append({"k": k, **record})
    return {
        "mean": avg,
        "by_world": by_world,
        "first_by_k": ["stop" if isinstance(t, str) else t[0]["choice"] for t in trees],
        "trees_by_k": [encode(tree) for tree in trees],
        "delayed": examples,
    }


def compare(worlds, n, budget, fee):
    results = {mode: evaluate(worlds, n, budget, fee, mode) for mode in MODES}
    best = results["adaptive"]["mean"]["net"]
    gains = {m: best - results[m]["mean"]["net"] for m in MODES if m != "adaptive"}
    if min(gains.values()) < 0:
        raise ArithmeticError("restricted policy beats optimum")
    return {
        "methods": results,
        "adaptive_minus": gains,
        "strict_over_both": min(gains["forced"], gains["target"]) > 0,
    }


def main():
    worlds = devices(DEVICE)
    return {
        "worlds": worlds,
        "history": HISTORY,
        "budget": BUDGET,
        "scope": "World keys are prior flip and rate exchange. Values are pi and the two P(report A) rates. Hit and event probabilities include agreement queries. T rechecks the fixed target. A and B force a separate channel.",
        "policy": "Preorder TAB nodes with children after reports a,b. Lowercase leaves choose a channel. Paths encode action-report pairs. k counts initial A reports.",
        "events": "Probability of ever checking when the chosen or every available action preserves the answer on both reports, checking where greedy stops, or using both kinds of checks. These events overlap. Evidence is evaluated at the pooled belief even in individual-world scores.",
        "fees": {str(fee): compare(worlds, HISTORY, BUDGET, fee) for fee in FEES},
    }


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, indent=2, default=str))
