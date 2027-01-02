"""LINNET. Adaptive vs fixed calibration with exchangeable, unlabeled tools."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import comb, prod

WORLDS = ((Q(4, 5), Q(3, 5), Q(9, 10)), (Q(1, 5), Q(9, 10), Q(3, 5)))
FEES = (Q(0), Q(1, 4096), Q(1, 1024), Q(1, 256))
LIMIT = 9
HISTORY = 5
FRESH = (0, 0)
GOALS = ("identify", "deploy")
SIGNALS = tuple(product((-1, 1), repeat=2))


@cache
def joint(env, pair):
    """Hidden-channel masses for one *ordered* sequence with these counts."""
    pi, u, v = env
    a, b = pair
    return pi * u**a * (1 - u) ** b, (1 - pi) * (1 - v) ** a * v**b


@cache
def likelihood(worlds, state):
    return tuple(
        prod((sum(joint(env, t)) for t in state), start=Q(1)) / 2 for env in worlds
    )


def after(state, target, report):
    a, b = target
    remaining = list(state)
    if target != FRESH:
        remaining.remove(target)
    remaining.append((a + int(report == "A"), b + int(report == "B")))
    return tuple(sorted(remaining))


@cache
def children(state, target):
    return after(state, target, "A"), after(state, target, "B")


@cache
def query(worlds):
    return tuple(
        tuple(
            tuple(z * comb(HISTORY, a) for z in joint(env, (a, HISTORY - a)))
            for env in worlds
        )
        for a in range(HISTORY + 1)
    )


@cache
def stop(worlds, state):
    # The two current signals agree on half the queries. On conflicts the
    # optimal prediction uses both calibration and fresh report likelihoods.
    left, right = likelihood(worlds, state)
    correct = Q(0)
    for (a, b), (c, d) in query(worlds):
        correct += max(left * a + right * c, left * b + right * d)
    return {"identify": max(left, right), "deploy": (left + right + correct) / 2}


def optimize(worlds, budget, goal, fee):
    """Values include the mass of one path. There are no binomial factors
    for a particular history. Different histories may share the same action.
    """
    decisions = {}

    @cache
    def solve(state):
        here = stop(worlds, state)[goal]
        choice = None
        if sum(map(sum, state)) < budget:
            cost = fee * sum(likelihood(worlds, state))
            for target in sorted({FRESH, *state}):
                yes, no = children(state, target)
                value = solve(yes) + solve(no) - cost
                if value > here:
                    here, choice = value, target
        decisions[state] = choice
        return here

    score = solve(())
    solve.cache_clear()
    return score, decisions


@cache
def chance(env, pair):
    """Forward prediction conditions on the selected tool within one world."""
    a, b = joint(env, pair)
    q = a / (a + b)
    return q * env[1] + (1 - q) * (1 - env[2])


@cache
def forward_score(worlds, left, right):
    """Select an answer for each of the four signals and score it directly."""
    inferred = int(right > left)
    scores = {"identify": max(left, right), "deploy": Q(0), "commit": Q(0)}
    for row in query(worlds):
        mass = (
            left * row[0][0] + right * row[1][0],
            left * row[0][1] + right * row[1][1],
        )
        deploy = int(mass[1] > mass[0])
        commit = int(row[inferred][1] > row[inferred][0])
        for signal in SIGNALS:
            for hidden, weight in enumerate(mass):
                if signal[deploy] == signal[hidden]:
                    scores["deploy"] += weight / 4
                if signal[commit] == signal[hidden]:
                    scores["commit"] += weight / 4
    return scores


def forward(worlds, budget, decisions, fee):
    """Propagate the policy under each world, merging actual path masses."""
    paths = {(): [Q(1, 2), Q(1, 2)]}
    lengths = [Q(0)] * (budget + 1)
    started = [Q(0)] * budget
    reused = [Q(0)] * budget
    hit = dict.fromkeys((*GOALS, "commit"), Q(0))
    terminal = 0
    for t in range(budget + 1):
        following = defaultdict(lambda: [Q(0), Q(0)])
        for state, masses in paths.items():
            target = decisions[state]
            if target is None:
                terminal += 1
                lengths[t] += sum(masses)
                scores = forward_score(worlds, *masses)
                for name, value in scores.items():
                    hit[name] += value
                continue
            if t == budget:
                raise ArithmeticError("decision exceeded budget")
            counts = started if target == FRESH else reused
            counts[t] += sum(masses)
            yes, no = children(state, target)
            for i, env in enumerate(worlds):
                p = chance(env, target)
                following[yes][i] += masses[i] * p
                following[no][i] += masses[i] * (1 - p)
        paths = following
    reports = sum(i * m for i, m in enumerate(lengths))
    if (
        paths
        or sum(lengths) != 1
        or reports != sum(started) + sum(reused)
        or hit["deploy"] < hit["commit"]
    ):
        raise ArithmeticError("invalid forward accounting")
    return {
        "hit": hit,
        "reports": reports,
        "cost": reports * fee,
        "net": {key: value - fee * reports for key, value in hit.items()},
        "stop_after": lengths,
        "start_new": started,
        "reuse": reused,
        "terminal_states": terminal,
    }


def partitions(n, cap=None):
    if not n:
        yield ()
        return
    for k in range(n if cap is None else min(n, cap), 0, -1):
        for rest in partitions(n - k, k):
            yield (k, *rest)


def fixed(worlds, design):
    """A fixed allocation has ordinary per-tool binomial multiplicities."""
    hit = dict.fromkeys((*GOALS, "commit"), Q(0))
    total = Q(0)
    for counts in product(*(range(n + 1) for n in design)):
        pairs = tuple(zip(design, counts, strict=True))
        state = tuple(sorted((k, n - k) for n, k in pairs))
        copies = prod(comb(n, k) for n, k in pairs)
        masses = likelihood(worlds, state)
        total += copies * sum(masses)
        for name, value in forward_score(worlds, *masses).items():
            hit[name] += copies * value
    if total != 1:
        raise ArithmeticError("incomplete fixed allocation")
    return {"design": design, "reports": sum(design), "hit": hit}


def best_fixed(rows, goal, fee):
    top = max(r["hit"][goal] - r["reports"] * fee for r in rows)
    ties = [r for r in rows if r["hit"][goal] - r["reports"] * fee == top]
    selected = min(ties, key=lambda r: (r["reports"], r["design"]))
    cost = selected["reports"] * fee
    return {
        **selected,
        "cost": cost,
        "net": {key: v - cost for key, v in selected["hit"].items()},
        "ties": [r["design"] for r in ties],
    }


def compare(worlds, budget, fee, rows):
    results = {}
    for goal in GOALS:
        score, decisions = optimize(worlds, budget, goal, fee)
        adaptive = forward(worlds, budget, decisions, fee)
        baseline = best_fixed(rows, goal, fee)
        delta = score - baseline["net"][goal]
        if score != adaptive["net"][goal] or delta < 0:
            raise ArithmeticError("forward and backward scores or fixed bound disagree")
        results[goal] = {
            "adaptive": adaptive,
            "fixed": baseline,
            "gain": delta,
            "strict": delta > 0,
        }
    regret = {}
    for method in ("adaptive", "fixed"):
        direct = results["deploy"][method]["net"]["deploy"]
        via = results["identify"][method]["net"]
        if direct < via["deploy"] or via["deploy"] < via["commit"]:
            raise ArithmeticError("invalid deployment score order")
        regret[method] = {
            "allocation_loss": direct - via["deploy"],
            "extra_commit_loss": via["deploy"] - via["commit"],
            "total_loss": direct - via["commit"],
        }
    return {**results, "deployment_regret": regret}


def main():
    rows = [fixed(WORLDS, d) for n in range(LIMIT + 1) for d in partitions(n)]
    if len(rows) != 97 or len({row["design"] for row in rows}) != 97:
        raise ArithmeticError("fixed design coverage incomplete")
    results = {str(fee): compare(WORLDS, LIMIT, fee, rows) for fee in FEES}
    return {
        "worlds": WORLDS,
        "budget": LIMIT,
        "same_through_two": all(
            sum(joint(WORLDS[0], (k, n - k))) == sum(joint(WORLDS[1], (k, n - k)))
            for n in (1, 2)
            for k in range(n + 1)
        ),
        "primary_fee": "1/1024",
        "primary_both_strict": all(results["1/1024"][g]["strict"] for g in GOALS),
        "scope": "Identify scores the world after calibration. Deploy integrates both worlds. Commit fixes a world before the five reports. Costs apply once per calibration report. Adaptive ties prefer stopping, then smallest count pair. Fixed ties prefer fewer reports then lexicographic design. Answer ties favor the first world and A.",
        "fees": results,
        "allocations": rows,
    }


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, indent=2, default=str))
