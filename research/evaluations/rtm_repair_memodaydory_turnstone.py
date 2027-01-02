"""TURNSTONE. Forced channel interventions resolve a hidden-label swap."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import comb, prod

DEVICE = (Q(2, 3), Q(4, 5), Q(7, 10))
FEES = (Q(0), Q(1, 128), Q(1, 32))
LIMIT = 4
HISTORY = 5
HALF = Q(1, 2)


def swap(env):
    pi, u, v = env
    return 1 - pi, 1 - v, 1 - u


def masses(env, n, k):
    """One ordered word with k reports for A and n-k for B."""
    pi, u, v = env
    return pi * u**k * (1 - u) ** (n - k), (1 - pi) * (1 - v) ** k * v ** (n - k)


def check_words(env, limit):
    rows = []
    for n in range(limit + 1):
        ties = []
        total = Q(0)
        for k in range(n + 1):
            a, b = masses(env, n, k)
            if (b, a) != masses(swap(env), n, k):
                raise ArithmeticError("channel exchange failed")
            total += comb(n, k) * (a + b)
            if a == b:
                ties.append(k)
        if total != 1:
            raise ArithmeticError("non-unit report mass")
        rows.append({"n": n, "ordered_words": 2**n, "tied_k": ties})
    return rows


def rates(env):
    # Entry j is P(report A | forced channel j) in the original device.
    return env[1], 1 - env[2]


def terminal(q, l, r):
    # l and r are unnormalized device probabilities. For a fresh conflict
    # the target's A probability is q in one device and 1-q in the other.
    a = l * q + r * (1 - q)
    b = l * (1 - q) + r * q
    return max(a, b), ("A" if a >= b else "B")


def optimal(env, q, fee, horizon):
    p = rates(env)

    @cache
    def solve(l, r, left):
        score, label = terminal(q, l, r)
        options = {"stop": (score, label)}
        if left:
            for i, action in enumerate("AB"):
                a, b = p[i], p[1 - i]
                yes = solve(l * a, r * b, left - 1)
                no = solve(l * (1 - a), r * (1 - b), left - 1)
                net = yes[0] + no[0] - (l + r) * fee
                options[action] = (net, (action, yes[1], no[1]))
        best = max(v[0] for v in options.values())
        ties = tuple(k for k in options if options[k][0] == best)
        return best, options[ties[0]][1], ties, {k: v[0] for k, v in options.items()}

    score, tree, ties, first_values = solve(HALF, HALF, horizon)
    solve.cache_clear()
    return {
        "net": score,
        "tree": tree,
        "first": ties[0],
        "first_ties": ties,
        "first_values": first_values,
    }


def forward(env, q, tree, horizon):
    """Run each world independently. One probe per internal decision."""
    counts = [Q(0)] * (horizon + 1)
    hit = Q(0)
    by_channel = {"A": Q(0), "B": Q(0)}
    for world, prob_a in ((env, q), (swap(env), 1 - q)):
        stack = [(tree, HALF, 0)]
        while stack:
            node, weight, depth = stack.pop()
            if isinstance(node, str):
                hit += weight * (prob_a if node == "A" else 1 - prob_a)
                counts[depth] += weight
            else:
                chosen, yes, no = node
                p = rates(world)[int(chosen == "B")]
                by_channel[chosen] += weight
                stack.extend(
                    ((yes, weight * p, depth + 1), (no, weight * (1 - p), depth + 1))
                )
    probes = sum(by_channel.values())
    if sum(counts) != 1 or probes != sum(i * x for i, x in enumerate(counts)):
        raise ArithmeticError("incomplete forward tree")
    return {
        "hit": hit,
        "probes": probes,
        "by_channel": by_channel,
        "stop_after": counts,
    }


def designs(horizon):
    # Canonical order within an open-loop allocation is A before B.
    return tuple(
        "A" * a + "B" * (n - a) for n in range(horizon + 1) for a in range(n, -1, -1)
    )


@cache
def paths(env, design):
    def probability(world, bits):
        p = rates(world)
        return HALF * prod(
            p[i] if bit else 1 - p[i]
            for i, bit in zip((int(t == "B") for t in design), bits, strict=True)
        )

    return tuple(
        (probability(env, bits), probability(swap(env), bits))
        for bits in product((False, True), repeat=len(design))
    )


def fixed(env, q, design):
    return sum(terminal(q, l, r)[0] for l, r in paths(env, design))


def best_fixed(hits, fee):
    nets = {d: score - len(d) * fee for d, score in hits.items()}
    top = max(nets.values())
    ties = [d for d, score in nets.items() if score == top]
    d = ties[0]
    return {"plan": d, "ties": ties, "net": top, "hit": hits[d], "probes": len(d)}


def conflict(env, q, fee, horizon):
    plan = optimal(env, q, fee, horizon)
    actual = forward(env, q, plan["tree"], horizon)
    hits = {d: fixed(env, q, d) for d in designs(horizon)}
    baseline = best_fixed(hits, fee)
    net = actual["hit"] - actual["probes"] * fee
    if not (
        plan["net"] == net
        and net >= baseline["net"] >= HALF
        and actual["hit"] <= max(q, 1 - q)
    ):
        raise ArithmeticError("invalid intervention value")
    return {**plan, **actual, "fixed": baseline, "fixed_hits": hits}


def compare(env, n, fee, horizon):
    # On agreement the answer is known. These two signal pairs contribute
    # half the total mass and require zero probes, even when probes are free.
    agreement = Q(sum(a == b for a, b in product((-1, 1), repeat=2)), 4)
    rows = []
    for k in range(n + 1):
        a, b = masses(env, n, k)
        q = a / (a + b)
        weight = (1 - agreement) * comb(n, k) * (a + b)
        rows.append(
            {
                "k": k,
                "posterior_A": q,
                "weight": weight,
                **conflict(env, q, fee, horizon),
            }
        )

    def average(fn):
        return sum(row["weight"] * fn(row) for row in rows)

    def full(hit, probes):
        return {
            "hit": hit,
            "probes": probes,
            "cost": probes * fee,
            "net": hit - probes * fee,
        }

    adaptive = full(
        agreement + average(lambda r: r["hit"]), average(lambda r: r["probes"])
    )
    fixed_by_k = full(
        agreement + average(lambda r: r["fixed"]["hit"]),
        average(lambda r: r["fixed"]["probes"]),
    )
    gross = {
        d: agreement + average(lambda r, d=d: r["fixed_hits"][d])
        for d in designs(horizon)
    }
    selected = best_fixed(gross, fee * (1 - agreement))
    d = selected["plan"]
    fixed_all = full(gross[d], (1 - agreement) * len(d))
    oracle = agreement + average(lambda r: max(r["posterior_A"], 1 - r["posterior_A"]))
    if not (
        average(lambda r: 1) == 1 - agreement
        and oracle
        >= adaptive["net"]
        >= fixed_by_k["net"]
        >= fixed_all["net"]
        >= gross[""]
        and adaptive["net"] == agreement + average(lambda r: r["net"])
    ):
        raise ArithmeticError("averaged plans disagree")
    return {
        "adaptive": adaptive,
        "first_choices": [r["first"] for r in rows],
        "AB_tied_everywhere": all(
            r["first_values"]["A"] == r["first_values"]["B"] for r in rows
        ),
        "fixed": {**fixed_all, "plan": d, "ties": selected["ties"]},
        "fixed_given_k": fixed_by_k,
        "gain_over_fixed": adaptive["net"] - fixed_all["net"],
        "gain_over_fixed_given_k": adaptive["net"] - fixed_by_k["net"],
        "no_probe": gross[""],
        "known_device": oracle,
        "conflict_by_k": rows,
    }


def main():
    check = check_words(DEVICE, 12)
    return {
        "devices": [DEVICE, swap(DEVICE)],
        "checked": check,
        "strict_opposites": all(not r["tied_k"] for r in check),
        "history": HISTORY,
        "budget": LIMIT,
        "scope": "Each conflict row is conditional on its count and disagreeing signals. Weight includes the conflict probability. Full scores include agreements. Fixed uses one allocation for all conflicts. Fixed_given_k chooses it after seeing k. Empty string means no probe.",
        "tree": "Leaf is the answer channel. Branch lists the forced channel, subtree on report A, subtree on report B. Root ties are in priority order.",
        "fees": {str(fee): compare(DEVICE, HISTORY, fee, LIMIT) for fee in FEES},
    }


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, indent=2, default=str))
