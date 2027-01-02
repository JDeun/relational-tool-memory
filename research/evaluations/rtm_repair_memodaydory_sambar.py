"""SAMBAR. Verify a mixed four-observation strategy by latent-sign enumeration."""

import json
import sys
from fractions import Fraction as Q
from itertools import product
from math import prod
from pathlib import Path

SIGNS = (-1, 1)
MASKS = tuple("".join(x) for x in product("01", repeat=3))
OBS = tuple(product(SIGNS, repeat=4))
SHORT = (Q(87, 247), Q(0), Q(0), Q(160, 247))
FALLBACK = Q(3, 4)
HIT = {"weak": Q(19, 32), "strong": Q(29, 32)}
COSTS = ("0", "1", "4")


def latent(world, mask, previous=False):
    """Include unused fresh draws, then overwrite copied outcomes in time order."""
    if mask not in MASKS or world not in HIT:
        raise ValueError("unknown mask or world")
    candidate = HIT[world]
    reference = HIT["weak" if world == "strong" else "strong"]
    table = dict.fromkeys(OBS, Q(0))
    for e, *fs in product(SIGNS, repeat=5):
        mass = candidate if e == 1 else 1 - candidate
        mass *= prod(reference if f == 1 else 1 - reference for f in fs)
        seq = [e * f for f in fs]
        if world == "strong":
            for j, bit in enumerate(mask, 1):
                if bit == "1":
                    seq[j] = seq[j - 1 if previous else 0]
        table[tuple(seq)] += mass
    if sum(table.values()) != 1:
        raise ArithmeticError("lost probability")
    return table


def simplex(weights):
    p = tuple(map(Q, weights))
    if any(x < 0 for x in p) or sum(p) != 1:
        raise ValueError("expected probability weights")
    return p


def k_tables(masks):
    groups = []
    for k in range(4):
        subset = [row for key, row in masks.items() if key.count("1") == k]
        groups.append({obs: sum(t[obs] for t in subset) / len(subset) for obs in OBS})
    return groups


def blend(tables, weights):
    if len(weights) != 4 or len(tables) != 4:
        raise ValueError("a weight per K required")
    p = simplex(weights)
    return {x: sum(w * t[x] for w, t in zip(p, tables, strict=True)) for x in OBS}


def prefixes(table, cap):
    out = {}
    for x, mass in table.items():
        key = x[:cap]
        out[key] = out.get(key, Q(0)) + mass
    return out


def upper(weak, strong, fee, cap):
    """Collapse the full binary tree bottom-up with unconditional utilities."""
    if cap not in range(5):
        raise ValueError("invalid cap")
    values = {}
    for d in range(cap, -1, -1):
        w, s = prefixes(weak, d), prefixes(strong, d)
        row = {}
        for x in w:
            mass = (w[x] + s[x]) / 2
            trust = (HIT["weak"] * w[x] + HIT["strong"] * s[x]) / 2
            best = max(mass * FALLBACK, trust)
            if d < cap:
                more = sum(values[(*x, y)] for y in SIGNS) - fee * mass
                best = max(best, more)
            row[x] = best
        values = row
    return values[()]


def decisions(mix):
    if len(mix) not in range(1, 5):
        raise ValueError("expected one to four private trees")
    weights = simplex(p for p, _ in mix)
    policy = {}
    for obs in OBS:
        trust, reads, fourth = Q(0), Q(0), Q(0)
        for p, (_, node) in zip(weights, mix, strict=True):
            i = 0
            while isinstance(node, list):
                if len(node) != 2 or i >= 4:
                    raise ValueError("bad observation tree")
                node = node[int(obs[i] > 0)]
                i += 1
            if type(node) is not int or node not in (0, 1):
                raise ValueError("bad terminal action")
            trust += p * node
            reads += p * i
            fourth += p * (i == 4)
        policy[obs] = trust, reads, fourth
    return policy


def replay(world, table, policy, fee):
    trust, reads, fourth = [
        sum(p * policy[x][i] for x, p in table.items()) for i in range(3)
    ]
    hit = (1 - trust) * FALLBACK + trust * HIT[world]
    return {
        "trust": trust,
        "fallback": 1 - trust,
        "reads": reads,
        "fourth": fourth,
        "hit": hit,
        "net": hit - fee * reads,
    }


def paired(weak, strong):
    mean = {k: (weak[k] + strong[k]) / 2 for k in weak}
    return {"weak": weak, "strong": strong, "mean": mean}


def stress(weak, masks, policy, fee):
    rows = {
        key: paired(weak, replay("strong", table, policy, fee))
        for key, table in masks.items()
    }
    gaps = {key: row["mean"]["net"] - FALLBACK for key, row in rows.items()}
    by_k = [
        sum(v for key, v in gaps.items() if key.count("1") == k) / n
        for k, n in enumerate((1, 3, 3, 1))
    ]
    return {
        "by_mask": rows,
        "gaps": gaps,
        "losses": [key for key, v in gaps.items() if v < 0],
        "worst_gap": min(gaps.values()),
        "uniform_k_gaps": by_k,
    }


def verify(plan, fee, weak, strong, masks):
    policy = decisions(plan["mix"])
    w = replay("weak", weak, policy, fee)
    rows = [paired(w, replay("strong", t, policy, fee)) for t in strong]
    minimum = min(row["mean"]["net"] for row in rows)
    prior = simplex(plan["prior"])
    merged = blend(strong, prior)
    optimum = upper(weak, merged, fee, 4)
    at_prior = paired(w, replay("strong", merged, policy, fee))
    if not minimum == at_prior["mean"]["net"] == optimum == Q(plan["value"]):
        raise ArithmeticError("mixed policy does not match the stopping bound")
    short = blend(strong, SHORT)
    bounds = [upper(weak, short, fee, d) for d in range(4)]
    if bounds != [FALLBACK] * 4:
        raise ArithmeticError("upper bound exceeds the feasible short strategy")
    checks = {name: stress(w, tables, policy, fee) for name, tables in masks.items()}
    if checks["first"]["uniform_k_gaps"] != [
        row["mean"]["net"] - FALLBACK for row in rows
    ]:
        raise ArithmeticError("mask average differs from K replay")
    return {
        "by_k": rows,
        "prior": prior,
        "at_prior": at_prior,
        "upper": optimum,
        "worst": minimum,
        "gap": minimum - FALLBACK,
        "beats_short": minimum > max(bounds),
        "short_bounds": bounds,
        "stress": checks,
    }


def evaluate(pudu):
    weak = latent("weak", "000")
    masks = {
        law: {mask: latent("strong", mask, law == "previous") for mask in MASKS}
        for law in ("first", "previous")
    }
    strong = k_tables(masks["first"])
    short = blend(strong, SHORT)
    tv = []
    for d in range(1, 5):
        w, s = prefixes(weak, d), prefixes(short, d)
        tv.append(sum(abs(w[x] - s[x]) for x in w) / 2)
    if any(tv[:3]):
        raise ArithmeticError("short-prefix distributions differ")
    return {
        "short_prior": SHORT,
        "short_prior_tv": tv,
        "fallback": FALLBACK,
        "scores": {
            cost: verify(pudu["plans"][cost], Q(int(cost), 4096), weak, strong, masks)
            for cost in COSTS
        },
    }


if __name__ == "__main__":
    out = evaluate(json.loads(Path(sys.argv[1]).read_text()))
    print(json.dumps(out, sort_keys=True, separators=(",", ":"), default=str))
