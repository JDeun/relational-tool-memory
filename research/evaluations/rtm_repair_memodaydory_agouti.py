"""AGOUTI. Check four-read guarantees by enumerating candidate and source signs."""

import json
import sys
from fractions import Fraction as Q
from itertools import product
from math import prod
from pathlib import Path

SIGNS = (-1, 1)
OBS = tuple(product(SIGNS, repeat=4))
BASE = Q(3, 4)
HIT = {"weak": Q(9, 16), "strong": Q(15, 16)}
COSTS = ("0", "1", "4", "16")
FRESH = "0123"
ALL = "0000"


def partitions():
    """Relabel arbitrary source names in order of appearance."""
    result = set()
    for ids in product(range(4), repeat=4):
        labels = {}
        result.add("".join(str(labels.setdefault(x, len(labels))) for x in ids))
    return sorted(result)


def latent(world, pattern, given=None):
    """Draw the first sign once. Draw one error for each distinct source."""
    if world not in HIT or pattern not in PARTS or given not in (None, -1, 1):
        raise ValueError("invalid latent condition")
    p = HIT[world]
    q = HIT["weak" if world == "strong" else "strong"]
    table = dict.fromkeys(OBS, Q(0))
    for e in SIGNS:
        if given is not None and given != e:
            continue
        candidate = Q(1) if given is not None else (p if e == 1 else 1 - p)
        for fs in product(SIGNS, repeat=len(set(pattern))):
            x = tuple(e * fs[int(source)] for source in pattern)
            table[x] += candidate * prod(q if f == 1 else 1 - q for f in fs)
    if sum(table.values()) != 1:
        raise ArithmeticError("missing probability")
    return table


PARTS = partitions()
SHORT = {ALL: Q(16, 21), FRESH: Q(5, 21)}


def weights(values):
    p = tuple(map(Q, values))
    if min(p) < 0 or sum(p) != 1:
        raise ValueError("invalid mixture")
    return p


def average(rows, probs):
    p = weights(probs)
    return {k: sum(w * row[k] for w, row in zip(p, rows, strict=True)) for k in rows[0]}


def blend(tables, prior):
    return average([tables[key] for key in prior], prior.values())


def prefixes(table, d):
    out = {}
    for obs, mass in table.items():
        out[obs[:d]] = out.get(obs[:d], Q(0)) + mass
    return out


def upper(weak, strong, cap, fee):
    """Backward induction on joint mass, including the option to stop at zero."""
    if cap not in range(5):
        raise ValueError("invalid cap")
    current = {}
    for d in range(cap, -1, -1):
        w, s = prefixes(weak, d), prefixes(strong, d)
        next_values = current
        current = {}
        for x in w:
            prob = (w[x] + s[x]) / 2
            trust = (HIT["weak"] * w[x] + HIT["strong"] * s[x]) / 2
            best = max(BASE * prob, trust)
            if d < cap:
                more = sum(next_values[(*x, y)] for y in SIGNS) - fee * prob
                best = max(best, more)
            current[x] = best
    return current[()]


def decisions(mix, force=False):
    p = weights(weight for weight, _ in mix)
    out = {}
    for x in OBS:
        trust, reads, fourth = Q(0), Q(0), Q(0)
        for w, (_, node) in zip(p, mix, strict=True):
            depth = 0
            while isinstance(node, list):
                if len(node) != 2 or depth >= 4:
                    raise ValueError("invalid choice tree")
                node = node[int(x[depth] == 1)]
                depth += 1
            if type(node) is not int or node not in (0, 1):
                raise ValueError("invalid action")
            trust += w * node
            reads += w * (4 if force else depth)
            fourth += w * (force or depth == 4)
        out[x] = trust, reads, fourth
    return out


def replay(table, policy, world, fee):
    trust, reads, fourth = [
        sum(mass * policy[x][j] for x, mass in table.items()) for j in range(3)
    ]
    # The next candidate and fallback outcomes are independent of this case.
    hit = trust * HIT[world] + (1 - trust) * BASE
    fixes = trust * (1 - BASE) * HIT[world]
    losses = trust * BASE * (1 - HIT[world])
    if hit - BASE != fixes - losses:
        raise ArithmeticError("inconsistent action accounting")
    cost = fee * reads
    return {
        "trust": trust,
        "fallback": 1 - trust,
        "reads": reads,
        "fourth": fourth,
        "hit": hit,
        "fixes": fixes,
        "losses": losses,
        "cost": cost,
        "net": hit - cost,
        "score": 100 * (hit - cost),
    }


def pair(w, s):
    return {"weak": w, "strong": s, "mean": average([w, s], (Q(1, 2), Q(1, 2)))}


def stress(weak, strong, conditional):
    # For each law choose one partition per hidden condition. Mixing choices
    # cannot lower a linear expectation below its worst deterministic value.
    rows = {"weak_copies": {}, "depends_on_e": {}}
    p = HIT["strong"]
    for a, b in product(PARTS, repeat=2):
        rows["weak_copies"][a, b] = pair(weak[a], strong[b])
        both = average([conditional[-1][a], conditional[1][b]], (1 - p, p))
        rows["depends_on_e"][a, b] = pair(weak[FRESH], both)
    result = {}
    for name, cases in rows.items():
        values = {k: row["mean"]["net"] for k, row in cases.items()}
        minimum = min(values.values())
        keys = [k for k, v in values.items() if v == minimum]
        result[name] = {
            "worst": minimum,
            "gap": minimum - BASE,
            "worst_keys": keys,
            "example": cases[keys[0]],
            "below_base": sum(v < BASE for v in values.values()),
            "cases": len(values),
        }
    return result


def score(policy, fee, weak, strong, conditional):
    w, s = [
        {key: replay(table, policy, name, fee) for key, table in tables.items()}
        for name, tables in (("weak", weak), ("strong", strong))
    ]
    conditioned = {
        e: {k: replay(t, policy, "strong", fee) for k, t in tables.items()}
        for e, tables in conditional.items()
    }
    by_part = {k: pair(w[FRESH], s[k]) for k in PARTS}
    nets = {k: row["mean"]["net"] for k, row in by_part.items()}
    worst = min(nets.values())
    return {
        "by_part": by_part,
        "worst": worst,
        "gap": worst - BASE,
        "worst_keys": [k for k, v in nets.items() if v == worst],
        "stress": stress(w, s, conditioned),
    }


def evaluate(paca):
    if paca["partitions"] != PARTS or len(PARTS) != 15:
        raise ValueError("partition ordering mismatch")
    weak, strong = [
        {key: latent(name, key) for key in PARTS} for name in ("weak", "strong")
    ]
    conditional = {e: {key: latent("strong", key, e) for key in PARTS} for e in SIGNS}
    short = blend(strong, SHORT)
    tv = []
    for depth in range(1, 5):
        w, s = prefixes(weak[FRESH], depth), prefixes(short, depth)
        tv.append(sum(abs(w[k] - s[k]) for k in w) / 2)
    if any(tv[:3]):
        raise ArithmeticError("short distributions differ")
    force = decisions(paca["plans"]["0"]["mix"], force=True)
    scores = {}
    for cost in COSTS:
        fee = Q(int(cost), 4096)
        plan = paca["plans"][cost]
        prior = dict(zip(PARTS, weights(plan["prior"]), strict=True))
        model = blend(strong, prior)
        bound = upper(weak[FRESH], model, 4, fee)
        short_bounds = [upper(weak[FRESH], short, d, fee) for d in range(4)]
        mixed = decisions(plan["mix"])
        row = score(mixed, fee, weak, strong, conditional)
        control = score(force, fee, weak, strong, conditional)
        at_prior = pair(
            replay(weak[FRESH], mixed, "weak", fee), replay(model, mixed, "strong", fee)
        )
        if not bound == row["worst"] == at_prior["mean"]["net"] == Q(plan["value"]):
            raise ArithmeticError(f"saddle mismatch for {cost}")
        if short_bounds != [BASE] * 4:
            raise ArithmeticError("short cap upper bound is not tight")
        scores[cost] = {
            **row,
            "upper": bound,
            "prior": prior,
            "at_prior": at_prior,
            "short_bounds": short_bounds,
            "beats_short": row["worst"] > max(short_bounds),
            "force4": control,
            "vs_force4": row["worst"] - control["worst"],
        }
    return {
        "partitions": PARTS,
        "short_prior": SHORT,
        "short_prior_tv": tv,
        "fallback": BASE,
        "scores": scores,
    }


if __name__ == "__main__":
    out = evaluate(json.loads(Path(sys.argv[1]).read_text()))
    print(json.dumps(out, sort_keys=True, separators=(",", ":"), default=str))
