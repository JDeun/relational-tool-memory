"""ABALONE. Exact price-sensitive decisions after a corrected source choice."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from typing import NamedTuple

SIGNS = (-1, 1)
LATENT = tuple(product(SIGNS, repeat=2))
PRICES = (Q(1, 128), Q(1, 32), Q(1, 16), Q(1, 8), Q(1, 4))
DEFER = Q(3, 4)
STOP = "stop"
QUERIES = {
    "same_A": (1, False),
    "same_B": (-1, False),
    "force_A": (1, True),
    "force_B": (-1, True),
}
OPTIONS = (STOP, *QUERIES)


class Value(NamedTuple):
    hits: Q
    coverage: Q
    calls: Q

    def net(self, price):
        return self.hits + (1 - self.coverage) * DEFER - price * self.calls


def likelihood(h, y, src, z):
    r = Q(15 if src == h else 9, 16)
    return r if z == y else 1 - r


def corrected(paid, report):
    # The indicated source was already queried. The true calibration sign is
    # -paid; the purchase is a consequence of that signal, not more evidence.
    raw = tuple(
        Q(1, 4) * Q(7 if h == -paid else 1, 8) * likelihood(h, y, paid, report)
        for h, y in LATENT
    )
    if sum(raw) != Q(1, 4):
        raise ArithmeticError("transcript mass")
    return tuple(4 * w for w in raw)


def finish(state):
    positive = sum(w for (_, y), w in zip(LATENT, state, strict=True) if y == 1)
    acc = max(positive, 1 - positive)
    # Break utility ties in favor of abstention.
    return Value(acc, Q(1), Q(0)) if acc > DEFER else Value(Q(0), Q(0), Q(0))


@cache
def branches(state, query):
    src, forced = QUERIES[query]
    out = []
    for z in SIGNS:
        raw = tuple(
            w * likelihood(h, 1 if forced else y, src, z)
            for (h, y), w in zip(LATENT, state, strict=True)
        )
        mass = sum(raw)
        out.append((mass, tuple(v / mass for v in raw)))
    if sum(p for p, _ in out) != 1:
        raise ArithmeticError("observation mass")
    return tuple(out)


def buy(distribution, tails):
    values = [
        sum(p * v[i] for (p, _), v in zip(distribution, tails, strict=True))
        for i in range(3)
    ]
    return Value(values[0], values[1], values[2] + 1)


@cache
def fixed(state, schedule):
    if not schedule:
        return finish(state)
    dist = branches(state, schedule[0])
    return buy(dist, [fixed(s, schedule[1:]) for _, s in dist])


def choose(values, price):
    # Stop first on a tie, then follow query order. Record all first-action ties.
    best = max(v.net(price) for v in values.values())
    return [k for k, v in values.items() if v.net(price) == best]


def one_step(state, price):
    candidates = {STOP: finish(state)}
    for q in QUERIES:
        candidates[q] = fixed(state, (q,))
    top = choose(candidates, price)
    return top, candidates[top[0]]


def adaptive(state, price):
    # Evaluate both possible responses separately but spend on just one branch.
    values = {STOP: finish(state)}
    next_actions = {}
    for query in QUERIES:
        dist = branches(state, query)
        tails = [one_step(s, price) for _, s in dist]
        values[query] = buy(dist, [v for _, v in tails])
        next_actions[query] = {
            str(z): top for z, (top, _) in zip(SIGNS, tails, strict=True)
        }
    opt = choose(values, price)
    myopic = one_step(state, price)[0]
    # The myopic policy ignores the second opportunity for its first decision,
    # then optimizes one additional check if it did not stop.
    return opt, myopic, values, next_actions


def plans(state, schedules):
    # Any deterministic adaptive policy either stops or specifies a first
    # source and one follow-up per observed sign. Enumerate all 1+4*5² trees.
    out = {(STOP,): finish(state)}
    for q in QUERIES:
        dist = branches(state, q)
        for pair in product(OPTIONS, repeat=2):
            tails = [
                finish(s) if k == STOP else fixed(s, (k,))
                for (_, s), k in zip(dist, pair, strict=True)
            ]
            policy = buy(dist, tails)
            out[q, *pair] = policy
            if pair[0] == pair[1]:
                key = (q,) if pair[0] == STOP else (q, pair[0])
                if schedules[key] != policy:
                    raise ArithmeticError("fixed tree mismatch")
    return out


def report(v, price):
    return {
        "hits": v.hits,
        "coverage": v.coverage,
        "defer": 1 - v.coverage,
        "accuracy_when_answered": v.hits / v.coverage if v.coverage else None,
        "new_calls": v.calls,
        "spend": v.calls * price,
        "gross": v.net(0),
        "net": v.net(price),
    }


def compare(state, schedules, trees, price):
    optimal, myopic, values, follow = adaptive(state, price)
    result = {}
    for mode, top in (("adaptive", optimal), ("myopic", myopic)):
        action = top[0]
        result[mode] = {
            **report(values[action], price),
            "first": action,
            "ties": top,
            "after": follow.get(action, {}),
        }
    best = choose(schedules, price)
    result["fixed"] = {
        **report(schedules[best[0]], price),
        "schedule": best[0],
        "ties": best,
    }
    result["none"] = report(finish(state), price)
    if result["adaptive"]["net"] != max(v.net(price) for v in trees.values()):
        raise ArithmeticError("Bellman and complete tree enumeration disagree")
    result["gains"] = {
        k: result["adaptive"]["net"] - result[k]["net"]
        for k in ("myopic", "fixed", "none")
    }
    return result


def audit(paid, z):
    state = corrected(paid, z)
    schedules = {
        a: fixed(state, a)
        for length in range(3)
        for a in product(QUERIES, repeat=length)
    }
    trees = plans(state, schedules)
    return {
        "prior_paid": 1,
        "posterior": state,
        "fixed_count": len(schedules),
        "tree_count": len(trees),
        "prices": {str(c): compare(state, schedules, trees, c) for c in PRICES},
    }


def study():
    rows = {
        f"{source}/{z}": audit(code, z)
        for source, code in (("A", 1), ("B", -1))
        for z in SIGNS
    }
    for price in PRICES:
        for k in ("adaptive", "fixed", "myopic", "none"):
            vals = {r["prices"][str(price)][k]["net"] for r in rows.values()}
            if len(vals) != 1:
                raise ArithmeticError("source or sign symmetry")
    return {
        "records": rows,
        "record_mass": Q(1, 4),
        "order": LATENT,
        "abstention_reward": DEFER,
        "price_checks": len(rows) * len(PRICES),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, default=str, separators=(",", ":"), allow_nan=False
        )
    )
