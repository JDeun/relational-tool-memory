"""MINLA. Look ahead without seeing any of the realized outcomes."""

import json
from fractions import Fraction as F

import rtm_repair_memodaydory_bobwhite as b


def marginal(w):
    n = sum(w)
    s, t, u = [b.moment(w, i) for i in range(3)]
    return [(n + g * s) * (n + x * t) * (n + y * u) for g, x, y, _ in b.LATENT]


def next_action(w, r, j):
    scores = b.values(w, r)
    scores[j] = -1
    return b.choose(scores)


def realized(w, proxy, r, j):
    result = 0
    for v in b.SIG:
        guess = 1 if b.moment(b.read(proxy, r, j, v)) > 0 else -1
        actual = b.read(w, r, j, v)
        result += (sum(actual) + guess * b.moment(actual)) // 2
    return result


def solve(i, x, y, r):
    w = b.prior(i, x, y)
    first = b.values(w, r)
    plans = []
    fixed = []
    dif = 0
    loss = 0
    for j in b.ACTIONS:
        value = 0
        blind = [0] * 4
        for v in b.SIG:
            post = b.read(w, r, j, v)
            nxt = b.values(post, r)
            nxt[j] = -1
            k = b.choose(nxt)
            value += nxt[k]
            blind = [l + h for l, h in zip(blind, nxt, strict=True)]
            if j == 3:
                m = marginal(post)
                t = next_action(m, r, j)
                dif += t != k
                loss += nxt[k] - realized(post, m, r, t)
        plans.append(value)
        fixed.append(max(blind))
    greedy = b.choose(first)
    top = max(plans)
    best_greedy = max(v for v, z in zip(plans, first, strict=True) if z == max(first))
    assert min(top - best_greedy, top - max(fixed), loss) >= 0
    return {
        "optimal": top,
        "greedy": plans[greedy],
        "best_greedy": best_greedy,
        "fixed": max(fixed),
        "loss": loss,
        "different": dif,
        "tool_first": plans[3],
        "now": first,
        "plans": plans,
    }


def run(r):
    rows = [(list(case), solve(*case, r)) for case in b.cases()]
    den = len(rows) * b.MASS * 256
    metrics = ("optimal", "greedy", "best_greedy", "fixed", "loss", "tool_first")
    mean = {k: str(F(sum(v[k] for _, v in rows), den)) for k in metrics}
    worse = {
        k: sum(v[k] < v["optimal"] for _, v in rows)
        for k in ("greedy", "best_greedy", "fixed")
    }
    gaps = {
        k: max(rows, key=lambda row, key=k: row[1]["optimal"] - row[1][key])
        for k in worse
    }
    return {
        "mean": mean,
        "worse": worse,
        "largest": gaps,
        "changed": sum(v["different"] for _, v in rows),
        "loss": sum(v["loss"] > 0 for _, v in rows),
        "largest_loss": max(rows, key=lambda row: row[1]["loss"]),
    }


def study():
    return [run(r) for r in b.STRENGTH]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
