"""HONEYGUIDE. Exact fixed-size tests on independent disagreement events."""

import json
from functools import cache

import rtm_repair_memodaydory_grasswren as g
import torch
from rtm_repair_memodaydory_grasswren import D, h, m, s

SEEDS = range(29101001, 29101009)
SIZES = (2048, 8192)
MODES = ("single", "triple", "majority", "sequential")


@cache
def cutoff(n):
    # The inclusive right tail at k is sum_{j=k}^n C(n,j) / 2**n.
    tail = 0
    term = 1
    for k in range(n, -1, -1):
        tail += term
        if 20 * tail > 1 << n:
            return k + 1
        term = term * k // (n - k + 1)
    raise ValueError(n)


def decide(votes, k):
    n = len(votes)
    full = sum(votes) >= k
    yes = 0
    for i in range(n + 1):
        if yes >= k or yes + n - i < k:
            assert (yes >= k) == full
            return full, i
        yes += votes[i]
    raise ValueError("missing terminal")


def policies(votes):
    n = len(votes)
    first = votes[:, 0].tolist()
    triple = (votes.long().sum(1) >= 2).tolist()
    third = votes[:, 0] != votes[:, 1]
    result = {}
    for label, seq, bound in (
        ("single", first, cutoff(n)),
        ("triple", triple, cutoff(n)),
        ("majority", first, n // 2 + 1),
    ):
        act, length = decide(seq, bound)
        visits = 2 * length + int(third[:length].sum()) if label == "triple" else length
        result[label] = {
            "active": int(act),
            "cases": length,
            "visits": visits,
            "full": n * (3 if label == "triple" else 1),
            "cutoff": bound,
        }
    account = den = 1
    length = n
    for j, agree in enumerate(first, 1):
        account *= 5 if agree else 3
        den *= 4
        if account >= 20 * den:
            length = j
            break
    result["sequential"] = {
        "active": int(account >= 20 * den),
        "cases": length,
        "visits": length,
        "full": n,
    }
    return result


def probe(seed, truth, polarity):
    def ask(idx):
        assert len(torch.unique(idx)) == len(idx)
        stream = torch.Generator().manual_seed(seed)
        return m.sign(
            torch.rand(len(idx), 3, dtype=D, generator=stream),
            (g.RHO * polarity * (2 * truth.y[idx] - 1))[:, None],
        )

    return ask


def validate(left, right, ask):
    idx = torch.where((left > 0.5) != (right > 0.5))[0]
    votes = (ask(idx) > 0) == (right[idx, None] > 0.5)
    return {str(n): policies(votes[idx < n]) for n in SIZES}


def episode(seed, axes, p, law, tilt, polarity):
    support = h.trial(seed, 1024, axes, law, tilt)[0]
    new, _ = g.adapt(support, p)
    valid, _, truth = h.trial(seed + 100, 4096, axes, law, tilt)
    first, second, e = g.compare(valid, p, new)
    choices = validate(first, second, probe(seed + 200, truth, polarity))
    test, _, t = h.trial(seed + 300, 1024, axes, law, tilt)
    old, changed, e2 = g.compare(test, p, new)
    y = (t.y if polarity > 0 else 1 - t.y).view(-1, 2)
    for methods in choices.values():
        for row in methods.values():
            score = changed if row["active"] else old
            row.update(
                s.grade(
                    {"new": score.view(-1, 2), "fixed": old.view(-1, 2)},
                    {},
                    y,
                    max(e, e2),
                    "new",
                )
            )
    return choices


def wiring(seed):
    axes, _, p = h.prepare(seed)
    rows = {
        k: episode(seed + 10000 + 1000 * j, axes, p, *v)
        for j, (k, v) in enumerate(g.WORLDS.items())
    }
    return {"seed": seed, "rows": rows}


def total(parts):
    result = s.summary(parts, "new")
    for k in ("visits", "active", "cases", "full"):
        result[k] = sum(r[k] for r in parts)
    delta = result["arms"]["fixed"]["single"]["delta"]
    result["net"] = delta - g.PRICE * result["visits"]
    result["wins"] = s.robust(result, "fixed") and result["net"] > 0
    return result


def study(seeds=SEEDS):
    wires = [wiring(i) for i in seeds]
    test = {}
    gates = {}
    for n in map(str, SIZES):
        test[n] = {}
        for k in g.WORLDS:
            test[n][k] = {
                mode: total([w["rows"][k][n][mode] for w in wires]) for mode in MODES
            }
        gates[n] = {
            mode: all(test[n][k][mode]["wins"] for k in ("erase", "reverse"))
            and not any(test[n][k][mode]["active"] for k in ("tilt", "meaning"))
            for mode in MODES
        }
    return {"wires": wires, "test": test, "gates": gates}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
