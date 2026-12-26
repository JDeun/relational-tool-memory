"""MERAK. Price the option to remeasure an event before distinct F decisions."""

import json
from collections import defaultdict
from fractions import Fraction as Q

import rtm_repair_memodaydory_kochab as k
import rtm_repair_memodaydory_zenith as z

USES = (1, 16, 64, 256, 1024)
PAID = tuple(f"{kind}{i}" for kind in ("same", "fresh") for i in range(1, 9))
MU = 1_000_000


def _price(book, rows, width):
    """Return (mass, correct F, net value) by original history, on a common scale."""
    priced = []
    for start in range(0, len(rows), width):
        mass = hit = net = 0
        for u, d in rows[start : start + width]:
            row = book.raw(Q(u, u + d))
            mass += u + d
            hit += u * row[0] + d * row[4]
            net += u * row[3] + d * row[7]
        priced.append((mass, hit, net))
    return priced


def _pooled(law, horizon):
    return [
        (u + a, d + b)
        for (u, d), (a, b) in zip(law["P"][horizon], law["R"][horizon], strict=True)
    ]


def _choices(book, base, horizon):
    before = _price(book, _pooled(base, horizon), 1)
    # The additional bit has denominator 50. Index zero reserves the stop action.
    options = [[tuple(50 * v for v in row)] for row in before]
    for fresh in (False, True):
        for position in range(8):
            law = k.distribution(position, fresh)
            after = _price(book, _pooled(law, horizon), 2)
            for actions, result in zip(options, after, strict=True):
                assert result[0] == actions[0][0]
                assert result[2] >= actions[0][2]
                actions.append(result)
    return options


def _choose(actions, mass, uses, optional):
    # Both possible readings have already been integrated out.
    best = max(range(1, len(actions)), key=lambda i: actions[i][2])
    weight, _, net = actions[0]
    if optional and uses * (actions[best][2] - net) <= weight * mass:
        return 0
    return best


def _report(options, policy, mass, uses):
    total = check = hit = net = gain = 0
    weights = defaultdict(int)
    for actions, i in zip(options, policy, strict=True):
        weight, correct, value = actions[i]
        total += weight
        hit += correct
        net += value
        gain += value - actions[0][2]
        if i:
            weights[PAID[i - 1]] += weight
            check += weight
    paid = Q(check, total)
    scale = 128 * mass * total
    gross = Q(gain, scale)
    cost = paid / (128 * uses)
    return {
        "F": Q(hit, scale),
        "net": Q(net, scale) - cost,
        "gain_mu": MU * gross,
        "cost_mu": MU * cost,
        "after_mu": MU * (gross - cost),
        "prob": paid,
        "positions": {key: Q(w, total) for key, w in weights.items()},
    }


def _horizon(book, base, horizon):
    options = _choices(book, base, horizon)
    size = len(options)
    fixed = {}
    for i, key in enumerate(PAID, 1):
        report = _report(options, [i] * size, book.mass, 1)
        fixed[key] = {k: report[k] for k in ("F", "gain_mu")}
    by_n = {}
    for n in USES:
        policies = {"none": [0] * size, "same7": [7] * size, "same8": [8] * size}
        for key, optional in (("always", False), ("optional", True)):
            policies[key] = [_choose(a, book.mass, n, optional) for a in options]
        reports = {
            key: _report(options, p, book.mass, n) for key, p in policies.items()
        }
        assert reports["optional"]["net"] == max(r["net"] for r in reports.values())
        assert reports["always"]["gain_mu"] >= max(r["gain_mu"] for r in fixed.values())
        by_n[str(n)] = reports
    return {"fixed": fixed, "by_n": by_n}


def study():
    book = z.compile_book()
    base = k.distribution()
    return {h: _horizon(book, base, h) for h in ("now", "next")}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=float, allow_nan=False))
