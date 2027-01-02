"""GARNET. Price sensor repeats under independent and copied evidence."""

import json
from fractions import Fraction as Q
from itertools import product
from math import comb

import rtm_repair_memodaydory_alhena as a
import rtm_repair_memodaydory_zenith as z

USES = {"now": 256, "next": 1024}
SLOTS = {0: (0,), 7: (1, 2), 8: (3, 4)}
ERRORS = (Q(1, 16), Q(1, 4))
COUNTS = (1, 2, 3, 5)
MODES = ("I", "C", "mix")


def counts(e, n):
    """Integer likelihoods of a count of ones, in order L=0, L=1."""
    bad, den = e.numerator, e.denominator
    good = den - bad
    singleton = den ** (n - 1)

    def independent(k):
        return comb(n, k) * bad**k * good ** (n - k)

    def copied(k):
        return singleton * (good * (k == 0) + bad * (k == n))

    result = {}
    for key, rule in (("I", independent), ("C", copied)):
        result[key] = [(rule(k), rule(n - k)) for k in range(n + 1)]
        if sum(a for a, _ in result[key]) != den**n:
            raise ArithmeticError("marker likelihood")
    # Both mechanisms have the same denominator. Sum joint masses first
    # so agreeing and contradictory observations update the mechanism odds.
    result["mix"] = [
        (i + c, j + d) for (i, j), (c, d) in zip(result["I"], result["C"], strict=True)
    ]
    return result


def posterior(data, key, k):
    x, y = data[key][k]
    if not x + y:
        # A contradiction rules out a literal copy on this history.
        x, y = data["I"][k]
    return Q(y, x + y)


def plan(book, laws, n, q):
    """Choose using the assumed device posterior, evaluate on each device."""
    weights = (q.denominator - q.numerator, q.numerator)
    hit = [0, 0]
    net = [0, 0]
    paid = [0, 0]
    scale = sum(map(sum, laws[0][::5]))
    if laws[0][::5] != laws[1][::5]:
        raise ArithmeticError("device affects unprobed word")
    for offset in range(0, len(laws[0]), 5):
        options = {}
        for action, slots in SLOTS.items():
            h = [0, 0]
            v = [0, 0]
            for j in slots:
                pairs = [law[offset + j] for law in laws]
                u, d = (
                    weights[0] * x + weights[1] * y for x, y in zip(*pairs, strict=True)
                )
                line = book.raw(Q(u, u + d))
                for device, (up, down) in enumerate(pairs):
                    h[device] += up * line[0] + down * line[4]
                    v[device] += up * line[3] + down * line[7]
            mass = sum(laws[0][offset]) if action else 0
            value = [n * x - book.mass * mass for x in v]
            score = weights[0] * value[0] + weights[1] * value[1]
            options[action] = (score, h, value, mass)
        _, hs, vs, fee = max(options.values(), key=lambda x: x[0])
        for device in (0, 1):
            hit[device] += hs[device]
            net[device] += vs[device]
            paid[device] += fee
    factor = 128 * book.mass * scale
    return [
        {"F": Q(h, factor), "net": Q(v, n * factor), "probe": Q(p, scale)}
        for h, v, p in zip(hit, net, paid, strict=True)
    ]


def summarize(data, truth, model, policies):
    mass = error = square = 0
    totals = {h: {"F": 0, "net": 0, "probe": 0} for h in USES}
    for k, (x, y) in enumerate(data[truth]):
        if not x + y:
            continue
        q = posterior(data, model, k)
        mass += x + y
        error += x if 2 * q >= 1 else y
        square += x * q * q + y * (1 - q) ** 2
        for h, metrics in totals.items():
            left, right = policies[h][q]
            for key in metrics:
                metrics[key] += x * left[key] + y * right[key]
    return {
        "error": Q(error, mass),
        "brier": Q(square, mass),
        **{
            h: {k: Q(v, mass) for k, v in metrics.items()}
            for h, metrics in totals.items()
        },
    }


def study():
    book = z.compile_book()
    laws = a.laws()
    policies = {h: {} for h in USES}
    result = []
    for e, n in product(ERRORS, COUNTS):
        data = counts(e, n)
        for h, uses in USES.items():
            pair = [laws[key][h] for key in ("fresh", "original")]
            for model, k in product(MODES, range(n + 1)):
                q = posterior(data, model, k)
                if q not in policies[h]:
                    policies[h][q] = plan(book, pair, uses, q)
        for truth in MODES:
            models = {mode: summarize(data, truth, mode, policies) for mode in MODES}
            ref = models[truth]
            for row in models.values():
                if row["error"] < ref["error"] or row["brier"] < ref["brier"]:
                    raise ArithmeticError("device optimality")
                for h in USES:
                    loss = (ref[h]["net"] - row[h]["net"]) * 10**6
                    if loss < 0:
                        raise ArithmeticError("policy optimality")
                    row[h]["loss_mu"] = loss
            result.append({"e": str(e), "count": n, "truth": truth, "models": models})
    return result


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False, default=float))
