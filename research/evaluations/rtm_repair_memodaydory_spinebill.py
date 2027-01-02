"""SPINEBILL. Exact loss from tying asymmetric source histories."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product

SIGNS = (-1, 1)
GROUPS = ("none", "pairs", "flip", "both")
COST = Q(1, 64)
RELIABILITY = 1 - 2 * Q(1, 8)
# The two possible observation errors are public. Fair latent signs make
# each observed sign independent of its error, hence these four equal masses.
MEANS = tuple(s * (1 - 2 * e) for s, e in product(SIGNS, (Q(1, 8), Q(3, 8))))


def source(history, delta, effect):
    _, b, c, d, e = history
    feature = {"constant": 1, "difference": Q(d - e, 2), "product": b * c}[effect]
    return Q(sum(history), 8) + delta * feature


def projected(history, delta, effect, group):
    """Return the group mean of E[S|H], undoing the flip of S as well as H."""
    a, b, c, d, e = history
    switches = (False, True) if group in ("pairs", "both") else (False,)
    orientations = SIGNS if group in ("flip", "both") else (1,)
    terms = []
    for x, y, s in product(switches, switches, orientations):
        permuted = (a,) + ((c, b) if x else (b, c)) + ((e, d) if y else (d, e))
        terms.append(s * source(tuple(s * h for h in permuted), delta, effect))
    return sum(terms) / len(terms)


def signed_mass(m, u, v, signal):
    """E[target * 1{signal} | observations]. Zero denotes no audit."""
    if not signal:
        return ((1 - m) * u + (1 + m) * v) / 2
    r = RELIABILITY * signal
    return ((1 - m) * (1 - r) * u + (1 + m) * (1 + r) * v) / 4


def sign(x):
    return 1 if x >= 0 else -1


@cache
def decide(m, u, v):
    base = signed_mass(m, u, v, 0)
    checked = tuple(signed_mass(m, u, v, z) for z in SIGNS)
    assert sum(checked) == base
    if sum(map(abs, checked)) - abs(base) > 2 * COST:
        return tuple((z, sign(x)) for z, x in zip(SIGNS, checked, strict=True))
    return ((0, sign(base)),)


@cache
def evaluate(truth, estimate, u, v):
    policy = decide(estimate, u, v)
    signed = sum(answer * signed_mass(truth, u, v, z) for z, answer in policy)
    return (1 + signed) / 2, int(len(policy) == 2)


@cache
def conditional(truth, estimate):
    success = buy = extra = missing = Q(0)
    for u, v in product(MEANS, repeat=2):
        hit, paid = evaluate(truth, estimate, u, v)
        full, wanted = evaluate(truth, truth, u, v)
        assert hit - paid * COST <= full - wanted * COST
        success += hit
        buy += paid
        extra += paid > wanted
        missing += paid < wanted
    return tuple(x / len(MEANS) ** 2 for x in (success, buy, extra, missing))


def summarize(delta, effect, group):
    mse = success = buy = extra = missing = Q(0)
    for history in product(SIGNS, repeat=5):
        truth = source(history, delta, effect)
        estimate = projected(history, delta, effect, group)
        assert abs(truth) <= 1 and abs(estimate) <= 1
        mse += (truth - estimate) ** 2
        s, b, x, y = conditional(truth, estimate)
        success += s
        buy += b
        extra += x
        missing += y
    n = 2**5
    return {
        "delta": delta,
        "effect": effect,
        "group": group,
        "prior_mse": mse / n,
        "probability_mse": mse / (4 * n),
        "success": success / n,
        "buy": buy / n,
        "cost": COST * buy / n,
        "net": (success - COST * buy) / n,
        "buy_changed": (extra + missing) / n,
        "extra": extra / n,
        "missing": missing / n,
    }


def study():
    rows = []
    for delta, effect in product(
        (Q(0), Q(1, 8), Q(1, 4)), ("constant", "difference", "product")
    ):
        block = [summarize(delta, effect, group) for group in GROUPS]
        for row in block:
            row["regret"] = block[0]["net"] - row["net"]
            assert row["regret"] >= 0
            if not row["prior_mse"]:
                assert not row["regret"] and not row["buy_changed"]
        rows.extend(block)
    return {
        "rows": rows,
        "prior_mse_target": "E[S|H]",
        "probability_mse_target": "P(S=+1|H)",
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
