"""NEEDLEJAWED. Compare optimal one-check decisions with dependent polarities.

All posterior laws, history probabilities and clean scores use exact fractions.
Both Gaussian bounds concern discretization. The numerical guard does not
certify roundoff or the special functions. Only identical laws at equal cost
are called exact noisy ties, even after exhausting the refinement budget.
"""

import json
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import atanh, fsum, prod
from random import Random

import rtm_repair_memodaydory_boxelder as b
import rtm_repair_memodaydory_goldbarb as g

TRIPLES = tuple(product(b.SIGNS, repeat=3))
BASE = (1, 2, 5, 11, 23, 53, 127, 293)
COST = Q(1, 256)
AMPLITUDE = 1.0
LEVELS = (512, 4096, 32768)


def distributions():
    seen = set()
    for seed in range(2_903_001, 2_903_065):
        rng = Random(seed)
        row = list(BASE)
        rng.shuffle(row)
        while tuple(row) in seen:
            rng.shuffle(row)
        seen.add(tuple(row))
        yield seed, tuple(row)


def prior(row):
    """F=L0*L1, D0, D1 in lexicographic sign order. L0 is fair."""
    table = dict(zip(TRIPLES, row, strict=True))
    if min(row) <= 0:
        raise ValueError("positive weights required")
    return tuple(table[past * now, d0, d1] for past, now, d0, d1 in b.STATES)


def posterior(weights, history):
    def likelihood(past, now, d0, d1):
        expected = (past * d0, past * d1, now * d0)
        return prod(7 if x == y else 1 for x, y in zip(expected, history, strict=True))

    return tuple(w * likelihood(*s) for w, s in zip(weights, b.STATES, strict=True))


def fee(index):
    return COST if index else Q()


def possible(intervals):
    best = max(v.lower for v in intervals)
    return tuple(i for i, v in enumerate(intervals) if v.upper + b.GUARD >= best)


def classify(scores):
    top = max(x.clean for x in scores)
    clean = tuple(i for i, x in enumerate(scores) if x.clean == top)
    noisy = possible([x.noisy for x in scores])
    if len({(fee(i), scores[i].law) for i in noisy}) > 1:
        kind = "unresolved"
    elif len(noisy) > 1:
        kind = "both_tied" if len(clean) > 1 else "noisy_tie"
    elif len(clean) > 1:
        kind = "clean_tie"
    elif clean == noisy:
        kind = "same_paid" if clean[0] else "both_stop"
    elif not noisy[0]:
        kind = "paid_to_stop"
    elif not clean[0]:
        kind = "stop_to_paid"
    else:
        kind = "strict_paid_reversal"
    return kind, clean, noisy


@cache
def evaluate(laws):
    for n in LEVELS:
        scores = tuple(b.value(law, fee(i), AMPLITUDE, n) for i, law in enumerate(laws))
        kind, clean, noisy = classify(scores)
        if kind != "unresolved":
            break
    return n, scores, kind, clean, noisy


def primitive(t, a):
    """F(t) and its integral from 0 to t from the Gaussian CDF."""
    mean = 2 * g.cdf(a) - 1
    if t <= 0:
        return 0.0, 0.0
    if t >= 1:
        return 1.0, t - mean
    z = atanh(t) / a
    f = g.magnitude_cdf(t, a)
    return f, t * f - mean + (g.cdf(z + a) - g.cdf(z - a))


@cache
def independent(m, a, n):
    """Integrate the maximum's CDF directly, independently of BOXELDER.

    Above 1-w it is just F(z/w). Below that, put t=z/(1-w), r=(1-w)/w.
    The bin average of F(t) F(rt) equals the product of their bin averages
    plus a covariance between zero (both increasing) and the product of
    ranges divided by four (Cauchy-Schwarz and bounded variance).
    """
    w = float(g.weight(m))
    r = (1 - w) / w
    base = w * (primitive(1, a)[1] - primitive(r, a)[1])
    p = q = u = v = 0.0
    products = []
    errors = []
    for j in range(1, n + 1):
        x, y = primitive(j / n, a)
        s, t = primitive(r * (j / n), a)
        products.append((y - q) * (t - v) * n / r)
        errors.append(max(0.0, x - p) * max(0.0, s - u) / (4 * n))
        p, q, u, v = x, y, s, t
    upper = (1 + w) / 2 - (base + (1 - w) * fsum(products)) / 2
    return b.Bounds(upper - (1 - w) * fsum(errors) / 2, upper)


def audit(scores, winner):
    for n in (4096, 32768, 262144):
        bounds = [
            b.Bounds(
                *(
                    fsum(
                        float(p) * independent(m, AMPLITUDE, n)[k] for m, p in score.law
                    )
                    - float(fee(i))
                    for k in (0, 1)
                )
            )
            for i, score in enumerate(scores)
        ]
        if any(b.compare(x.noisy, y) for x, y in zip(scores, bounds, strict=True)):
            raise ArithmeticError("independent integrals disagree")
        if possible(bounds) == (winner,):
            return n, bounds, True
    return n, bounds, False


def witness(seed, row, h, prob, scores, c, j):
    steps, other, confirmed = audit(scores, j)
    details = {}
    for i, v in enumerate(scores):
        mean = sum(m * p for m, p in v.law)
        variance = sum((m - mean) ** 2 * p for m, p in v.law)
        smooth = b.integrate(mean, AMPLITUDE, LEVELS[-1])
        # Difference between the expected nonlinear readout and its value
        # at the mean magnitude. This cancels any action-specific fee.
        premium = b.Bounds(
            v.noisy.lower + float(fee(i)) - smooth.upper,
            v.noisy.upper + float(fee(i)) - smooth.lower,
        )
        details[b.COMMANDS[i]] = {
            "m_probability": [[str(m), str(p)] for m, p in v.law],
            "mean_m": str(mean),
            "variance_m": str(variance),
            "clean_net": str(v.clean),
            "noisy_net": v.noisy,
            "independent_net": other[i],
            "convexity_premium": premium,
        }
    return {
        "seed": seed,
        "weights": row,
        "history": h,
        "history_probability": str(prob),
        "clean_winner": b.COMMANDS[c],
        "noisy_winner": b.COMMANDS[j],
        "clean_margin": str(
            scores[c].clean - max(v.clean for i, v in enumerate(scores) if i != c)
        ),
        "noisy_margin_lower": scores[j].noisy.lower
        - max(v.noisy.upper for i, v in enumerate(scores) if i != j),
        "independent_bins": steps,
        "confirmed": confirmed,
        "actions": details,
    }


def study():
    counts = Counter()
    clean_top = Counter()
    noisy_top = Counter()
    levels = Counter()
    reversals = Counter()
    first = None
    reversal_mass = Q()
    for seed, row in distributions():
        weights = prior(row)
        total = Q()
        for h in TRIPLES:
            post = posterior(weights, h)
            probability = Q(sum(post), sum(weights) * 8**3)
            total += probability
            laws = tuple(b.profile(post, i) for i in range(len(b.COMMANDS)))
            n, _scores, kind, clean, noisy = evaluate(laws)
            counts[kind] += 1
            levels[str(n)] += 1
            clean_top[b.COMMANDS[clean[0]] if len(clean) == 1 else "tie"] += 1
            noisy_top[
                b.COMMANDS[noisy[0]]
                if len(noisy) == 1
                else ("unresolved" if kind == "unresolved" else "tie")
            ] += 1
            if kind == "strict_paid_reversal":
                c, j = clean[0], noisy[0]
                reversal_mass += probability
                reversals[b.COMMANDS[c] + "_to_" + b.COMMANDS[j]] += 1
                if first is None:
                    # Re-evaluate every action at the finest resolution.
                    fine = tuple(
                        b.value(law, fee(i), AMPLITUDE, LEVELS[-1])
                        for i, law in enumerate(laws)
                    )
                    if classify(fine) != (kind, clean, noisy):
                        raise ArithmeticError("refinement changed strict ordering")
                    first = witness(seed, row, h, probability, fine, c, j)
        if total != 1:
            raise ArithmeticError("observations do not partition prior")
    return {
        "study": "NEEDLEJAWED",
        "priors": 64,
        "weight_order": "F=L0*L1,D0,D1 lexicographic -1,+1",
        "history_order": ["H0", "H1", "N0"],
        "histories": sum(counts.values()),
        "cost": str(COST),
        "amplitude": AMPLITUDE,
        "numerical_guard": b.GUARD,
        "intervals": "discretization only, lower then upper",
        "bins": levels,
        "classes": counts,
        "clean_top": clean_top,
        "noisy_top": noisy_top,
        "strict_paid_reversals": counts["strict_paid_reversal"],
        "unresolved": counts["unresolved"],
        "reversal_directions": reversals,
        "reversal_probability_uniform_priors": str(reversal_mass / 64),
        "first_strict_paid_reversal": first,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False, separators=(",", ":")))
