"""BOXELDER. Compare probe rankings under clean and noisy one-bit decisions.

Let A and B be independent absolute posterior means on the two Gaussian
axes, w >= 1/2 and r=(1-w)/w. Averaging over their signs gives
P(hit) = (1 + E[max(w*A,(1-w)*B)])/2. Let F(t)=P(A<=t), G(t)=E[A;A<=t].
The conditional inner integral at B=b is
 f(b)=w*(E[A]-G(r*b))+(1-w)*b*F(r*b),  f'(b)=(1-w)*F(r*b).
On a bin [l,h] for B, replace f'(b) by its monotone left and right
endpoints. Writing P and M for increments of F and G on that bin, each
bound is f(l)*P + f'(endpoint)*(M-l*P). These lower and upper integral
sums use the exact bin probability and first moment, so the gap shrinks
faster than a plain endpoint rectangle. They bound discretization only.
Binary64 arithmetic and erfc are not interval-certified. A separate small
guard is applied when declaring strict numerical orderings.
"""

import json
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import combinations, product
from math import atanh, erfc, fsum, prod, sqrt
from typing import NamedTuple

RATES = (Q(1, 8), Q(3, 8), Q(5, 8), Q(7, 8))
SIGNS = (-1, 1)
STATES = tuple(product(SIGNS, repeat=4))
COMMANDS = ("stop", "N0", "N1", "R0", "R1")
FEE = Q(1, 64)
AMPLITUDE = 1.5
BINS = 8192
GUARD = 1e-12
ROOT2 = sqrt(2)


def reports(state):
    past, now, a, b = state
    return (past * a, past * a, past * b, now * a), (now * a, now * b, a, b)


SIGNALS = tuple(map(reports, STATES))


def prior(rates):
    p, q0, q1 = rates

    def factor(q, negative):
        return q.numerator if negative else q.denominator - q.numerator

    weights = tuple(
        factor(p, left != right) * factor(q0, a < 0) * factor(q1, b < 0)
        for left, right, a, b in STATES
    )
    if sum(weights) != 2 * prod(q.denominator for q in rates):
        raise ArithmeticError("wrong prior mass")
    return weights


def history(weights, observed):
    return tuple(
        w * prod(7 if a == b else 1 for a, b in zip(early, observed, strict=True))
        for w, (early, _) in zip(weights, SIGNALS, strict=True)
    )


def profile(weights, index):
    """Exact law of |E[L1 | reports]| before or after one named probe."""
    den = sum(weights)
    result = Counter()
    signed = Q()
    for z in (0,) if index == 0 else SIGNS:
        mass = moment = 0
        for w, state, (_, checks) in zip(weights, STATES, SIGNALS, strict=True):
            value = w * (8 if not index else 7 if checks[index - 1] == z else 1)
            mass += value
            moment += value * state[1]
        result[Q(abs(moment), mass)] += Q(mass, 8 * den)
        signed += Q(moment, 8 * den)
    if sum(result.values()) != 1 or signed != Q(
        sum(w * s[1] for w, s in zip(weights, STATES, strict=True)), den
    ):
        raise ArithmeticError("posterior averaging failed")
    return tuple(sorted(result.items()))


def moments(t, a, mean):
    """Normal mixture CDF and truncated absolute posterior mean."""
    if t <= 0:
        return 0.0, 0.0
    if t >= 1:
        return 1.0, mean
    z = atanh(t) / a
    high = 0.5 * erfc((z - a) / ROOT2)
    low = 0.5 * erfc((z + a) / ROOT2)
    return 1 - high - low, mean - (high - low)


@cache
def partitions(a, n):
    mean = 1 - erfc(a / ROOT2)
    data = []
    f = g = 0.0
    for i in range(n):
        l = i / n
        next_f, next_g = moments((i + 1) / n, a, mean)
        p, m = next_f - f, next_g - g
        delta = m - l * p
        if p < -GUARD or delta < -GUARD or delta > p / n + GUARD:
            raise ArithmeticError("invalid Gaussian bin")
        data.append(((i + 1) / n, p, m, max(0.0, delta)))
        f, g = next_f, next_g
    return mean, tuple(data)


class Bounds(NamedTuple):
    lower: float
    upper: float


@cache
def integrate(m, a, n):
    w = float(Q(1, 2) + Q(21, 64) * m)
    r = (1 - w) / w
    mean, bins = partitions(a, n)
    f = g = 0.0
    lower = []
    width = []
    for h, prob, first, delta in bins:
        next_f, next_g = moments(r * h, a, mean)
        lower.append(w * (mean - g) * prob + (1 - w) * f * first)
        width.append((1 - w) * max(0.0, next_f - f) * delta)
        f, g = next_f, next_g
    low = (1 + fsum(lower)) / 2
    high = low + fsum(width) / 2
    if high + GUARD < (1 + w * mean) / 2 or low > (1 + w) / 2 + GUARD:
        raise ArithmeticError("projection bound")
    return Bounds(low, high)


class Score(NamedTuple):
    clean: Q
    noisy: Bounds
    law: tuple


@cache
def value(law, cost, a, n):
    ideal = Q(3, 4) + Q(21, 128) * sum(m * p for m, p in law) - cost
    endpoints = Bounds(
        *(
            fsum(float(p) * integrate(m, a, n)[j] for m, p in law) - float(cost)
            for j in (0, 1)
        )
    )
    return Score(ideal, endpoints, law)


def compare(left, right):
    if left.lower > right.upper + GUARD:
        return 1
    if right.lower > left.upper + GUARD:
        return -1
    return 0


def order(x, y):
    return int(x > y) - int(x < y)


def pair_order(a, b):
    clean = order(a.clean, b.clean)
    noisy = compare(a.noisy, b.noisy)
    if not noisy:
        return "overlap"
    if not clean:
        return "clean_tie"
    return "strict_reversal" if clean != noisy else "same"


def classify(scores):
    stop = scores[0]
    clean = max(v.clean for v in scores[1:])
    noisy = Bounds(*(max(v.noisy[j] for v in scores[1:]) for j in (0, 1)))
    was, now = order(clean, stop.clean), compare(noisy, stop.noisy)

    def label(i):
        return "pay" if i > 0 else "stop" if i < 0 else "tie"

    pay = label(was) + "_to_" + (label(now) if now else "overlap")
    # A noisy candidate can be excluded only if another lower bound beats
    # its upper bound. No midpoint is used to select or compare commands.
    best = {i for i in range(1, 5) if scores[i].clean == clean}
    possible = {i for i in range(1, 5) if scores[i].noisy.upper + GUARD >= noisy.lower}
    if best.isdisjoint(possible):
        paid = "strict_reversal"
    elif len(possible) > 1:
        paid = "overlap"
    elif len(best) > 1:
        paid = "clean_tie"
    else:
        paid = "same"
    return pay, paid, sorted(best), sorted(possible)


def describe(rates, observed, scores, indices):
    return {
        "p_q0_q1": rates,
        "observed": observed,
        "clean_best_paid": [COMMANDS[i] for i in indices[0]],
        "possible_noisy_best_paid": [COMMANDS[i] for i in indices[1]],
        "actions": {
            cmd: {"clean": v.clean, "noisy": v.noisy, "mean_magnitude_law": v.law}
            for cmd, v in zip(COMMANDS, scores, strict=True)
        },
    }


def audit():
    decisions = Counter()
    best_paid = Counter()
    paid_when_both = Counter()
    cases_by_event = Counter()
    probability = Counter()
    pairs = {key: Counter() for key in combinations(range(1, 5), 2)}
    examples = {}
    distinct = set()
    widest = 0.0
    distributions = 0
    for rates in product(RATES, repeat=3):
        distributions += 1
        weights = prior(rates)
        den = sum(weights) * 8**4
        observed_mass = 0
        for observed in product(SIGNS, repeat=4):
            w = history(weights, observed)
            observed_mass += sum(w)
            prob = Q(sum(w), den)
            scores = tuple(
                value(profile(w, i), FEE if i else Q(), AMPLITUDE, BINS)
                for i in range(5)
            )
            for score in scores:
                distinct.update(m for m, _ in score.law)
                widest = max(widest, score.noisy.upper - score.noisy.lower)
            pay, paid, ideal, possible = classify(scores)
            decisions[pay] += 1
            probability[pay] += prob
            best_paid[paid] += 1
            if pay == "pay_to_pay":
                paid_when_both[paid] += 1
            events = set()
            for (i, j), counts in pairs.items():
                outcome = pair_order(scores[i], scores[j])
                counts[outcome] += 1
                events.add(outcome)
                if outcome == "strict_reversal":
                    key = f"pair_{COMMANDS[i]}_{COMMANDS[j]}"
                    if key not in examples:
                        examples[key] = describe(
                            rates, observed, scores, (ideal, possible)
                        )
            cases_by_event.update(sorted(events))
            for key in (
                pay,
                "paid_" + paid,
                "both_paid_" + paid if pay == "pay_to_pay" else None,
            ):
                if key and key not in examples:
                    examples[key] = describe(rates, observed, scores, (ideal, possible))
        if observed_mass != den:
            raise ArithmeticError("history mass")
    if sum(probability.values()) != distributions:
        raise ArithmeticError("incomplete decision partition")
    return {
        "distributions": distributions,
        "histories": sum(decisions.values()),
        "bins": BINS,
        "amplitude": AMPLITUDE,
        "guard": GUARD,
        "distinct_magnitudes": len(distinct),
        "widest_net_interval": widest,
        "stop_vs_pay": decisions,
        "stop_vs_pay_mean_probability": {
            k: v / distributions for k, v in probability.items()
        },
        "paid_optimum": best_paid,
        "paid_optimum_if_both_pay": paid_when_both,
        "paid_pairs": {
            f"{COMMANDS[i]}_{COMMANDS[j]}": counts for (i, j), counts in pairs.items()
        },
        "histories_with_any_paid_pair_event": cases_by_event,
        "examples": examples,
        "note": "Strict reversals exclude clean ties. Overlap is unresolved, including equality. Paid-pair event counts may overlap. Histories are counted as ordered strings. Mean probabilities weight priors equally and each history by its own likelihood.",
        "derivation": __doc__,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            audit(), sort_keys=True, allow_nan=False, default=str, separators=(",", ":")
        )
    )
