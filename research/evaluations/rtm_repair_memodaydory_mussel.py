"""MUSSEL. Estimate partial sharing from past paid pairs, then price one more B check."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from random import Random
from typing import NamedTuple

RATES = (Q(0), Q(1, 4), Q(3, 4), Q(1))
SIZES = (8, 128)
GROUPS = 24
TEST_SIZE = 512
ACCURACY = Q(7, 8)
PRICE = Q(1, 16)
SIGNS = (-1, 1)


def estimate(pairs):
    # The two independent observation channels attenuate E[AB] by (3/4)^2.
    raw = Q(16 * sum(a * b for a, b in pairs), 9 * len(pairs))
    return min(Q(1), max(Q(), raw))


def learn(history):
    out = {"independent": Q(), "shared": Q(1), "half": Q(1, 2)}
    for n in SIZES:
        q = estimate(history[:n])
        out[f"soft{n}"] = q
        out[f"hard{n}"] = Q(q >= Q(1, 2))
    return out


def likelihood(obs, truth):
    return ACCURACY if obs == truth else 1 - ACCURACY


def hidden(q):
    for a, b in product(SIGNS, repeat=2):
        # Independent draws can coincide too.
        yield a, b, Q(1 + q * a * b, 4)


def repeat_law(q, paired):
    """Exact counterfactual measurement designs, without adding history rows."""
    law = {}
    for u, v in product(SIGNS, repeat=2):
        law[u, v] = sum(
            mass * likelihood(u, a) * likelihood(v, b if paired else a)
            for a, b, mass in hidden(q)
        )
    return law


def identifiability():
    repeat = repeat_law(Q(), False)
    rows = {}
    for q in RATES:
        paired = repeat_law(q, True)
        if repeat_law(q, False) != repeat or sum(paired.values()) != 1:
            raise ArithmeticError("unexpected measurement law")
        moment = sum(u * v * p for (u, v), p in paired.items())
        if moment != q * Q(9, 16):
            raise ArithmeticError("wrong attenuation")
        rows[str(q)] = str(moment)
    return {
        "repeat_A_product": str(sum(u * v * p for (u, v), p in repeat.items())),
        "A_positive_given_two_positive_A": str(ACCURACY**2 / (2 * repeat[1, 1])),
        "paired_product": rows,
    }


class Decision(NamedTuple):
    buy: bool
    stop_sign: int


def choose(p):
    # Expected accuracy after one more receipt is max(current accuracy, 7/8).
    # In the buy region the new sign strictly dominates the existing evidence.
    return Decision(ACCURACY - PRICE > max(p, 1 - p), 1 if p >= Q(1, 2) else -1)


@cache
def decide(q, sum_a, b):
    """Inputs are assumed sharing rate and the four paid observations only."""
    if sum_a not in (-3, -1, 1, 3) or b not in SIGNS or not 0 <= q <= 1:
        raise ValueError("invalid evidence or sharing rate")
    pos = 7 ** ((3 + sum_a) // 2)
    neg = 7 ** ((3 - sum_a) // 2)
    mean_b = q * Q(pos - neg, pos + neg)
    wp = (1 + mean_b) * (7 if b == 1 else 1)
    wn = (1 - mean_b) * (1 if b == 1 else 7)
    return choose(wp / (wp + wn))


@cache
def expected_net(actual, assumed):
    """Independent exact expectation on fresh pairs for the scoring audit only."""
    result = Q()
    for obs in product(SIGNS, repeat=4):
        rule = decide(assumed, sum(obs[:3]), obs[-1])
        for a, b, mass in hidden(actual):
            weight = mass * likelihood(obs[-1], b)
            for r in obs[:3]:
                weight *= likelihood(r, a)
            if rule.buy:
                value = sum(likelihood(t, b) * (int(t == b) - PRICE) for t in SIGNS)
            else:
                value = int(rule.stop_sign == b)
            result += weight * value
    return result


def sign(rng):
    return 1 if rng.getrandbits(1) else -1


def pair(rng, q):
    a, independent = sign(rng), sign(rng)
    return a, a if rng.getrandbits(2) < 4 * q else independent


def trial(rng):
    return sign(rng), (1 if rng.getrandbits(3) else -1)


def receipt(truth, latent):
    action, noise = latent
    hit = action * truth * noise
    return action * hit


def past(seed, q):
    rng = Random(seed)
    rows = []
    for _ in range(max(SIZES)):
        a, b = pair(rng, q)
        rows.append((receipt(a, trial(rng)), receipt(b, trial(rng))))
    return rows


def event(rng, actual, policies):
    a, b = pair(rng, actual)
    # Matching exogenous randomness only. No policy gets another policy's answer.
    first = tuple(trial(rng) for _ in range(3))
    single = trial(rng)
    extra = trial(rng)
    predictions = {}
    for name, rate in policies.items():
        evidence = sum(receipt(a, t) for t in first)
        rule = decide(rate, evidence, receipt(b, single))
        answer = receipt(b, extra) if rule.buy else rule.stop_sign
        predictions[name] = (answer, rule.buy)
    return b, predictions


class Outcome(NamedTuple):
    hits: int
    paid: int
    fixed: int
    lost: int

    @property
    def net16(self):
        return 16 * self.hits - self.paid


def batch(j, seeds):
    q = RATES[j % len(RATES)]
    policies = learn(past(seeds[0], q))
    policies["oracle"] = q
    rng = Random(seeds[1])
    counts = {name: [0, 0, 0, 0] for name in policies}
    for _ in range(TEST_SIZE):
        b, predictions = event(rng, q, policies)
        base = predictions["independent"][0] == b
        for name, (answer, buy) in predictions.items():
            hit = answer == b
            row = counts[name]
            row[0] += hit
            row[1] += buy
            row[2] += hit and not base
            row[3] += base and not hit
    scores = {k: Outcome(*v) for k, v in counts.items()}
    if any(
        v.hits - scores["independent"].hits != v.fixed - v.lost for v in scores.values()
    ):
        raise ArithmeticError("unpaired scores")
    expected = {k: expected_net(q, r) for k, r in policies.items()}
    if max(expected.values()) != expected["oracle"]:
        raise ArithmeticError("a policy beat the true-prior Bayes expectation")
    return q, policies, scores, expected


def omit(deltas, units=1):
    # Remove an entire independent batch, preserving all paired comparisons.
    total = sum(deltas)
    reduced = [total - d for d in deltas]
    denominator = units * TEST_SIZE * (len(deltas) - 1)
    return {
        "min": str(Q(min(reduced), denominator)),
        "max": str(Q(max(reduced), denominator)),
        "positive": sum(d > 0 for d in reduced),
        "zero": reduced.count(0),
    }


def summarize(batches):
    n = len(batches) * TEST_SIZE
    out = {}
    for name in batches[0][1]:
        values = [scores[name] for _, _, scores, _ in batches]
        hits, paid, fixed, lost = map(sum, zip(*values, strict=True))
        net = Q(16 * hits - paid, 16)
        out[name] = {
            "hits": hits,
            "extra": paid,
            "fixed": fixed,
            "lost": lost,
            "net": str(net),
            "net_per_pair": str(net / n),
            "expected_net_per_pair": str(
                sum(e[name] for _, _, _, e in batches) / len(batches)
            ),
            "loo_hit_delta": omit([v.fixed - v.lost for v in values]),
            "loo_net_delta": omit(
                [
                    scores[name].net16 - scores["independent"].net16
                    for _, _, scores, _ in batches
                ],
                16,
            ),
        }
    return {
        "test_pairs": n,
        "methods": out,
        "mean_abs_q_error": {
            f"soft{size}": str(
                sum(abs(p[f"soft{size}"] - q) for q, p, _, _ in batches) / len(batches)
            )
            for size in SIZES
        },
        "loo_net_soft128_minus_soft8": omit(
            [s["soft128"].net16 - s["soft8"].net16 for _, _, s, _ in batches], 16
        ),
    }


def audit():
    seeds = [(2301001 + 10 * j, 2301002 + 10 * j) for j in range(GROUPS)]
    distinct = len({s for group in seeds for s in group})
    if distinct != 2 * GROUPS:
        raise ArithmeticError("seed collision")
    batches = [batch(j, group) for j, group in enumerate(seeds)]
    return {
        "seed_count": distinct,
        "groups": GROUPS,
        "past_checks_per_group": {str(n): 2 * n for n in SIZES},
        "mandatory_checks_per_test_pair": 4,
        "extra_price": str(PRICE),
        "identifiability": identifiability(),
        "q_order": list(map(str, RATES)),
        "estimates": {
            str(n): [str(p[f"soft{n}"]) for _, p, _, _ in batches] for n in SIZES
        },
        "overall": summarize(batches),
        "by_q": {str(q): summarize([v for v in batches if v[0] == q]) for q in RATES},
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False, separators=(",", ":")))
