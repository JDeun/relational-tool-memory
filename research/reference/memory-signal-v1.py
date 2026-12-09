"""Enumerate the memory-identification diagnostic with exact rational arithmetic."""

import json
from collections import defaultdict
from fractions import Fraction
from itertools import product

noise = Fraction(1, 16)
prior = Fraction(1, 2)
support_parities = (0, 1)
query_parity = 1


def probability_one(parity, mode):
    return 1 - noise if parity ^ mode else noise


def summarize(rows, feature):
    buckets = defaultdict(lambda: [Fraction(0), Fraction(0)])
    for history, mass, successes in rows:
        counts = buckets[feature(history)]
        counts[0] += mass
        counts[1] += successes
    return {key: successes / mass for key, (mass, successes) in buckets.items()}


def brier(rows, predict):
    score = Fraction(0)
    for history, mass, successes in rows:
        p = predict(history)
        score += 2 * (mass * p * p + successes * (1 - 2 * p))
    return score


histories = list(product((0, 1), repeat=2))
rows = []
for history, mode in product(histories, (0, 1)):
    mass = prior
    for y, parity in zip(history, support_parities):
        p = probability_one(parity, mode)
        mass *= p if y else 1 - p
    rows.append((history, mass, mass * probability_one(query_parity, mode)))
assert sum(mass for _, mass, _ in rows) == 1

count_only = summarize(rows, sum)
pair_oracle = summarize(rows, tuple)
public_score = brier(rows, lambda _: prior)
count_score = brier(rows, lambda h: count_only[sum(h)])
pair_score = brier(rows, pair_oracle.__getitem__)
shuffled_score = sum(sum(mass for row, mass, _ in rows if row == h)
                     * brier(rows, lambda _: pair_oracle[h]) for h in histories)

assert public_score == count_score == Fraction(1, 2)
assert pair_score < public_score < shuffled_score
assert pair_oracle[(0, 1)] == Fraction(211, 226)
assert pair_oracle[(1, 1)] == prior

metrics = {"public_descriptor": public_score, "outcome_count_only": count_score,
           "matched_pair_evidence": pair_score, "independent_environment_evidence": shuffled_score}
print(json.dumps({
    "noise": str(noise),
    "brier": {key: {"exact": str(score), "value": float(score)} for key, score in metrics.items()},
    "correction": {"query_p_before": str(pair_oracle[(0, 1)]), "query_p_after": str(pair_oracle[(1, 1)])},
}, indent=2))
