"""Exact risk of carrying an executed-stage relationship across policy splits."""

import argparse
import json
from collections import defaultdict
from fractions import Fraction
from functools import cache
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

import rtm_clean_input_admission as geometry
import rtm_paired_stage_policy as paired
import rtm_staged_relation_prior as memory

RUN = 598
HALF = Fraction(1, 2)
ALL = 15


def population(split):
    for partition in geometry.structure().values():
        words = partition[split]
        mass = Fraction(1, 4 * len(geometry.COHORTS) * len(words))
        for word in words:
            for query in range(4):
                yield word & ALL, word >> 4, query, mass


def initial(approval, parser):
    known = ALL ^ approval
    return approval, known, parser & known


def available(state, query):
    return tuple(flag for flag in (1, 2, 4, 8) if not (state[1] | (1 << query)) & flag)


def reveal(state, flag, rejected):
    approval, known, values = state
    return approval, known | flag, values | (flag if rejected else 0)


def histories(population_rows):
    result = defaultdict(lambda: [Fraction(), Fraction()])
    for approval, parser, query, mass in population_rows:
        state = initial(approval, parser)
        choices = available(state, query)
        after = [reveal(state, flag, parser & flag) for flag in choices] or [state]
        for current in after:
            result[current, query][(parser >> query) & 1] += mass / len(after)
    assert sum(sum(mass) for mass in result.values()) == 1
    return dict(result)


def rejections(counts):
    return counts[1] / sum(counts) if counts else HALF


def one_inspection(source, target, learned, *, masked):
    total = exact = uniform = transferred = shared_regret = missing_regret = 0
    supported = absent = 0
    learned_risk = 0.
    movement = []
    for (state, query), (passed, rejected) in sorted(target.items()):
        if masked and not state[0] & (1 << query):
            continue
        weight = passed + rejected
        key = state, query
        target_p = rejections(target[key])
        base = HALF if not state[1] & (1 << query) else int(bool(state[2] & (1 << query)))
        source_p = rejections(source[key]) if key in source else base
        learned_p = memory.probability(learned, state, query)
        total += weight
        exact += weight * target_p * (1 - target_p)
        uniform += passed * base**2 + rejected * (1 - base)**2
        transferred += passed * source_p**2 + rejected * (1 - source_p)**2
        learned_risk += float(passed) * learned_p**2 + float(rejected) * (1 - learned_p)**2
        penalty = weight * (source_p - target_p)**2
        if key in source:
            supported += weight
            shared_regret += penalty
            if (source_p - HALF) * (target_p - HALF) < 0:
                movement.append((abs(source_p - target_p), weight, key, source_p, target_p))
        else:
            absent += weight
            missing_regret += penalty
    assert transferred == exact + shared_regret + missing_regret and total == supported + absent
    example = None
    if movement:
        _, weight, (state, query), before, after = max(movement)
        example = {"state": state, "query": query, "source": str(before), "held": str(after),
                   "sourceMass": str(sum(source[state, query])), "heldMass": str(weight)}
    return {"mass": str(total), "supportedFraction": str(supported / total),
            "targetBayes": str(exact / total), "uniform": str(uniform / total),
            "sourceBayes": str(transferred / total), "learned": round(learned_risk / float(total), 13),
            "sharedEvidenceRegret": str(shared_regret / total), "missingEvidenceRegret": str(missing_regret / total),
            "oppositeDecisionHistories": len(movement), "oppositeDecisionExample": example}


def inspection_budgets(rows, *, masked):
    priors = defaultdict(dict)
    for approval, parser, query, mass in rows:
        group = priors[approval, query]
        group[parser] = group.get(parser, 0) + mass

    @cache
    def residual(state, query, budget, optimal):
        weights = {parser: mass for parser, mass in priors[state[0], query].items()
                   if parser & state[1] == state[2]}
        total = sum(weights.values())
        if not total:
            return Fraction()
        choices = available(state, query)
        if not budget or not choices:
            rejected = sum(mass for parser, mass in weights.items() if parser & (1 << query))
            return rejected * (total - rejected) / total
        values = [residual(reveal(state, flag, False), query, budget - 1, optimal)
                  + residual(reveal(state, flag, True), query, budget - 1, optimal) for flag in choices]
        return min(values) if optimal else sum(values) / len(values)

    seen = {(initial(approval, parser), query) for approval, parser, query, _ in rows
            if not masked or approval & (1 << query)}
    denominator = sum(mass for approval, _, query, mass in rows if not masked or approval & (1 << query))
    result = {name: [sum(residual(state, query, budget, optimal) for state, query in seen) / denominator
                     for budget in range(4)] for name, optimal in (("random", False), ("optimal", True))}
    assert result["random"][0] == result["optimal"][0]
    assert all(best <= fixed for best, fixed in zip(result["optimal"], result["random"], strict=True))
    assert all(x >= y for values in result.values() for x, y in pairwise(values))
    return {key: [str(value) for value in values] for key, values in result.items()}


def audit(path):
    source, target = (tuple(population(split)) for split in ("train", "held"))
    source_worlds = {a | (p << 4) for a, p, _, _ in source}
    target_worlds = {a | (p << 4) for a, p, _, _ in target}
    assert {geometry.orbit(word) for word in source_worlds}.isdisjoint(geometry.orbit(word) for word in target_worlds)
    fits = json.loads(path.read_text())
    learned = memory.distribution(paired.paired_features(), fits["paired"])
    source_histories, target_histories = histories(source), histories(target)
    result = {"run": RUN, "priorSha256": sha256(path.read_bytes()).hexdigest(), "sourceWorlds": len(source_worlds),
              "heldWorlds": len(target_worlds)}
    for panel, masked in (("all", False), ("masked", True)):
        one = one_inspection(source_histories, target_histories, learned, masked=masked)
        budget = inspection_budgets(target, masked=masked)
        assert one["targetBayes"] == budget["random"][1]
        result[panel] = {"oneInspection": one, "budgetBrier": budget}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.prior), indent=2, sort_keys=True))
