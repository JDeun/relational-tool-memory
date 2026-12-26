"""DUNLIN. Exhaust all probe counts on new, independently trained KITTIWAKE stacks."""

import json
from fractions import Fraction
from math import comb

import rtm_repair_memodaydory_kittiwake as k
import torch

SEEDS = tuple(range(1839101, 1839113))
RATES = (Fraction(5, 8), Fraction(3, 4), Fraction(7, 8))
SIZES = {"now": 4, "later": 4, "pooled": 8, "both": 4}
COUNTS = range(6)


def support():
    # One canonical delivered history per sufficient count. No hidden channel
    # or current answer is needed to construct the six model inputs.
    pairs = torch.ones((6, 8, 2), dtype=k.DT)
    pairs[:, 3:, 1] = -1
    delivered = torch.ones((6, 8), dtype=k.DT)
    for count in COUNTS:
        delivered[count, 3 + count :] = -1
    return k.weights(pairs, delivered)


def differences(left, right):
    mismatch = left != right
    return {
        "total": int(mismatch.sum()),
        "pairs_changed": int(mismatch.any(0).sum()),
        "all_by_query_count": mismatch.sum(-1).tolist(),
        "conflict_by_query_count": mismatch[:, :, k.CONFLICT].sum(-1).tolist(),
        "cells": mismatch.nonzero().tolist(),
    }


def masses(rate):
    """Joint mass of count and channel. A and B each have prior 1/2."""
    if not isinstance(rate, Fraction) or not Fraction(1, 2) < rate < 1:
        raise ValueError("expected rational reliability strictly between 1/2 and 1")

    def mass(count):
        return comb(5, count) * rate**count * (1 - rate) ** (5 - count) / 2

    result = [(mass(count), mass(5 - count)) for count in COUNTS]
    if sum(x + y for x, y in result) != 1:
        raise ArithmeticError("joint distribution is not normalized")
    return result


def expected(prediction, law):
    """Evaluate four equally weighted signals from the same hidden channel.

    'both' counts a signal once if the two predictions are both correct.
    The two outcomes share a target and must never be multiplied as marginals.
    """
    hits = {key: Fraction(0) for key in SIZES}
    for hidden, signs in enumerate(k.u.SIGNS.T):
        correct = prediction == signs
        per_count = {
            "now": correct[0].sum(-1),
            "later": correct[1].sum(-1),
            "pooled": correct.sum((0, 2)),
            "both": correct.all(0).sum(-1),
        }
        for key, values in per_count.items():
            hits[key] += sum(law[c][hidden] * n for c, n in enumerate(values.tolist()))
    return hits


def lost_hits(disagree, law):
    """Independent regret calculation from disagreements with majority.

    With one wrong horizon relative to majority the two signs split, so the
    joint hit is impossible. With both wrong they agree on the minority.
    """
    loss = {key: Fraction(0) for key in SIZES}
    for c, (pa, pb) in enumerate(law):
        for combo in range(4):
            conflict = combo in (1, 2)
            gap = abs(pa - pb) if conflict else pa + pb
            best = max(pa, pb) if conflict else pa + pb
            a, b = disagree[:, c, combo].tolist()
            loss["now"] += a * gap
            loss["later"] += b * gap
            loss["both"] += best if a != b else a * gap
    loss["pooled"] = loss["now"] + loss["later"]
    return loss


def expectations(pred, rate):
    law = masses(rate)
    majority = pred["channel"]
    optimal = expected(majority, law)
    results = {}
    for key, value in pred.items():
        hits = expected(value, law)
        lost = lost_hits(majority != value, law)
        if any(optimal[q] - hits[q] != lost[q] for q in SIZES):
            raise ArithmeticError("independent majority regret check failed")
        results[key] = {
            "accuracy": {q: str(hits[q] / size) for q, size in SIZES.items()},
            "channel_advantage_hits": {q: str(v) for q, v in lost.items()},
        }
    return results


@torch.no_grad()
def audit(seed):
    stack = k.t.make(seed)
    rng = torch.Generator().manual_seed(seed + 100)
    model = k.train(stack, *k.probes(rng, k.N))
    current = k.selected(stack, model, support())
    pred, delta = k.predict(stack, model, current)
    # Draw no evaluation tools. Check all predictions before attaching masses.
    for value in pred.values():
        if value.shape != (2, 6, 4) or not bool((value.abs() == 1).all()):
            raise ArithmeticError("missing or invalid prediction")
    majority = k.u.SIGNS.T[(torch.arange(6) < 3).long()].expand(2, -1, -1)
    if not torch.equal(pred["channel"], majority):
        raise ArithmeticError("channel control does not select the majority")
    return {
        "seed": seed,
        "route": model.route,
        "validation": model.counts.tolist(),
        "vs_exact": delta,
        "mismatch": {
            key: differences(current.predictions, value)
            for key, value in pred.items()
            if key != "selected"
        },
        "expectations": {str(p): expectations(pred, p) for p in RATES},
    }


def evaluate():
    cases = [audit(seed) for seed in SEEDS]
    return {
        "training_tools": k.N,
        "queries": k.u.QUERIES,
        "counts": list(COUNTS),
        "current_signs": k.u.SIGNS.long().tolist(),
        "cell_axes": ["query_index", "count", "sign_index"],
        "opportunities_per_tool": SIZES,
        "identical_on_every_stack": {
            key: all(row["mismatch"][key]["total"] == 0 for row in cases)
            for key in ("channel", "exact")
        },
        "cases": cases,
    }


if __name__ == "__main__":
    k.t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
