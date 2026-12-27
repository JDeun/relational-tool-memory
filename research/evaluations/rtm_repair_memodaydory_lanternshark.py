"""LANTERNSHARK. Value of independently calibrated devices under persistent errors."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from typing import NamedTuple

RATES = (Q(), Q(1, 16), Q(1, 8), Q(1, 4), Q(3, 8), Q(1, 2))
FEES = (Q(), Q(1, 128), Q(1, 32), Q(1, 8))
MULTIPLIERS = ((1, 1, 1), (1, 2, 4))
CAPS = (3, 5)
STOP = -1


@cache
def update(history, device, positive):
    """Sufficient counts for one transcript, not multinomial event masses."""
    j = 2 * device + positive
    return history[:j] + (history[j] + 1,) + history[j + 1 :]


@cache
def masses(q, limit, history, iid):
    """P(transcript,L=-/+1), integer units 1 / [2*(8b)^limit] for q=a/b."""
    a, b = q.numerator, q.denominator
    minus = plus = (8 * b) ** (limit - sum(history))
    for neg, pos in zip(history[::2], history[1::2], strict=True):
        if neg + pos == 0:
            continue
        if iid:
            # Preserve the one-reading accuracy exactly but forget polarity.
            right, wrong = 7 * b - 6 * a, b + 6 * a
            minus *= right**neg * wrong**pos
            plus *= right**pos * wrong**neg
        else:
            factor = b ** (neg + pos - 1)
            minus *= factor * ((b - a) * 7**neg + a * 7**pos)
            plus *= factor * ((b - a) * 7**pos + a * 7**neg)
    return minus, plus


@cache
def direct(q, limit, history):
    """Cross-check the real path by enumerating fixed latent device polarities."""
    a, b = q.numerator, q.denominator
    devices = len(history) // 2
    raw = [0, 0]
    for flipped in product((0, 1), repeat=devices):
        weight = a ** sum(flipped) * (b - a) ** (devices - sum(flipped))
        for sign in (0, 1):
            correct = sum(history[2 * i + (sign ^ v)] for i, v in enumerate(flipped))
            raw[sign] += weight * 7**correct
    scale = (8 * b) ** limit
    den = b**devices * 8 ** sum(history)
    result = masses(q, limit, history, False)
    if any(v * scale != r * den for v, r in zip(raw, result, strict=True)):
        raise ArithmeticError("latent path weights disagree")
    return result


class Metric(NamedTuple):
    hit: Q
    calls: Q
    spent: Q
    net: Q
    brier: Q
    used_third: Q
    excess_brier_same_paths: Q


def optimize(q, limit, fee, multipliers, iid):
    """Memoized Bellman recursion with exact, integer-scaled policy comparisons."""
    root = (0,) * (2 * len(multipliers))
    policy = {}

    def solve(history):
        if history in policy:
            return policy[history][0]
        lo, hi = masses(q, limit, history, iid)
        value = fee.denominator * max(lo, hi)
        chosen = STOP
        if sum(history) < limit:
            for device, price in enumerate(multipliers):
                children = sum(solve(update(history, device, bit)) for bit in (0, 1))
                trial = children - fee.numerator * price * (lo + hi)
                # Strict comparison leaves stop ahead of the smallest index.
                if trial > value:
                    value, chosen = trial, device
        policy[history] = (value, chosen, hi >= lo)
        return value

    solve(root)
    return policy


def evaluate(q, limit, fee, multipliers, iid=False):
    """Choose using one model, then score every frozen leaf under the true law."""
    policy = optimize(q, limit, fee, multipliers, iid)
    den = 2 * (8 * q.denominator) ** limit
    root = (0,) * (2 * len(multipliers))
    total = hits = calls = billed = used = 0
    model_hits = model_billed = 0
    brier = excess = Q()

    def visit(h):
        nonlocal \
            total, \
            hits, \
            calls, \
            billed, \
            used, \
            brier, \
            excess, \
            model_hits, \
            model_billed
        _, act, predict_positive = policy[h]
        if act != STOP:
            # Prefixes with the same counts have the same action but represent
            # different reachable transcripts. Traverse both branches each time.
            return [act, visit(update(h, act, 0)), visit(update(h, act, 1))]
        actual = direct(q, limit, h)
        model = masses(q, limit, h, iid)
        mass = sum(actual)
        units = sum(
            price * (h[2 * i] + h[2 * i + 1]) for i, price in enumerate(multipliers)
        )
        total += mass
        hits += actual[predict_positive]
        calls += mass * sum(h)
        billed += mass * units
        used += mass * int(len(h) >= 6 and h[4] + h[5] > 0)
        model_hits += model[predict_positive]
        model_billed += sum(model) * units
        prob = Q(model[1], sum(model))
        # Binary Brier score on P(L=+1), irrespective of the predicted sign.
        brier += actual[0] * prob**2 + actual[1] * (1 - prob) ** 2
        excess += mass * (prob - Q(actual[1], mass)) ** 2
        return "+" if predict_positive else "-"

    tree = visit(root)
    if (
        total != den
        or model_hits * fee.denominator - model_billed * fee.numerator
        != policy[root][0]
    ):
        raise ArithmeticError("policy replay failed")
    spent = fee * Q(billed, den)
    value = Metric(
        Q(hits, den),
        Q(calls, den),
        spent,
        Q(hits, den) - spent,
        brier / den,
        Q(used, den),
        excess / den,
    )
    return value, tree


def setting(q, limit, fee, prices):
    values = {}
    for d in (1, 2, 3):
        arms = {}
        for name, iid in (("persistent", False), ("iid", True)):
            metrics, tree = evaluate(q, limit, fee, prices[:d], iid)
            arms[name] = {**metrics._asdict(), "tree": tree}
        loss = arms["persistent"]["net"] - arms["iid"]["net"]
        if loss < 0 or arms["persistent"]["excess_brier_same_paths"]:
            raise ArithmeticError("true-model optimum violated")
        arms["iid_net_loss"] = loss
        values[str(d)] = arms
    for model in ("persistent", "iid"):
        nets = [values[str(i)][model]["net"] for i in (1, 2, 3)]
        if model == "persistent" and nets != sorted(nets):
            raise ArithmeticError("more available actions harmed the optimum")
    return {
        "q": q,
        "limit": limit,
        "fee": fee,
        "multipliers": prices,
        "devices": values,
    }


def summarize(rows):
    def describe(pairs):
        index, peak = max(pairs, key=lambda item: item[1])
        return {
            "cases": len(pairs),
            "strict": sum(v > 0 for _, v in pairs),
            "max": peak,
            "example_index": index if peak > 0 else None,
        }

    out = {}
    for small, big in (("1", "2"), ("2", "3"), ("1", "3")):
        out[big + "_minus_" + small] = describe(
            [
                (
                    i,
                    r["devices"][big]["persistent"]["net"]
                    - r["devices"][small]["persistent"]["net"],
                )
                for i, r in rows
            ]
        )
    out["iid_net_loss"] = {
        str(d): describe([(i, r["devices"][str(d)]["iid_net_loss"]) for i, r in rows])
        for d in (1, 2, 3)
    }
    out["strict_third_use"] = sum(
        r["devices"]["3"]["persistent"]["used_third"] > 0 for _, r in rows
    )
    return out


def audit():
    rows = [
        setting(q, limit, fee, prices)
        for limit, prices, q, fee in product(CAPS, MULTIPLIERS, RATES, FEES)
    ]
    indexed = list(enumerate(rows))
    return {
        "overall": summarize(indexed),
        "by_limit": {
            str(cap): summarize([(i, r) for i, r in indexed if r["limit"] == cap])
            for cap in CAPS
        },
        "by_design": [
            {
                "limit": cap,
                "multipliers": prices,
                **summarize(
                    [
                        (i, r)
                        for i, r in indexed
                        if r["limit"] == cap and r["multipliers"] == prices
                    ]
                ),
            }
            for cap, prices in product(CAPS, MULTIPLIERS)
        ],
        "rows": rows,
        "note": "Zero-based example indices refer to rows. Trees are [device, negative branch, positive branch]. Devices start at zero. Both policies are scored under persistent polarity. Brier is squared error on P(L=+1). Excess Brier compares probabilities on the same reached leaves. Device gains refer to optimal net under the true law.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            audit(), sort_keys=True, allow_nan=False, separators=(",", ":"), default=str
        )
    )
