"""SANDPLOVER. Reuse paid calibration as a hidden sign changes at a known rate."""

import json
from fractions import Fraction as Q
from functools import lru_cache

POLICIES = ("always", "first", "myopic", "optimal")


def evaluate(h, price, horizon, policy):
    """Known CK makes predicting K equivalent to predicting C. No correctness feedback."""
    switch = h * 16
    fee = price * 128
    assert switch.denominator == fee.denominator == 1
    assert 0 <= h <= 1 and price >= 0 and horizon >= 1 and policy in POLICIES
    k, charge = int(switch), int(fee)

    def predict(a, b):
        # Apply the hazard after the current guess. Relabel the more probable
        # sign first, since both the channel and the loss are sign-symmetric.
        x, y = (16 - k) * a + k * b, (16 - k) * b + k * a
        return (x, y) if x >= y else (y, x)

    @lru_cache(maxsize=4096)
    def plan(left, x, y):
        # x,y are unnormalized masses. The two branches have the same common
        # denominator, so their returned numerators add directly. Each step
        # multiplies the denominator by 8 (response) and 16 (transition).
        total = x + y
        skip = 128 * x
        buy = 16 * (7 * x + max(x, 7 * y)) - charge * total
        compare = policy == "optimal"
        use = (
            policy == "always"
            or (policy == "first" and left == horizon)
            or (policy == "myopic" and buy > skip)
        )
        scale = 128 ** (left - 1)
        if left == 1:
            if use or (compare and buy > skip):
                return buy, (128 * total,)
            return skip, (0,)
        if compare or not use:
            rest, rates = plan(left - 1, *predict(8 * x, 8 * y))
            value = skip * scale + rest
            if not compare:
                return value, (0,) + rates
        # Positive and negative readings have likelihood numerators (7,1)
        # and (1,7), respectively. No hidden outcome is used to select a test.
        plus, rplus = plan(left - 1, *predict(7 * x, y))
        minus, rminus = plan(left - 1, *predict(x, 7 * y))
        probe = buy * scale + plus + minus
        if compare and value >= probe:
            return value, (0,) + rates
        future = tuple(a + b for a, b in zip(rplus, rminus, strict=True))
        return probe, (128 * total * scale,) + future

    score, counts = plan(horizon, 1, 1)
    plan.cache_clear()
    denominator = 2 * 128**horizon
    rates = [Q(n, denominator) for n in counts]
    net = Q(score, denominator)
    purchases = sum(rates)
    hits = net + price * purchases
    assert len(rates) == horizon and all(0 <= p <= 1 for p in rates)
    assert Q(horizon, 2) <= hits <= horizon
    return {
        "hits": str(hits),
        "net": str(net),
        "purchases": str(purchases),
        "rates": list(map(str, rates)),
    }


def compare(h, price, horizon):
    policies = {policy: evaluate(h, price, horizon, policy) for policy in POLICIES}
    best = Q(policies["optimal"]["net"])
    assert all(best >= Q(row["net"]) for row in policies.values())
    gain = best - Q(policies["myopic"]["net"])
    return {**policies, "gain": str(gain), "ahead": gain > 0}


def study():
    return {
        str(h): {
            str(price): {str(n): compare(h, price, n) for n in (1, 4, 12)}
            for price in (Q(1, 16), Q(1, 4))
        }
        for h in (Q(0), Q(1, 16), Q(1, 4))
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
