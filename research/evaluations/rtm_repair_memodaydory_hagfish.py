"""HAGFISH. Exact stopping times for calibration under two sharing regimes."""

import json
from fractions import Fraction as Q
from itertools import pairwise
from typing import NamedTuple

import rtm_repair_memodaydory_anglerfish as a
import rtm_repair_memodaydory_pikeperch as p

LIMIT = 32
HORIZONS = (1, 16, 64, 256)
ENV = (0, 1)


class Value(NamedTuple):
    # Per-tool downstream reward already includes that tool's own inspection fees.
    per_tool: Q
    calibration: Q

    def net(self, horizon):
        return horizon * self.per_tool - a.FEE * self.calibration


class State(NamedTuple):
    stay: Q
    terminal: tuple


def blend(left, right, prob_left):
    return Value(
        *(prob_left * x + (1 - prob_left) * y for x, y in zip(left, right, strict=True))
    )


def mixture(pair, stay=a.STAY):
    return blend(pair[0], pair[1], stay)


def setup(old, limit):
    rates = tuple(a.positive(lam, "xor") for lam in (old, 1 - old))
    actual = tuple(p.prior(lam) for lam in (old, 1 - old))
    states = {}
    for m in range(limit + 1):
        for k in range(m + 1):
            likelihoods = tuple(r**k * (1 - r) ** (m - k) for r in rates)
            stay, lam = a.update(old, *likelihoods)
            # Freeze answers and both probe choices at the predictive prior.
            # Answers on future tools never update this cross-tool belief.
            plan = a.policy(lam)
            terminal = tuple(Value(p.evaluate(plan, w).net(a.FEE), Q()) for w in actual)
            states[m, k] = State(stay, terminal)
    return rates, states


def fixed(rates, states, limit):
    rows = []
    for m in range(limit + 1):
        pairs = []
        for h in ENV:
            value = sum(
                a.binomial(m, k, rates[h]) * states[m, k].terminal[h].per_tool
                for k in range(m + 1)
            )
            pairs.append(Value(value, Q(m)))
        rows.append(tuple(pairs))
    return rows


def after_one(rates, negative, positive):
    out = []
    for h in ENV:
        nxt = blend(positive[h], negative[h], rates[h])
        out.append(Value(nxt.per_tool, nxt.calibration + 1))
    return tuple(out)


def backward(rates, states, limit, horizon):
    """Decisions use only the posterior. Regime scores track conditional effects."""
    values = {}
    buy = set()
    tied = set()
    forced_first = None
    for m in reversed(range(limit + 1)):
        for k in range(m + 1):
            state = states[m, k]
            values[m, k] = state.terminal
            if m == limit:
                continue
            continued = after_one(rates, values[m + 1, k], values[m + 1, k + 1])
            if m == 0:
                forced_first = continued
            gain = mixture(continued, state.stay).net(horizon) - mixture(
                state.terminal, state.stay
            ).net(horizon)
            if gain > 0:
                values[m, k] = continued
                buy.add((m, k))
            elif gain == 0:
                tied.add((m, k))
    return values[0, 0], buy, tied, forced_first


def forward(rates, states, limit, buy):
    """Independent path audit. Distinct orders may merge at the same (m,k)."""
    result = []
    for h in ENV:
        active = {0: Q(1)}
        stopped = [Q()] * (limit + 1)
        reward = Q()
        for m in range(limit + 1):
            following = {}
            for k, mass in active.items():
                if (m, k) in buy:
                    for bit, prob in ((0, 1 - rates[h]), (1, rates[h])):
                        following[k + bit] = following.get(k + bit, Q()) + mass * prob
                else:
                    stopped[m] += mass
                    reward += mass * states[m, k].terminal[h].per_tool
            active = following
        if active or sum(stopped) != 1:
            raise ArithmeticError("missing terminal paths")
        result.append(Value(reward, sum(i * prob for i, prob in enumerate(stopped))))
    return tuple(result)


def conditional(adaptive, fixed_best, stop, horizon):
    return {
        "net": str(adaptive.net(horizon)),
        "expected_checks": str(adaptive.calibration),
        "gain_before_calibration_fee": str(
            (adaptive.per_tool - stop.per_tool) * horizon
        ),
        "gain_vs_stop": str(adaptive.net(horizon) - stop.net(horizon)),
        "gain_vs_prior_optimal_fixed": str(
            adaptive.net(horizon) - fixed_best.net(horizon)
        ),
    }


def compare(rates, states, rows, horizon):
    limit = len(rows) - 1
    adaptive, buy, tied, forced = backward(rates, states, limit, horizon)
    if forward(rates, states, limit, buy) != adaptive:
        raise ArithmeticError("forward and backward evaluations disagree")
    avg = mixture(adaptive)
    fixed_net = [mixture(pair).net(horizon) for pair in rows]
    best = fixed_net.index(max(fixed_net))
    gaps = [avg.net(horizon) - v for v in fixed_net]
    if min(gaps) < 0:
        raise ArithmeticError("adaptive policy failed to cover a fixed stopping time")
    baseline = fixed_net[0]
    # One step then forced stop vs one step then optimal future calibration.
    one_step = fixed_net[1] - baseline + a.FEE
    forced_delta = mixture(forced).net(horizon) - baseline
    if forced_delta < one_step - a.FEE or avg.net(horizon) - baseline != max(
        Q(), forced_delta
    ):
        raise ArithmeticError("first decision failed Bellman check")
    return {
        "tools": horizon,
        "buy_first": (0, 0) in buy,
        "one_then_stop_gross_per_tool": str(one_step / horizon),
        "one_then_stop_gross": str(one_step),
        "one_then_stop_net_gain": str(one_step - a.FEE),
        "one_then_optimal_before_first_fee": str(forced_delta + a.FEE),
        "one_then_optimal_net_gain": str(forced_delta),
        "optimal_fixed_m": best,
        "optimal_fixed_net": str(fixed_net[best]),
        "adaptive_minus_fixed_by_m": list(map(str, gaps)),
        "strictly_beats_all_fixed": min(gaps) > 0,
        "conditional": {
            "stay": conditional(adaptive[0], rows[best][0], rows[0][0], horizon),
            "change": conditional(adaptive[1], rows[best][1], rows[0][1], horizon),
            "mixture": conditional(avg, mixture(rows[best]), mixture(rows[0]), horizon),
        },
        "ties_stopped": len(tied),
        "buy_positive_counts_by_m": [
            [k for k in range(m + 1) if (m, k) in buy] for m in range(limit)
        ],
    }


def study(old):
    rates, states = setup(old, LIMIT)
    rows = fixed(rates, states, LIMIT)
    units = [mixture(v).per_tool for v in rows]
    increments = [y - x for x, y in pairwise(units)]
    if min(increments) < 0:
        raise ArithmeticError("negative expected value of free information")
    return {
        "positive_rates_stay_change": list(map(str, rates)),
        "fixed_net_per_tool_before_calibration": list(map(str, units)),
        "gross_marginal_per_tool_from_m_to_m_plus_one": list(map(str, increments)),
        "horizons": [compare(rates, states, rows, h) for h in HORIZONS],
    }


def audit():
    return {
        "limit": LIMIT,
        "prior_stay": str(a.STAY),
        "fee": str(a.FEE),
        "by_old_lambda": {str(old): study(old) for old in p.RATES},
        "note": "m indexes calibration checks from zero. Conditional gains compare frozen policies chosen under 7:1 prior odds. Gross marginal values exclude calibration fees only. Buy lists include unreachable belief states.",
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False, separators=(",", ":")))
