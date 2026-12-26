"""CROSSTREE. Exact allocation of sixteen past error observations across tools."""

import json
from collections import defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import comb

import rtm_repair_memodaydory_caprail as c

BUDGET = 16
DEPTHS = (1, 2, 4, 8)
SOURCES = ("known", "one")
POLICIES = ("bayes", "modal", "ignore", "perfect")
HALF = F(1, 2)


def observations(m):
    """P(observation | L), P(observation | H) for three disjoint events."""
    if m < 1:
        raise ValueError("Each tool needs an observation")
    low, high = (law[0] ** m for law in c.LAWS)
    return ((1 - low, F(0)), (low, high), (F(0), 1 - high))


def pair_likelihood(a, b, rho):
    """Integrate the uniform source and the match event of a historical pair."""
    same = a[0] * b[0] + a[1] * b[1]
    different = a[0] * b[1] + a[1] * b[0]
    return (rho * same + (1 - rho) * different) / 2


def pair_statistics(m):
    # Under the low rate store the mass at each likelihood ratio high/low.
    ratios = defaultdict(F)
    matches = {r: F(0) for r in c.RATES}
    for a, b in product(observations(m), repeat=2):
        low, high = (pair_likelihood(a, b, r) for r in c.RATES)
        ratios[high / low] += low
        # Equal marginal priors. All-zero evidence favors H, both other
        # observation classes identify a law exactly.
        if (a[1] > a[0]) == (b[1] > b[0]):
            matches[c.RATES[0]] += low
            matches[c.RATES[1]] += high
    # Modal classification errs only on all-zero samples from L.
    q = F(1, 3) ** m
    if any(matches[r] != q + r * (1 - q) ** 2 for r in c.RATES):
        raise ArithmeticError("Modal match frequencies")
    return ratios, matches


def combine(ratios, n):
    """Convolve n conditionally independent historical tool pairs."""
    mass = {F(1): F(1)}
    for _ in range(n):
        out = defaultdict(F)
        for a, p in mass.items():
            for b, q in ratios.items():
                out[a * b] += p * q
        mass = out
    if sum(mass.values()) != 1 or sum(x * p for x, p in mass.items()) != 1:
        raise ArithmeticError("Incomplete history likelihood")
    return mass


def predicted_rate(ratio):
    """Posterior mean of the transfer rate for an equal two-point prior."""
    return (c.RATES[0] + c.RATES[1] * ratio) / (1 + ratio)


def counted(n, p):
    """Treat the observed count as true, even for noisy modal labels."""
    out = defaultdict(F)
    for k in range(n + 1):
        estimate = c.transfer((1,) * k + (0,) * (n - k))
        out[estimate] += comb(n, k) * p**k * (1 - p) ** (n - k)
    return out


def histories(m):
    if m not in DEPTHS:
        raise ValueError("Unregistered allocation")
    n = BUDGET // (2 * m)
    ratios, modal = pair_statistics(m)
    mass = combine(ratios, n)
    prior = {}
    for r in c.RATES:
        full = {
            predicted_rate(x): p if r == c.RATES[0] else p * x for x, p in mass.items()
        }
        prior[r] = {
            "bayes": full,
            "modal": counted(n, modal[r]),
            "perfect": counted(n, r),
            "ignore": {HALF: F(1)},
        }
        if any(sum(w.values()) != 1 for w in prior[r].values()):
            raise ArithmeticError("Incomplete predictive law")
    # Check calibration directly against the true rate masses at each estimate.
    for name in ("bayes", "perfect", "ignore"):
        a, b = (prior[r][name] for r in c.RATES)
        for t, p in a.items():
            if t * (p + b[t]) != c.RATES[0] * p + c.RATES[1] * b[t]:
                raise ArithmeticError("Uncalibrated posterior")
    return prior, {
        "pairs": n,
        "likelihoodRatios": len(mass),
        "modalMatchRate": {str(r): modal[r] for r in c.RATES},
    }


def sources(mode):
    if mode == "known":
        return ((F(1), F(0)), (F(0), F(1)))
    if mode == "one":
        return observations(1)
    raise ValueError("Unregistered source evidence")


def target_probability(rate, observation):
    """P(target is H) using the source observation, never its modal class."""
    low, high = observation
    return ((1 - rate) * low + rate * high) / (low + high)


def action(z, y):
    before, gain, after = c.value(z, y)
    probe = gain > c.COST
    return c.Decision(before, probe, after if probe else (before,) * 4)


def plan(mode, estimate):
    return tuple(
        tuple(action(target_probability(estimate, obs), y) for y in range(4))
        for obs in sources(mode)
    )


@cache
def payoff(mode, rho, actions):
    """Enumerate actual source, target, true bits, errors and unrelated probe."""
    row = dict.fromkeys(c.METRICS, F(0))
    total = F(0)
    for law in (0, 1):
        # CAPRAIL events already include the probability 1/2 of this source law.
        for y, aux, truth, p in c.events(rho, (), law):
            for obs, plans in zip(sources(mode), actions, strict=True):
                w = p * obs[law]
                total += w
                d = plans[y]
                old = d.before == truth
                new = d.after[aux] == truth
                if old:
                    row["before"] += w
                if new:
                    row["accuracy"] += w
                if d.probe:
                    row["probeRate"] += w
                if old != new:
                    row["fixed" if new else "lost"] += w
    row["net"] = row["accuracy"] - c.COST * row["probeRate"]
    if (
        total != 1
        or row["before"] + row["fixed"] - row["lost"] != row["accuracy"]
        or row["fixed"] + row["lost"] > row["probeRate"]
    ):
        raise ArithmeticError("Invalid outcome mass")
    return row


def expected(mode, rho, dist):
    # Merge beliefs that induce the same decisions before scoring.
    masses = defaultdict(F)
    for t, p in dist.items():
        masses[plan(mode, t)] += p
    total = dict.fromkeys(c.METRICS, F(0))
    for actions, p in masses.items():
        for k, v in payoff(mode, rho, actions).items():
            total[k] += p * v
    return total


def panel(mode, laws):
    rows = {
        str(r): {name: expected(mode, r, laws[r][name]) for name in POLICIES}
        for r in c.RATES
    }
    prior = {
        name: {k: sum(t[name][k] for t in rows.values()) / 2 for k in c.METRICS}
        for name in POLICIES
    }
    # Observing the true match count is sufficient for the rate. A prior
    # inequality need not hold separately under each of the two true rates.
    for name in ("ignore", "modal"):
        if not prior[name]["net"] <= prior["bayes"]["net"] <= prior["perfect"]["net"]:
            raise ArithmeticError("Inconsistent prior ordering")
    return {**rows, "prior": prior}


def comparison(data):
    middle = {}
    advantage = {}
    for m, panels in data.items():
        advantage[m] = {
            r: part["bayes"]["net"] - part["modal"]["net"] for r, part in panels.items()
        }
    for m in ("2", "4"):
        middle[m] = all(
            data[m]["prior"]["bayes"]["net"] > data[e]["prior"]["bayes"]["net"]
            for e in ("1", "8")
        )
    return {
        "beatsBothEndpoints": middle,
        "anyMiddleBetter": any(middle.values()),
        "bayesMinusModalNet": advantage,
        "strictAtBothRates": {
            m: all(v[str(r)] > 0 for r in c.RATES) for m, v in advantage.items()
        },
    }


def report():
    data = {mode: {} for mode in SOURCES}
    diagnostic = {}
    for m in DEPTHS:
        laws, diagnostic[str(m)] = histories(m)
        for mode in SOURCES:
            data[mode][str(m)] = panel(mode, laws)
    return {
        "budget": BUDGET,
        "cost": c.COST,
        "bySource": data,
        "diagnostics": diagnostic,
        "comparison": {mode: comparison(data[mode]) for mode in SOURCES},
    }


if __name__ == "__main__":
    print(json.dumps(report(), default=str, indent=2, sort_keys=True))
