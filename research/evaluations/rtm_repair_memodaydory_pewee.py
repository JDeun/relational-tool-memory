"""PEEWEE. Filter whether two reports share their device across changing events."""

import json
from fractions import Fraction as Q
from itertools import product

RATES = (Q(0), Q(1, 32), Q(1, 4))
FAULT, JITTER, ERROR = Q(1, 16), Q(1, 14), Q(1, 8)
assert FAULT * (1 - JITTER) + (1 - FAULT) * JITTER == ERROR
# State indices 0 and 1 mean independent and shared, respectively.
DISAGREE = (2 * ERROR * (1 - ERROR), 2 * JITTER * (1 - JITTER))
BOTH_WRONG = (ERROR**2, (1 - FAULT) * JITTER**2 + FAULT * (1 - JITTER) ** 2)
BOTH_RIGHT = tuple(1 - 2 * ERROR + w for w in BOTH_WRONG)
assert all(
    u + v + d == 1 for u, v, d in zip(BOTH_WRONG, BOTH_RIGHT, DISAGREE, strict=True)
)
PRIOR_NEG = Q(1, 28)
METHODS = ("filter", "static", "recent")


def state_mass(history, h):
    """Joint law of these disagreements and state at the *last* observation."""
    independent = shared = Q(1, 2)
    for mismatch in history:
        # A symmetric transition also leaves the initial uniform prior unchanged.
        independent, shared = (
            (1 - h) * independent + h * shared,
            h * independent + (1 - h) * shared,
        )
        p, q = DISAGREE
        independent *= p if mismatch else 1 - p
        shared *= q if mismatch else 1 - q
    return independent, shared


def forecast(mass, h):
    independent, shared = mass
    return (h * independent + (1 - h) * shared) / (independent + shared)


def predictions(history, h):
    # The two-event window starts with the stationary marginal.
    return {
        "filter": forecast(state_mass(history, h), h),
        "static": forecast(state_mass(history, Q(0)), Q(0)),
        "recent": forecast(state_mass(history[-2:], h), h),
    }


def double_negative(mass):
    """Joint mass of (--, truth+) and (--, truth-), not yet conditioned on --."""
    pos = sum(a * p for a, p in zip(mass, BOTH_WRONG, strict=True)) * (1 - PRIOR_NEG)
    neg = sum(a * p for a, p in zip(mass, BOTH_RIGHT, strict=True)) * PRIOR_NEG
    return pos, neg


def posterior(shared):
    pos, neg = double_negative((1 - shared, shared))
    return neg / (pos + neg)


def split(mass, h):
    """Only the scorer sees whether the transition after training occurred."""
    a, b = mass
    stay = ((1 - h) * a, (1 - h) * b)
    change = (h * b, h * a)
    return {
        "all": (stay[0] + change[0], stay[1] + change[1]),
        "stay": stay,
        "change": change,
    }


def score(mass, probs):
    """Return joint, not conditional, contributions for a single history."""
    pos, neg = double_negative(mass)
    both = pos + neg
    out = {"mass": sum(mass), "both": both, "truth_negative": neg}
    for method, p in probs.items():
        q = posterior(p)
        shared = p > Q(1, 2)
        negative = q > Q(1, 2)
        out[method] = {
            "identified": mass[int(shared)],
            "brier": mass[0] * p * p + mass[1] * (1 - p) ** 2,
            "posterior_negative": both * q,
            "negative_rate": both * negative,
            "accuracy": neg if negative else pos,
            "flip_vs_static": both
            * (negative != (posterior(probs["static"]) > Q(1, 2))),
        }
    return out


def balanced(values):
    # Joint denominators for Brier scores can have tens of thousands of bits.
    while len(values) > 1:
        values = [a + b for a, b in zip(values[::2], values[1::2])] + (
            values[-1:] if len(values) % 2 else []
        )
    return values[0]


def summarize(rows):
    mass = sum(x["mass"] for x in rows)
    if not mass:
        return {"mass": Q(0), "conditional": None}
    both = sum(x["both"] for x in rows)
    result = {
        "double_negative": both / mass,
        "truth_negative": sum(x["truth_negative"] for x in rows) / both,
    }
    for key in METHODS:
        result[key] = {
            m: balanced([x[key][m] for x in rows])
            / (mass if m in ("identified", "brier") else both)
            for m in rows[0][key]
        }
    return {"mass": mass, "conditional": result}


def evaluate(h):
    parts = {k: [] for k in ("all", "stay", "change")}
    for history in product((0, 1), repeat=10):
        forecast_by_method = predictions(history, h)
        for key, mass in split(state_mass(history, h), h).items():
            parts[key].append(score(mass, forecast_by_method))
    rows = {k: summarize(v) for k, v in parts.items()}
    assert [rows[k]["mass"] for k in ("all", "stay", "change")] == [1, 1 - h, h]
    all_cases = rows["all"]["conditional"]
    assert all_cases["filter"]["posterior_negative"] == all_cases["truth_negative"]
    for key in ("static", "recent"):
        assert all_cases["filter"]["brier"] <= all_cases[key]["brier"]
        assert all_cases["filter"]["identified"] >= all_cases[key]["identified"]
        assert all_cases["filter"]["accuracy"] >= all_cases[key]["accuracy"]
    return rows


def render(x):
    if not isinstance(x, Q):
        raise TypeError(type(x))
    return format(float(x), ".15g")


if __name__ == "__main__":
    print(
        json.dumps(
            {str(h): evaluate(h) for h in RATES},
            sort_keys=True,
            default=render,
            separators=(",", ":"),
        )
    )
