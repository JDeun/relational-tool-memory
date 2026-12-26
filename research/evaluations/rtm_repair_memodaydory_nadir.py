"""NADIR. Learn how much old evidence matters when the switch rate is hidden."""

import json
from fractions import Fraction as Q
from functools import cache

import rtm_repair_memodaydory_zenith as z

STEPS = 8
HALF = Q(1, 2)
FIXED = Q(1, 16)
COST = Q(1, 128)
SCALE = 16 * 50
METHODS = ("ignore", "latest", "static", "fixed", "mixture", "known")
METRICS = ("accuracy", "brier", "H", "checks", "audit", "net")


def branches(prior, h, bit):
    """Joint U,D masses conditional only on the prefix, split for scoring."""
    u, d = prior
    if bit not in (0, 1) or not 0 <= h <= 1 or (16 * h).denominator != 1:
        raise ValueError("invalid observation or hazard")
    k = int(16 * h)
    x, y = (49, 37) if bit else (1, 13)
    return ((16 - k) * u * x, (16 - k) * d * y), (k * d * x, k * u * y)


def posterior(pair):
    return Q(pair[0], sum(pair))


def beliefs(states, bit):
    # All joint masses use denominator 2 * SCALE**t. A uniform prior over
    # rates thus requires pooling masses, not averaging normalized beliefs.
    pooled = tuple(map(sum, zip(*states.values(), strict=True)))
    latest = Q(49, 86) if bit else Q(1, 14)
    return (
        HALF,
        latest,
        posterior(states[0]),
        posterior(states[FIXED]),
        posterior(pooled),
    )


def prefixes(rates, steps):
    def visit(t, previous):
        for bit in (0, 1):
            split = {h: branches(pair, h, bit) for h, pair in previous.items()}
            states = {h: (u + a, d + b) for h, ((u, d), (a, b)) in split.items()}
            yield t, states, split, beliefs(states, bit)
            if t < steps:
                yield from visit(t + 1, states)

    # The first transition preserves the uniform prior. It is never scored
    # as a switch or a stay.
    yield from visit(1, dict.fromkeys(rates, (1, 1)))


def conditional_scores(book, belief):
    """Choose once from the observable history. Price under each cause."""
    values = []
    for truth in (Q(1), Q(0)):
        hit, checks, audit, net = book.evaluate(belief, truth)
        accuracy = int((belief >= HALF) == bool(truth))
        values.append((accuracy, (belief - truth) ** 2, hit, checks, audit, net - COST))
    return tuple(zip(*values, strict=True))


class Totals:
    def __init__(self):
        self.mass = 0
        self.sums = [Q(0)] * len(METRICS)

    def add(self, pair, scale, scores):
        u, d = (v * scale for v in pair)
        if u + d:
            self.mass += u + d
            for j, (x, y) in enumerate(scores):
                self.sums[j] += u * x + d * y

    def result(self, expected):
        if self.mass != expected:
            raise ArithmeticError("observation mass")
        if not expected:
            return None
        row = dict(zip(METRICS, (v / self.mass for v in self.sums), strict=True))
        if row["net"] != row["H"] - COST * (2 + row["checks"] + row["audit"]):
            raise ArithmeticError("expected one report pair and one calibration")
        return row


def evaluate(book, rates, steps):
    if steps < 1 or len(set(rates)) != len(rates) or not {0, FIXED}.issubset(rates):
        raise ValueError("invalid horizon or hypothesis set")

    @cache
    def price(q):
        return conditional_scores(book, q)

    cells = {
        (h, m): {s: Totals() for s in ("overall", "last", "stay", "switch")}
        for h in rates
        for m in METHODS
    }
    for t, states, split, common in prefixes(rates, steps):
        scale = SCALE ** (steps - t)
        for h, pair in states.items():
            for m, q in zip(METHODS, (*common, posterior(pair)), strict=True):
                scores = price(q)
                group = cells[h, m]
                group["overall"].add(pair, scale, scores)
                if t == steps:
                    group["last"].add(pair, scale, scores)
                if t > 1:
                    stay, switch = split[h]
                    group["stay"].add(stay, scale, scores)
                    group["switch"].add(switch, scale, scores)

    mass = 2 * SCALE**steps
    rows = []
    for h in rates:
        expected = {
            "overall": steps * mass,
            "last": mass,
            "stay": (steps - 1) * mass * (1 - h),
            "switch": (steps - 1) * mass * h,
        }
        summary = {
            m: {s: cells[h, m][s].result(w) for s, w in expected.items()}
            for m in METHODS
        }
        for method, row in summary.items():
            for group, values in row.items():
                if values is None:
                    continue
                known = summary["known"][group]
                values["net_gap"] = known["net"] - values["net"]
                # A hidden switch is scorer-only information. Conditioning on
                # it can change which policy wins within that subgroup.
                if group in ("overall", "last") and (
                    values["net_gap"] < 0
                    or values["accuracy"] > known["accuracy"]
                    or values["brier"] < known["brier"]
                ):
                    raise ArithmeticError("Bayes optimum violated")
            rows.append({"h": str(h), "method": method, **row})
    return rows


def study():
    return {
        "study": "NADIR",
        "steps": STEPS,
        "N": 1,
        "rows": evaluate(z.compile_book(), z.RATES, STEPS),
        "belief": "Ignore uses 1/2 even after the current check. Latest uses that check alone. Static and fixed assume h=0 and 1/16. Mixture learns a single h from six equally likely possibilities. Known uses the true h.",
        "observations": "Only calibration bits update the filter. Neither actual switches nor prediction outcomes are inputs.",
        "groups": "Overall weights all eight times equally. Stay and switch condition on the actual transition into times 2 to 8. Null indicates zero probability.",
        "units": "Accuracy is cause MAP with ties to U. Brier is squared error for U. H is F accuracy. Checks and audit refer to prediction. Net includes an extra 1/128 for calibration at every time. Net gap is known minus method.",
        "precision": "All arithmetic is rational until JSON conversion.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=float, sort_keys=True, separators=(",", ":")))
