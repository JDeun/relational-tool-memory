"""R6860. Enumerate deterministic one-probe policies with exact event weights."""

from fractions import Fraction
from itertools import product

import numpy as np

METRICS = ("best", "constant", "detect", "told")
LAWS = (((68, 22, 6, 4), (44, 6, 6, 44)), ((55, 25, 15, 5), (38, 12, 12, 38)))
RHO = (0, 10, 25, 50, 100)
POLICIES = tuple(product((0, 1), repeat=2))
TOL = 1e-12


def enumerate_scores(law, rho, axis):
    """Return exact rates for a law and onset probability in integer percent."""
    if (
        len(law) != 4
        or any(not isinstance(n, (int, np.integer)) or n < 0 for n in law)
        or sum(map(int, law)) != 100
        or not isinstance(rho, (int, np.integer))
        or not 0 <= rho <= 100
        or axis not in (0, 1)
    ):
        raise ValueError("Invalid percentage law, onset probability or probe")
    change = Fraction(int(rho), 100)
    branches = ((0, 1 - change), (1, change / 2), (2, change / 2))
    events = []
    for code, percent in enumerate(law):
        for mask, chance in branches:
            bits = divmod(code ^ mask, 2)
            events.append(
                (
                    bits[axis],
                    bits[1 - axis],
                    int(mask != 0),
                    Fraction(int(percent), 100) * chance,
                )
            )
    # Each policy is a lookup table indexed by the observed bit. With the
    # regime reported, use two tables, still sharing one table for both flips.
    forecast = [
        sum(weight for obs, target, _, weight in events if rule[obs] == target)
        for rule in POLICIES
    ]
    detect = max(
        sum(weight for obs, _, onset, weight in events if rule[obs] == onset)
        for rule in POLICIES
    )
    told = max(
        sum(
            weight
            for obs, target, onset, weight in events
            if rules[onset][obs] == target
        )
        for rules in product(POLICIES, repeat=2)
    )
    constant = max(
        score
        for rule, score in zip(POLICIES, forecast, strict=True)
        if rule[0] == rule[1]
    )
    return dict(zip(METRICS, (max(forecast), constant, detect, told), strict=True))


def verify(bound):
    """Audit all forty registered settings, retaining exact rational witnesses."""
    for field, expected in (("laws", LAWS), ("rho", RHO)):
        value = np.asarray(bound[field])
        if value.dtype.kind not in "iu" or not np.array_equal(value, expected):
            raise ValueError(f"Unexpected registered grid: {field}")
    shape = (2, 2, 5, 2)
    numerator = np.empty((len(METRICS), *shape), dtype=np.int64)
    denominator = np.empty_like(numerator)
    for idx in np.ndindex(shape):
        panel, kind, level, axis = idx
        scores = enumerate_scores(LAWS[panel][kind], RHO[level], axis)
        for k, name in enumerate(METRICS):
            numerator[(k, *idx)] = scores[name].numerator
            denominator[(k, *idx)] = scores[name].denominator
    errors = np.empty_like(numerator, dtype=float)
    for k, name in enumerate(METRICS):
        values = np.asarray(bound[name])
        if (
            values.shape != shape
            or values.dtype.kind != "f"
            or not np.isfinite(values).all()
            or values.min() < -TOL
            or values.max() > 1 + TOL
        ):
            raise ValueError(f"Invalid probability grid: {name}")
        errors[k] = abs(values - numerator[k] / denominator[k])
        if errors[k].max() > TOL:
            raise ValueError(f"One-probe enumeration disagrees for {name}")
    return {
        "numerator": numerator,
        "denominator": denominator,
        "error": errors,
        "maxError": errors.max(),
        "checked": np.asarray(numerator[0].size),
        "compared": np.asarray(numerator.size),
        "passed": np.asarray(True),
    }


def report():
    import rtm_repair_parity_bound as src

    bound = src.io.load(src.DEST, src.PINS[6857])
    return {
        "run": 6860,
        "registration": src.REG,
        "sources": [src.PINS[6857]],
        "metrics": METRICS,
        "layout": (
            "Metric, panel, law, onset probability, probe axis. Exact reduced fractions "
            "from four deterministic tables or sixteen table pairs when told the regime. "
            "Checked counts settings. Compared counts scalar rates."
        ),
    }, verify(bound)


if __name__ == "__main__":
    import rtm_repair_parity_bound as src

    src.io.save(src.file(6860, "verify"), *report())
