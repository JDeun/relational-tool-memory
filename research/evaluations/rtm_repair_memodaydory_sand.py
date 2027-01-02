"""SAND. Integrate finite convention-calibration uncertainty over the REEF law.

A signal-specific error estimate comes from a separate binomial experiment.
The 97 possible error counts are averaged analytically, not sampled. Each
policy chooses its action and prediction before being scored under the true
law. This module never loads prompts, training records or model output.
"""

import json
from fractions import Fraction as F
from itertools import product
from math import comb

import numpy as np

if __package__:
    from . import rtm_repair_memodaydory_cove_exact as cove
    from . import rtm_repair_memodaydory_reef as reef
else:
    import rtm_repair_memodaydory_cove_exact as cove
    import rtm_repair_memodaydory_reef as reef

N = 96
TOL = 1e-12
THRESHOLDS = ("0", "0.02", "0.05", "0.10")
ESTIMATORS = ("laplace", "neutral")


def estimate(k, neutral):
    if type(k) is not int or not 0 <= k <= N:
        raise ValueError("Expected 0 to 96 convention errors")
    rate = F(k + 1, N + 2)
    return F(1, 2) if neutral and abs(rate - F(1, 2)) < F(1, 20) else rate


def training_mass(error):
    pmf = [comb(N, k) * error**k * (1 - error) ** (N - k) for k in range(N + 1)]
    if sum(pmf) != 1:
        raise ArithmeticError("Invalid binomial calibration law")
    return np.asarray(pmf, dtype=np.float64)


def tables(cases, errors):
    """Axes: assumed convention error, history/role, action, five statistics."""
    counts = np.asarray([x for x, _ in cases], dtype=np.int64)
    role = np.asarray([r for _, r in cases], dtype=np.float64)
    role_mass = np.asarray([reef.ROLES[r] for _, r in cases], dtype=np.float64)
    if counts.shape != (len(cases), 4) or np.any((counts < 0) | (counts > 3)):
        raise ValueError("Expected four counts of three old observations")
    rates = np.empty((len(errors), 1, 4))
    rates[:, :, :3] = (0.3, 0.3, 0.2)
    rates[:, 0, 3] = np.asarray(errors, dtype=np.float64)
    if not np.all((rates > 0) & (rates < 1)):
        raise ValueError("Bad channel probability")
    # Mixtures of binomials over three observations of each fair latent bit.
    zero = rates**counts * (1 - rates) ** (3 - counts)
    one = (1 - rates) ** counts * rates ** (3 - counts)
    combinations = np.array([1, 3, 3, 1])[counts]
    mass = (0.5 * (zero + one) * combinations).prod(-1) * role_mass
    x = one / (zero + one)
    e0, e1, w, c = np.moveaxis(x, -1, 0)
    r0, r1 = role.T
    r = r0 + (r1 - r0) * c
    lane = w + (1 - 2 * w) * r
    prior = e0 + (e1 - e0) * lane
    slopes = np.stack(
        (1 - lane, lane, (e1 - e0) * (1 - 2 * r), (e1 - e0) * (1 - 2 * w) * (r1 - r0)),
        axis=-1,
    )
    noise = np.array([0.2, 0.2, 0.1, 0.1])
    z = noise + (1 - 2 * noise) * x
    cov = (1 - 2 * noise) * x * (1 - x) * slopes
    m = prior[..., None]
    post0 = m - cov / (1 - z)
    post1 = m + cov / z
    accuracy = 0.5 + (1 - z) * np.abs(post0 - 0.5) + z * np.abs(post1 - 0.5)
    brier = m * (1 - m) - cov**2 / (z * (1 - z))
    tab = np.empty((*prior.shape, 5, 5))
    tab[..., :4, :] = np.stack((z, post0, post1, accuracy, brier), -1)
    tab[..., 4, :] = np.stack(
        (
            np.zeros_like(prior),
            prior,
            prior,
            0.5 + np.abs(prior - 0.5),
            prior * (1 - prior),
        ),
        -1,
    )
    if not np.isfinite(tab).all() or tab.min() < -TOL or tab.max() > 1 + TOL:
        raise ArithmeticError("Invalid probability table")
    return mass, tab


def decide(tab, threshold):
    """Choose in the believed law. Prefer skip, then lower Brier, then index."""
    acc = tab[..., 3]
    loss = tab[..., 4]
    near = acc >= acc.max(-1, keepdims=True) - TOL
    risk = np.where(near, loss, np.inf)
    action = (risk <= risk.min(-1, keepdims=True) + TOL).argmax(-1)
    gain = np.take_along_axis(acc, action[..., None], axis=-1)[..., 0] - acc[..., 4]
    return np.where(gain > threshold + TOL, action, 4)


def score(tab, true, action):
    """Apply fixed policy forecasts to actual observation and outcome masses."""
    case = np.arange(tab.shape[1])
    forecasts = tab[np.arange(tab.shape[0])[:, None], case, action, 1:3]
    observed = true[case, action, :3]
    p = observed[..., 1:]
    z = observed[..., 0]
    weight = np.stack((1 - z, z), -1)
    accuracy = (weight * np.where(forecasts > 0.5 + TOL, p, 1 - p)).sum(-1)
    brier = (weight * (p * (1 - forecasts) ** 2 + (1 - p) * forecasts**2)).sum(-1)
    return accuracy, brier


def _weights(error, grid):
    pmf = training_mass(error)
    where = {v: i for i, v in enumerate(grid)}
    policies = {"laplace": np.zeros(len(grid)), "neutral": np.zeros(len(grid))}
    for k, weight in enumerate(pmf):
        for name in ESTIMATORS:
            policies[name][where[estimate(k, name == "neutral")]] += weight
    for name, rate in {**reef.FIXED, "known": error}.items():
        policies[name] = np.zeros(len(grid))
        policies[name][where[rate]] = 1.0
    if any(abs(weight.sum() - 1) > TOL for weight in policies.values()):
        raise ArithmeticError("Unnormalized policy")
    return policies


def rates(table, mass, truth, policies, action):
    accuracy, brier = score(table, table[truth], action)
    stats = {}
    for name, prob in policies.items():
        # Only the true signal controls the distribution of the old counts.
        weight = prob[:, None] * mass[truth]
        arms = {a: float(weight[action == i].sum()) for i, a in enumerate(reef.ACTIONS)}
        calls = sum(arms[a] for a in reef.ACTIONS[:4])
        if abs(calls + arms["skip"] - 1) > TOL:
            raise ArithmeticError("Incomplete action distribution")
        stats[name] = {
            "accuracy": float((weight * accuracy).sum()),
            "brier": float((weight * brier).sum()),
            "calls": calls,
            "actions": arms,
        }
    return stats


def comparison(policies):
    decisions = {}
    for name in ESTIMATORS:
        row = policies[name]
        strict = {
            ref: row["accuracy"] > policies[ref]["accuracy"] + TOL
            and row["calls"] < policies[ref]["calls"] - TOL
            for ref in reef.FIXED
        }
        decisions[name] = {"strictVs": strict, "strictVsAll": all(strict.values())}
    changes = {
        m: policies["neutral"][m] - policies["laplace"][m]
        for m in ("accuracy", "calls", "brier")
    }
    return {
        "policies": policies,
        "comparison": decisions,
        "neutralMinusLaplace": changes,
    }


def aggregate(strata):
    overall = {}
    for name in (*ESTIMATORS, *reef.FIXED, "known"):
        rows = [policies[name] for policies in strata.values()]
        overall[name] = {
            metric: sum(r[metric] for r in rows) / len(rows)
            for metric in ("accuracy", "calls", "brier")
        }
        overall[name]["actions"] = {
            a: sum(r["actions"][a] for r in rows) / len(rows) for a in reef.ACTIONS
        }
    return {
        "overall": comparison(overall),
        "bySignal": {s: comparison(p) for s, p in strata.items()},
    }


def verify():
    """Twelve preselected rational cases across the neutral band and extremes."""
    checks = (
        ((0, 3, 0, 1), "10", (0, 1), 0),
        ((3, 0, 2, 1), "30", (0, 0), 18),
        ((3, 0, 3, 3), "50", (0, 1), 43),
        ((2, 0, 0, 3), "80", (1, 0), 44),
        ((1, 1, 2, 2), "10", (1, 1), 46),
        ((3, 0, 3, 3), "50", (0, 1), 48),
        ((1, 3, 1, 2), "30", (0, 1), 49),
        ((2, 0, 2, 0), "80", (1, 0), 52),
        ((3, 0, 1, 2), "50", (0, 1), 53),
        ((0, 1, 3, 2), "10", (1, 1), 80),
        ((0, 3, 0, 2), "30", (1, 0), 95),
        ((0, 3, 0, 0), "80", (0, 1), 96),
    )
    for counts, signal, roles, k in checks:
        real = reef.SIGNALS[signal]
        errors = (real, estimate(k, False), estimate(k, True))
        mass, tab = tables([(counts, roles)], errors)
        exact = []
        for i, error in enumerate(errors):
            weight, means = reef.distribution(counts, error)
            reference = cove.exact(means, roles)
            exact.append(reference)
            if (
                abs(mass[i, 0] - float(weight * reef.ROLES[roles])) > TOL
                or np.max(np.abs(tab[i, 0] - np.asarray(reference, dtype=float))) > TOL
            ):
                raise ArithmeticError("Rational posterior or mass mismatch")
        for threshold in THRESHOLDS:
            choice = decide(tab, float(threshold))
            accuracy, brier = score(tab, tab[0], choice)
            for i, rows in enumerate(exact):
                arm = cove.pick(rows)
                if rows[arm][3] - rows[4][3] <= F(threshold):
                    arm = 4
                hit, loss = reef.score(rows[arm], exact[0][arm])
                if (
                    choice[i, 0] != arm
                    or abs(accuracy[i, 0] - float(hit)) > TOL
                    or abs(brier[i, 0] - float(loss)) > TOL
                ):
                    raise ArithmeticError(
                        "Rational action or miscalibrated replay mismatch"
                    )
    return len(checks)


def run():
    checked = verify()
    cases = list(product(product(range(4), repeat=4), reef.ROLES))
    grid = sorted(
        {estimate(k, False) for k in range(N + 1)}
        | set(reef.SIGNALS.values())
        | set(reef.FIXED.values())
    )
    mass, tab = tables(cases, grid)
    if np.max(np.abs(mass.sum(1) - 1)) > TOL:
        raise ArithmeticError("Invalid grid mass")
    signals = {s: _weights(error, grid) for s, error in reef.SIGNALS.items()}
    report = {}
    for threshold in THRESHOLDS:
        choice = decide(tab, float(threshold))
        report[threshold] = aggregate(
            {
                s: rates(tab, mass, grid.index(reef.SIGNALS[s]), policies, choice)
                for s, policies in signals.items()
            }
        )
    return {
        "cases": len(cases) * len(signals),
        "calibrationTrials": N,
        "calibrationCounts": N + 1,
        "neutralBandProbability": {
            s: float(p["neutral"][grid.index(F(1, 2))]) for s, p in signals.items()
        },
        "tolerance": TOL,
        "rationalCases": checked,
        "thresholds": report,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
