"""JETTY conditional risk and a separate, exact analysis of historical dependence.

The real history has one old convention shared by all three reports. The
independent counterfactual redraws the transition for every report, while
preserving the marginal error on each report. Only pre-call data are needed.
"""

import json
import sys
from fractions import Fraction as F
from itertools import product
from math import prod

_FLIPS = (F(0), F(1, 4), F(1, 2), F(7, 8))
_ERROR = F(1, 10)
_HALF = F(1, 2)
_FORMS = ("alias", "explicit", "correction")


def _marginal_error(delta):
    return (1 - delta) * _ERROR + delta * (1 - _ERROR)


def _prior(ones, delta, independent=False):
    """Pr(C=1 | past reports). Under dependence first infer H, then C."""
    error = _marginal_error(delta) if independent else _ERROR
    one = (1 - error) ** ones * error ** (3 - ones)
    zero = (1 - error) ** (3 - ones) * error**ones
    posterior = one / (one + zero)
    if independent:
        return posterior
    return (1 - delta) * posterior + delta * (1 - posterior)


def _posterior(prior, z):
    """The new call measures the current convention directly."""
    one = prior * (1 - _ERROR if z else _ERROR)
    zero = (1 - prior) * (_ERROR if z else 1 - _ERROR)
    return one / (zero + one)


def _joint(delta, independent):
    """Enumerate latent bits and errors to tabulate (reports, fresh call, C).

    For the true law H, C and transition are explicitly enumerated with the
    XOR constraint. In the independent law three transitions are drawn.
    This calculation does not use the marginal-error or posterior formulas.
    """
    tables = {x: [[F(0), F(0)], [F(0), F(0)]] for x in product((0, 1), repeat=3)}

    def paths():
        if independent:
            for c, *flips in product((0, 1), repeat=4):
                weight = _HALF * prod(delta if f else 1 - delta for f in flips)
                yield c, tuple(c ^ f for f in flips), weight
        else:
            for h, c, f in product((0, 1), repeat=3):
                if h ^ f == c:
                    yield c, (h, h, h), _HALF * (delta if f else 1 - delta)

    for c, old, weight in paths():
        for a, b, d, fresh in product((0, 1), repeat=4):
            errors = (a, b, d, fresh)
            mass = weight * prod(_ERROR if e else 1 - _ERROR for e in errors)
            reports = (old[0] ^ a, old[1] ^ b, old[2] ^ d)
            tables[reports][c ^ fresh][c] += mass
    if sum(sum(row) for t in tables.values() for row in t) != 1:
        raise ArithmeticError("Joint law lost mass")
    return tables


def _conditional(table, z=None):
    """Return probability mass and conditional chance of C=1."""
    if z is None:
        zeros, ones = map(sum, zip(*table, strict=True))
    else:
        zeros, ones = table[z]
    return zeros + ones, ones / (zeros + ones)


def _gap(ones, delta):
    """Independent minus correct current probability before the fresh call.

    Split votes leave exactly the reliability of one report in either model.
    With three positive votes and t=1-2*error, posterior signed confidence
    is t(3+t²)/(1+3t²). The shared transition multiplies this by x=1-2*delta,
    whereas independent transitions replace t by tx inside the expression.
    """
    if ones in (1, 2):
        return F(0)
    t = 1 - 2 * _ERROR
    x = 1 - 2 * delta
    gap = 4 * x * t**3 * (1 - x**2) / ((1 + 3 * t**2) * (1 + 3 * (t * x) ** 2))
    return gap if ones == 3 else -gap


def _check(delta):
    laws = (_joint(delta, False), _joint(delta, True))
    count = 0
    for reports in laws[0]:
        priors = tuple(
            _prior(sum(reports), delta, independent) for independent in (False, True)
        )
        for z in (0, 1):
            observed = []
            expected = []
            for law, prior in zip(laws, priors, strict=True):
                table = law[reports]
                mass, base = _conditional(table)
                branch, post = _conditional(table, z)
                prob_one = (1 - prior) * _ERROR + prior * (1 - _ERROR)
                observed.append((base, branch / mass, post))
                expected.append(
                    (prior, prob_one if z else 1 - prob_one, _posterior(prior, z))
                )
            if observed != expected:
                raise ArithmeticError("Conditional update disagrees with joint mass")
            # Bayes updating scales a probability difference by the product
            # of the two likelihoods divided by both predictive masses.
            gap = _gap(sum(reports), delta)
            after = gap * _ERROR * (1 - _ERROR) / (observed[0][1] * observed[1][1])
            if (
                observed[1][0] - observed[0][0] != gap
                or observed[1][2] - observed[0][2] != after
            ):
                raise ArithmeticError("Independent-model discrepancy changed")
            count += 1
    return count


def verify():
    """Cross-check COVE's 793 action grids and 64 JETTY history/call cases."""
    if __package__:
        from .rtm_repair_memodaydory_cove_risk import verify as verify_cove
    else:
        from rtm_repair_memodaydory_cove_risk import verify as verify_cove
    return verify_cove() + sum(_check(delta) for delta in _FLIPS)


def _evaluate(actual, assumed, after):
    """Weight both forecasts by the true history and call distribution."""
    sums = {
        name: dict.fromkeys(("accuracy", "brier", "confidence"), F(0))
        for name in ("correct", "independent")
    }
    total = max_error = excess = F(0)
    for reports, table in actual.items():
        for z in (0, 1) if after else (None,):
            mass, target = _conditional(table, z)
            _, other = _conditional(assumed[reports], z)
            total += mass
            max_error = max(max_error, abs(other - target))
            excess += mass * (other - target) ** 2
            for name, p in (("correct", target), ("independent", other)):
                score = sums[name]
                score["accuracy"] += mass * (target if p > _HALF else 1 - target)
                score["brier"] += mass * (target * (1 - p) ** 2 + (1 - target) * p**2)
                score["confidence"] += mass * max(p, 1 - p)
    for score in sums.values():
        score["overconfidence"] = score["confidence"] - score["accuracy"]
    gaps = {
        key + "Gap": sums["independent"][key] - sums["correct"][key]
        for key in sums["correct"]
    }
    if (
        total != 1
        or gaps["brierGap"] != excess
        or gaps["accuracyGap"] > 0
        or sums["correct"]["overconfidence"] != 0
    ):
        raise ArithmeticError("Inconsistent expected risk under the true law")
    return {**sums, **gaps, "maxProbabilityError": max_error}


def reliability():
    """Condition on the signal. Before uses old reports, after always probes C.

    All gaps are independent minus correct, in probability units. The
    overconfidence of a rule is its mean predicted confidence minus its
    expected accuracy. Rationals are converted only for the final report.
    """

    def export(obj):
        if isinstance(obj, dict):
            return {name: export(value) for name, value in obj.items()}
        return float(obj)

    result = {}
    for i, delta in enumerate(_FLIPS):
        actual = _joint(delta, False)
        assumed = _joint(delta, True)
        result[str(i)] = export(
            {
                "flipProbability": delta,
                "marginalError": _marginal_error(delta),
                "before": _evaluate(actual, assumed, False),
                "after": _evaluate(actual, assumed, True),
            }
        )
    return result


def _panel(history):
    """Reuse the other COVE means and counterfactual layout, replacing only C."""
    import numpy as np

    if __package__:
        from .rtm_repair_memodaydory_cove_risk import _panel as cove_panel
    else:
        from rtm_repair_memodaydory_cove_risk import _panel as cove_panel
    means, roles, form, signal = cove_panel(history)
    current = []
    for i, row in enumerate(history):
        if row[4] != i % 4:
            raise ValueError("Unexpected JETTY signal order")
        votes = sum(a ^ b for a, b in row[3])
        current.append(float(_prior(votes, _FLIPS[row[4]])))
    # Counterfactual C flips the current convention and its reports together.
    # Score every arm, including edited histories, under this same reference.
    row = np.arange(len(means))
    p = np.asarray(current)[row // 48]
    means[:, 3] = np.where((row // 12) % 2, 1 - p, p)
    return means, roles, form, signal


def audit(history, choices, raw):
    """Replay only sealed actions and hypothetical branches, returning aggregates."""
    import numpy as np

    if __package__:
        from .rtm_repair_memodaydory_cove_risk import _grid, _risk, _summary
        from .rtm_repair_memodaydory_jetty_grade import ARMS, SEEDS
    else:
        from rtm_repair_memodaydory_cove_risk import _grid, _risk, _summary
        from rtm_repair_memodaydory_jetty_grade import ARMS, SEEDS

    means, conditional, form, signal = _panel(history)
    grid, role, lane = _grid(means, conditional)
    if type(choices) is not dict or set(choices) != set(SEEDS):
        raise ValueError("Unexpected seed set")
    result = {}
    for seed in SEEDS:
        if type(choices[seed]) is not dict or set(choices[seed]) != set(ARMS):
            raise ValueError("Unexpected action arms")
        result[seed] = {}
        for arm in ARMS:
            metrics = _risk(
                grid, role, lane, choices[seed][arm], raw[seed + "_chosen_" + arm]
            )
            result[seed][arm] = {
                "all": _summary(metrics, np.ones(len(means), dtype=bool)),
                "byForm": {
                    name: _summary(metrics, form == j) for j, name in enumerate(_FORMS)
                },
                "bySignal": {str(j): _summary(metrics, signal == j) for j in range(4)},
            }
    return result


if __name__ == "__main__":
    if sys.argv[1:] == ["verify"]:
        print(verify())
    elif sys.argv[1:] == ["reliability"]:
        print(json.dumps(reliability(), sort_keys=True, indent=2, allow_nan=False))
    else:
        raise SystemExit("Expected verify or reliability")
