"""R5799. Enumerate every ordered history independently of the count compression."""

import unittest

import numpy as np

OUTCOMES = np.array([[0, 0], [1, 0], [1, 1]], dtype=float)
# Mixture components are (weight, symmetric concentration, urn reset position).
DEVELOPMENT = ((0.5, 1.0, 0), (0.5, 1.0, 6))
TEST = tuple(
    (weight, alpha, reset)
    for alpha in (0.35, 2.0)
    for weight, reset in ((0.25, 0), (0.125, 4), (0.125, 8))
)


def _joint(history, mixture):
    """Joint mass of each ordered history and one more cause under the same urn."""
    n = len(history)
    rows = np.arange(n)
    joint = np.zeros((n, 3))
    urn = np.empty_like(joint)
    for weight, alpha, reset in mixture:
        mass = np.full(n, weight)
        urn.fill(alpha)
        for t, observed in enumerate(history.T):
            if t == reset:
                urn.fill(alpha)
            age = t if t < reset else t - reset
            mass *= urn[rows, observed] / (3 * alpha + age)
            urn[rows, observed] += 1
        joint += mass[:, None] * urn / (3 * alpha + 12 - reset)
    return joint


def _risks(joint, belief):
    """Integrate both squared errors against true mass, conditioning only on replies."""
    risks = np.zeros_like(joint)
    for action in range(3):
        observed = OUTCOMES[:, action - 1] if action else np.zeros(3)
        for bit in np.unique(observed):
            possible = observed == bit
            weight = belief[:, possible]
            forecast = weight @ OUTCOMES[possible] / weight.sum(axis=1, keepdims=True)
            for cause in np.flatnonzero(possible):
                loss = ((forecast - OUTCOMES[cause]) ** 2).mean(axis=1)
                if action:
                    loss += 0.04
                risks[:, action] += joint[:, cause] * loss
    return risks


def enumerate_costs():
    totals = np.zeros(4)
    priors = np.zeros((2, 3))
    seen = 0
    for start in range(0, 3**12, 3**9):
        index = np.arange(start, start + 3**9)
        history = np.stack(np.unravel_index(index, (3,) * 12), axis=1)
        seen += len(history)
        train = _joint(history, DEVELOPMENT)
        test = _joint(history, TEST)
        priors[0] += train.sum(axis=0)
        priors[1] += test.sum(axis=0)
        direct = train / train.sum(axis=1, keepdims=True)
        estimated = _risks(direct, direct)
        # Exact ties go to the earliest action, even after floating urn updates.
        action = (estimated <= estimated.min(axis=1, keepdims=True) + 1e-14).argmax(
            axis=1
        )
        rows = np.arange(len(history))
        best = _risks(test, test)
        totals += [
            _risks(test, direct)[rows, action].sum(),
            best[rows, action].sum(),
            best.min(axis=1).sum(),
            _risks(test, direct).min(axis=1).sum(),
        ]
    np.testing.assert_equal(seen, 3**12)
    np.testing.assert_allclose(priors.sum(axis=1), 1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(priors, 1 / 3, rtol=0, atol=1e-12)
    direct, fixed, optimal, fixed_belief = map(float, totals)
    np.testing.assert_array_less(-1e-14, min(direct - fixed, fixed - optimal))
    return {
        "direct": direct,
        "optimal": optimal,
        "choiceOnly": direct - fixed_belief,
        "choiceGap": fixed - optimal,
        "forecastGap": direct - fixed,
    }


class AlertCeiling(unittest.TestCase):
    def test_all_ordered_histories(self):
        import rtm_regex_alert_ceiling as ceiling

        expected = enumerate_costs()
        metadata, _ = ceiling.report()
        expected.pop("choiceOnly")
        for key, value in expected.items():
            with self.subTest(key=key):
                self.assertAlmostEqual(metadata[key], value, delta=1e-12)


class DecisionOnly(unittest.TestCase):
    def test_forecasts_held_fixed(self):
        import rtm_regex_alert_ceiling as ceiling

        meta, v = ceiling.report()
        alternative = ceiling.risk(v["prediction"], v["trainingPrediction"]).min(1)
        delta = meta["direct"] - v["mass"] @ alternative
        self.assertAlmostEqual(delta, enumerate_costs()["choiceOnly"], delta=1e-12)
        self.assertLess(delta, 0.001)


if __name__ == "__main__":
    print(enumerate_costs())
