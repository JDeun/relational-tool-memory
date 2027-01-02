"""R7679 synthetic enumeration of pairs and explicit learning transitions."""

import unittest

import numpy as np
import rtm_repair_memopartial_verify as v


def _events(q):
    laws = np.array([[0.57, 0.08, 0.31, 0.04], [0.57, 0.31, 0.08, 0.04]])
    result = []
    for a, b in np.ndindex(4, 4):
        mass = sum(
            (q if l == r else 1 - q) * laws[l, a] * laws[r, b] / 2
            for l, r in np.ndindex(2, 2)
        )
        result.append((a, b, int(a in (1, 2)) + int(b in (1, 2)), mass))
    return result


def _pair(q):
    # Integrate the score increment over both events. For restoration
    # it suffices to count the first event as pairs are exchangeable.
    events = _events(q)
    steps = np.zeros(3)
    result = np.zeros((2, 6))
    for a, b, c, p in events:
        for u, w, k, r in events:
            if (c, k) == (2, 0):
                step = 1 if a == b else -1
            elif (c, k) == (0, 2):
                step = 1 if u == w else -1
            else:
                step = 0
            steps[1 + step] += p * r
            if c == 2:
                # The two hypothetical policies in slots 0 and 1
                # follow and reverse respectively, before reallocation.
                baseline = 0.5
                agree = float(a == b)
                best = agree if q > 0.5 else 1 - agree if q < 0.5 else 0.5
                rates = np.tile([agree, 1 - agree, 0.5, agree, 1 - agree, best], (2, 1))
            elif c == 1:
                baseline = float(0 in (a, b))
                rates = np.full((2, 6), baseline)
            else:
                baseline = ((a == 0) + (b == 0)) / 2
                rates = np.full((2, 6), baseline)
            if (c, k) == (2, 0):
                rates[:] = 1
            if (c, k) == (0, 2):
                rates[0, :] = float(a == 0 and b == 0)
                rates[1, :] = float(a == b)
            rates[:, 2] = baseline
            result += p * r * rates
    np.testing.assert_allclose(steps.sum(), 1)
    return steps, result


def _fixture():
    follow = np.array([0.0] * 8 + [0.5] + [1.0] * 8)
    cases = [_pair(q) for q in (0.9, 0.5, 0.1)]
    expected = np.empty((9, 3, 3, 2, 6))
    for h, (step, _) in enumerate(cases):
        state = np.array([1.0])
        for n in range(9):
            posterior = state @ follow[8 - n : 9 + n]
            for j, (_, rates) in enumerate(cases):
                out = rates.copy()
                out[:, 0] = posterior * rates[:, 0] + (1 - posterior) * rates[:, 1]
                out[:, 1] = (rates[:, 0] + rates[:, 1]) / 2
                expected[n, h, j] = out
            state = np.convolve(state, step)
    vote = np.zeros((2, 64, 8, 4, 20), np.int8)
    for c, (_, lf, rf) in enumerate(np.ndindex(2, 2, 2)):
        for j, (a, b) in enumerate(np.ndindex(2, 2)):
            sign = 1 if (lf ^ rf ^ a ^ b) == 0 else -1
            vote[0, :, c, j, 0] = sign
            vote[1, :, c, j, 0] = -sign
            vote[:, :32, c, j, 19] = sign
    parity = expected[-1, :, :, 1]
    response = np.full((3, 3, 6, 2, 20), 0.5)
    response[:, :, :, 0, 0] = parity
    response[:, :, :, 1, 0] = 1 - parity
    response[:, :, :, :, 19] = 0.25 + 0.5 * parity[..., None]
    return (
        {"vote": vote},
        {"follow": follow},
        {
            "restore": expected[-1, :, :, 0],
            "parity": parity,
            "calls": np.full((3, 3, 6), 3.0),
            "response": response,
            "learning": expected[:, np.arange(3), np.arange(3), 0],
        },
    )


class TestPartialVerify(unittest.TestCase):
    def test_enumerated_events_and_learning(self):
        v.verify(*_fixture())

    def test_two_unchecked_errors_preserve_parity(self):
        x, _, _ = _fixture()
        y = v.recount(x)
        diff = y["parity"] - y["restore"]
        np.testing.assert_array_equal(diff[:, :, 2], 0)
        np.testing.assert_allclose(diff[:, :, [0, 1, 3, 4, 5]], 0.04**2 * 0.39**2)
        np.testing.assert_allclose(y["restore"][:, :, 2], 0.86835)

    def test_zero_data_independence_and_inverted_history(self):
        x, _, _ = _fixture()
        y = v.recount(x)
        curve = y["learning"]
        np.testing.assert_array_equal(curve[0, :, 0], curve[0, :, 1])
        np.testing.assert_array_equal(curve[:, 1, 0], curve[:, 1, 1])
        gain = y["restore"][:, :, 0] - y["restore"][:, :, 1]
        self.assertGreater(gain[0, 0], 0)
        self.assertAlmostEqual(gain[0, 0], -gain[0, 2])
        np.testing.assert_array_equal(gain[1], 0)

    def test_tampered_outputs(self):
        x, z, y = _fixture()
        with self.assertRaises(AssertionError):
            v.verify(x, {"follow": 1 - z["follow"]}, y)
        for key, value in y.items():
            with self.subTest(key=key), self.assertRaises(AssertionError):
                v.verify(x, z, {**y, key: value + 0.001})
        x["vote"][1, 63, 7, 2, 19] = 2
        with self.assertRaises(ValueError):
            v.verify(x, z, y)
