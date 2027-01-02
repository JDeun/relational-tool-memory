"""R7664 synthetic tests. Enumerate both possible historical leaders explicitly."""

import unittest

import numpy as np
import rtm_repair_memoconfirm_verify as v


def _cases(rho):
    seq = np.array(list(np.ndindex(4, 4, 4, 4)))
    k = 4 + (seq == 2).sum(1) - (seq == 1).sum(1)
    laws = np.array([[0.57, 0.08, 0.31, 0.04], [0.57, 0.31, 0.08, 0.04]])
    mass = np.zeros((9, 2))
    incorrect = np.zeros((9, 2, 7))
    for old in (0, 1):
        weights = np.bincount(k, weights=laws[old, seq].prod(1), minlength=9) / 2
        for now in (0, 1):
            for event, prob in enumerate(laws[now]):
                a, b = divmod(event, 2)
                weight = weights * prob * (rho if now != old else 1 - rho)
                mass[:, a ^ b] += weight
                for i, p in enumerate(weight):
                    choice = b if i > 4 else a if i < 4 else (a + b) / 2
                    incorrect[i, a ^ b] += p * np.array(
                        [
                            choice,
                            choice,
                            choice,
                            b,
                            a,
                            (a + b) / 2,
                            b if now == 0 else a,
                        ]
                    )
    np.testing.assert_allclose(mass.sum(), 1)
    return mass, incorrect


def _explicit():
    check = np.empty((9, 9, 2, 2))
    rates = np.ones((6, 7))
    for index, rho in enumerate((0, 0.1, 0.25, 0.5, 0.75, 1)):
        mass, wrong = _cases(rho)
        for i, j, a, b in np.ndindex(9, 9, 2, 2):
            left = np.full(7, 0.5)
            if a != b:
                left[:] = a
            elif a and abs(i - 4) != abs(j - 4):
                left[0] = float(abs(i - 4) < abs(j - 4))
            left[1] = 0.5
            check[i, j, a, b] = left[0]
            rates[index] -= (
                left * mass[i, a] * wrong[j, b] + (1 - left) * wrong[i, a] * mass[j, b]
            )
    return {
        "checkLeft": check,
        "repeatChoice": np.array([0, 0, 0, 0, 0.5, 1, 1, 1, 1]),
    }, rates


def _fixture():
    votes = np.zeros((2, 64, 8, 4, 18), np.int8)
    for c, (_, lf, rf) in enumerate(np.ndindex(2, 2, 2)):
        for w, (left, right) in enumerate(np.ndindex(2, 2)):
            sign = 1 if (left ^ right ^ lf ^ rf) == 0 else -1
            votes[0, :, c, w, 0] = sign
            votes[1, :, c, w, 0] = -sign
            votes[:, :32, c, w, 17] = sign
    z, rates = _explicit()
    response = np.full((6, 7, 2, 18), 0.5)
    response[:, :, 0, 0] = rates
    response[:, :, 1, 0] = 1 - rates
    response[:, :, :, 17] = 0.25 + 0.5 * rates[:, :, None]
    return (
        {"vote": votes},
        z,
        {"restore": rates, "response": response, "calls": np.full((6, 7), 3.0)},
    )


class TestMemoConfirmVerify(unittest.TestCase):
    def test_explicit_both_leaders_and_both_tools(self):
        v.verify(*_fixture())

    def test_no_information_and_oracle(self):
        x, _, _ = _fixture()
        rates = v.recount(x)["restore"]
        # At rho = 1/2 either source has mean error .235. On a disagreement
        # this is equally likely to be the correct or incorrect source.
        self.assertAlmostEqual(rates[3, 1], 0.765)
        np.testing.assert_allclose(rates[3, [0, 2, 3, 4, 5]], 0.86835)
        np.testing.assert_allclose(rates[:, 6], 0.9132)
        self.assertGreater(rates[0, 0], rates[0, 2])
        self.assertLess(rates[-1, 0], rates[-1, 2])
        np.testing.assert_allclose((rates[0] + rates[-1]) / 2, rates[3])

    def test_assignment_and_identity(self):
        z = v.decisions()
        check = z["checkLeft"]
        np.testing.assert_array_equal(check + check.transpose(1, 0, 3, 2), 1)
        np.testing.assert_array_equal(check[:, :, 0, 0], 0.5)
        np.testing.assert_array_equal(check[:, :, 1, 0], 1)
        self.assertEqual(check[4, 0, 1, 1], 1)
        self.assertEqual(check[1, 7, 1, 1], 0.5)
        self.assertEqual(z["repeatChoice"][4], 0.5)

    def test_reject_corruption(self):
        x, z, y = _fixture()
        for name, value in z.items():
            with self.subTest(name=name), self.assertRaises(AssertionError):
                v.verify(x, {**z, name: value + 0.01}, y)
        for name, value in y.items():
            with self.subTest(name=name), self.assertRaises(AssertionError):
                v.verify(x, z, {**y, name: value - 0.01})
        x["vote"][1, 12, 0, 2, 1] = 2
        with self.assertRaises(ValueError):
            v.verify(x, z, y)
