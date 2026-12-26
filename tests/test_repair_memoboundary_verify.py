"""R7697 synthetic exact checks, including exhaustive short schedules."""

import unittest
from fractions import Fraction
from itertools import product

import numpy as np
import rtm_repair_memoboundary_verify as audit


def _votes():
    data = np.zeros((2, 4, 1024, 20), dtype=np.int8)
    display = np.tile([1, -1, -1, 1, -1, 1, 1, -1], 128)
    data[0, :, :, 0] = np.outer([1, -1, -1, 1], display)
    data[1, :, :, 19] = -data[0, :, :, 0]
    data[:, :, :, 2] = 1
    return data


def _brute(h, n):
    alternatives = []
    for skip in product((0, 1), repeat=n - 1):
        age = 0
        total = Fraction(3, 4)
        for single in skip:
            age = age + 1 if single else 0
            total += Fraction(3, 4) + (abs(1 - 2 * h) ** age / 4 if single else 0)
        alternatives.append((total, skip))
    best = max(v for v, _ in alternatives)
    winner = next(mask for v, mask in alternatives if v == best)
    return best, [True, *(not bit for bit in winner)]


class BoundaryVerifyTest(unittest.TestCase):
    def test_optimal_schedule_against_all_eight_pair_plans(self):
        for h in (Fraction(1, 8), Fraction(1, 2), Fraction(3, 4), Fraction(1)):
            with self.subTest(h=h):
                best, audits = _brute(h, 8)
                restore, parity = audit._law(h, n=8)
                self.assertAlmostEqual(float(best), restore[:, 6].sum())
                np.testing.assert_array_equal(parity[:, 6] != restore[:, 6], audits)

    def test_exact_switch_direction_and_audit_cost(self):
        restore, parity = audit._law(Fraction(1), n=6)
        np.testing.assert_array_equal(restore[:, 0], [0.75, 0.75, 1, 0.75, 1, 1])
        np.testing.assert_array_equal(restore[:, 1], [0.75, 0.5, 1, 0.75, 0.5, 1])
        np.testing.assert_array_equal(restore[:, 2], [0.75, 1, 1, 0.75, 1, 1])
        np.testing.assert_array_equal(restore[:, 5], [0.75, 0.5, 1, 0.5, 1, 0.5])
        np.testing.assert_array_equal(parity[:, 0], [1, 0.75, 1, 1, 1, 1])
        np.testing.assert_array_equal(parity[:, 3], 0.75)
        np.testing.assert_array_equal(parity[:, 4], 1)
        restore, parity = audit._law(Fraction(1, 2))
        np.testing.assert_array_equal(restore, 0.75)
        np.testing.assert_array_equal(parity[:, 6], 1)

    def test_signed_audit_count_tracks_three_step_transitions(self):
        restore, _ = audit._law(Fraction(1, 4), n=8)
        # Three hidden changes contain 0 or 2 flips with probability 36/64.
        # With two audit gaps, equal evidence sends the learner to a coin.
        stay = 36 / 64
        for t, trust in ((4, stay), (7, stay**2 + stay * (1 - stay))):
            self.assertAlmostEqual(
                restore[t, 0], (1 + trust * 0.75 + (1 - trust) * 0.25) / 2
            )
        self.assertAlmostEqual(restore[2, 0], (1 + 0.75**2 + 0.25**2) / 2)

    def test_response_depends_on_parity_and_detects_tampering(self):
        z = {"h": np.array([0.0, 0.02, 0.125, 0.25, 0.5, 0.75, 1.0])}
        x = {"vote": _votes()}
        simulated = [audit._law(Fraction(str(h))) for h in z["h"]]
        joint = np.stack([r for r, _ in simulated])
        parity = np.stack([p for _, p in simulated])
        response = np.full((7, 7, 2, 20), 0.5)
        response[:, :, 0, 0] = parity.mean(1)
        response[:, :, 1, 19] = 1 - parity.mean(1)
        y = {"restore": joint, "parity": parity, "response": response}
        audit.verify(x, z, y)
        y["response"][1, 4, 0, 0] = joint[1, :, 4].mean()
        with self.assertRaisesRegex(AssertionError, "response"):
            audit.verify(x, z, y)
        with self.assertRaises(AssertionError):
            audit.verify(x, {"h": z["h"][::-1]}, y)
        with self.assertRaises(ValueError):
            audit._response(x["vote"][:, :, 1:], parity)


if __name__ == "__main__":
    unittest.main()
