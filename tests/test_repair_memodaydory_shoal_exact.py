"""Hand-computed examples with no study inputs or fitted model."""

import unittest
from fractions import Fraction as F

from rtm_repair_memodaydory_shoal_exact import brute


def scores(accuracy, brier, defer, flip):
    return {
        "accuracy": F(accuracy),
        "brier": F(brier),
        "defer": F(defer),
        "flip": F(flip),
    }


HALF = F(1, 2)
FAIR = scores(HALF, F(1, 4), 1, 0)
NOISY = scores(F(4, 5), F(4, 25), 0, HALF)
PERFECT = scores(1, 0, 0, 0)


class ShoalExact(unittest.TestCase):
    def test_only_role_matters(self):
        # O=0 and E=(0,1), so the target equals R.
        rows = brute((0, 1), 0, HALF)
        self.assertEqual(
            rows,
            {
                "skip": FAIR,
                "effect0": FAIR,
                "effect1": FAIR,
                "orientation": FAIR,
                "role": NOISY,
            },
        )
        for row in rows.values():
            self.assertTrue(all(type(x) is F for x in row.values()))

    def test_unequal_observation_masses(self):
        # The target is 1-O. The two orientation observations have masses
        # 7/20 and 13/20, with target posteriors 4/7 and 1/13.
        rows = brute((1, 0), F(3, 4), 0)
        self.assertEqual(rows["skip"], scores(F(3, 4), F(3, 16), 1, 0))
        self.assertEqual(
            rows["orientation"], scores(F(4, 5), F(12, 91), F(7, 20), F(7, 20))
        )
        self.assertEqual(rows["role"], rows["skip"])

    def test_symmetric_unknown_effects(self):
        # Half the time the requested lane is the unobserved one.
        # Either effect measurement gives forecasts 7/20 and 13/20.
        rows = brute((HALF, HALF), HALF, F(1, 3))
        self.assertEqual(rows["skip"], FAIR)
        self.assertEqual(rows["role"], FAIR)
        self.assertEqual(rows["orientation"], FAIR)
        for arm in ("effect0", "effect1"):
            self.assertEqual(rows[arm], scores(F(13, 20), F(91, 400), 1, HALF))

    def test_known_lane_and_dead_observation(self):
        for noise in (0, 1):
            for lane in (0, 1):
                rows = brute((HALF, HALF), 1, 1 - lane, error=noise)
                self.assertEqual(rows[f"effect{lane}"], scores(1, 0, 0, HALF))
                self.assertEqual(rows[f"effect{1 - lane}"], FAIR)
                for arm in ("skip", "orientation", "role"):
                    self.assertEqual(rows[arm], FAIR)
            for bit in (0, 1):
                rows = brute((bit, 1 - bit), 0, 0, noise)
                self.assertTrue(all(row == PERFECT for row in rows.values()))

    def test_upper_defer_boundary_and_initial_one(self):
        rows = brute((1, 0), 0, F(1, 4), error=0)
        self.assertEqual(rows["skip"], scores(F(3, 4), F(3, 16), 1, 0))
        self.assertEqual(rows["role"], scores(1, 0, 0, F(1, 4)))

    def test_posterior_tie_predicts_zero(self):
        # The prior is 4/5. A negative call has mass 8/25 and posterior 1/2,
        # which changes the decision without changing the expected hit rate.
        rows = brute((0, F(4, 5)), 0, 1)
        self.assertEqual(rows["effect1"], scores(F(4, 5), F(2, 17), F(8, 25), F(8, 25)))
        self.assertEqual(rows["skip"], scores(F(4, 5), F(4, 25), 0, 0))

    def test_noise_erases_information(self):
        rows = brute((F(1, 3), F(3, 4)), F(4, 5), F(2, 7), HALF)
        self.assertTrue(all(row == rows["skip"] for row in rows.values()))

    def test_reject_malformed_inputs(self):
        args = [(HALF, HALF), HALF, HALF, HALF]
        for i, x in ((0, (F(0),)), (0, (1, 2)), (1, True), (2, F(-1, 3)), (3, 0.5)):
            bad = args.copy()
            bad[i] = x
            with self.subTest(i=i, x=x), self.assertRaises(ValueError):
                brute(*bad)
