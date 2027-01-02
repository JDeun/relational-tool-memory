"""Hand-calculated examples for a noisy calibration position."""

import unittest

import rtm_repair_memodaydory_clew as clew


class Clew(unittest.TestCase):
    def test_clean_reference(self):
        self.assertEqual(clew.optimal(1, 0, 0), (2.0, -1.0))
        self.assertEqual(clew.optimal(0, 0, 0), (1.0, 0.0))
        self.assertAlmostEqual(clew.hit(clew.BASE, 0, 0, 0), 0.9772498680518208)

    def test_cancelled_signal(self):
        self.assertEqual(clew.hit(clew.SUBTRACT, 3, 0, 1), 0.5)
        self.assertEqual(
            clew.hit(clew.SUBTRACT, 1, 0.5, 0), clew.hit(clew.SUBTRACT, 3, 0.5, 0)
        )

    def test_factorization(self):
        w = (1.25, -0.125)
        self.assertAlmostEqual(
            clew.latent(w, 1.5, 0.25, 0.25), clew.hit(w, 1.5, 0.25, 0.25)
        )
        with self.assertRaises(ValueError):
            clew.hit((0, 0), 1.5, 0.25, 0.25)
        with self.assertRaises(ValueError):
            clew.covariance(0, 1)
