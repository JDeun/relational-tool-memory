"""Synthetic checks of group accounting and control selection for R7257."""

import unittest

import numpy as np
from rtm_repair_queryshift_counts import audit


class QueryShiftCounts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7257)
        self.index = rng.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0))
        self.truth = 1 - 2 * self.index[:, 2]
        self.bank = np.zeros((2, 4, 395, 128), dtype=np.int8)
        self.state = np.zeros((17, 4, 2, 2, 2, 16), dtype=np.int8)
        self.mass = rng.dirichlet(np.ones(17), size=(5, 5))
        self.passed = np.ones(2, dtype=bool)

    def result(self):
        return audit(self.index, self.bank, self.state, self.mass, self.passed)

    def test_primary_and_persistent_errors(self):
        self.bank[:, 0, 150] = self.truth
        self.bank[:, 1, 150] = -self.truth
        # A wrong second observation is simulated by state 1 only for joint
        # errors. All initial states except ++ stay at a tie.
        self.state[:] = 2
        self.state[:, 0] = 0
        self.state[:, 0, :, 1, 1] = 1
        r = self.result()
        self.assertEqual(r["group"].shape, (8, 2, 2, 395))
        self.assertEqual(r["mean"].shape, (2, 2, 395))
        self.assertEqual(r["delta"].shape, (9, 2, 2, 9))
        self.assertEqual(r["accepted"].shape, (2, 2, 9))
        self.assertEqual(r["both"].shape, ())
        self.assertTrue(r["both"])
        np.testing.assert_array_equal(r["group"][:, 0, :, 150], 1)
        joint = (0.2**2 + 0.2) / 2
        expected = 0.7 * (1 - joint) + 0.3 * 0.5
        np.testing.assert_allclose(r["group"][:, 1, :, 150], expected)
        np.testing.assert_allclose(r["delta"][:, 1], expected - 0.5)
        np.testing.assert_allclose(r["mean"], r["group"].mean(0))

    def test_comparator_reselection_and_grid_boundaries(self):
        self.bank[:, :, 150] = self.truth
        self.bank[:, :, 23] = self.truth  # Internal, excluded from the direct set.
        first = self.index[:, 0] == 0
        second = (self.index[:, 0] == 1) & (self.index[:, 1] == 0)
        self.bank[:, :, 1, first] = self.truth[first]
        self.bank[:, :, 148, second] = self.truth[second]
        self.bank[:, :, 232, first] = self.truth[first]
        self.bank[:, :, 233, second] = self.truth[second]
        self.bank[:, :, 394] = self.truth
        self.bank[:, :, 151] = -self.truth
        r = self.result()
        d = r["delta"]
        np.testing.assert_allclose(d[0, ..., 5], 0.5 - 8 / 128)
        np.testing.assert_allclose(d[1, ..., 5], 0.5 - 4 / 112)
        np.testing.assert_allclose(d[2, ..., 5], 0.5 - 8 / 112)
        np.testing.assert_allclose(d[0, ..., 6], 0.5 - 8 / 128)
        np.testing.assert_allclose(d[0, ..., 7], 0.5 - 4 / 128)
        np.testing.assert_allclose(d[..., 8], 0, atol=1e-14)
        np.testing.assert_allclose(d[..., 4], 1)
        self.assertFalse(r["accepted"][..., 8].any())
        self.assertFalse(r["both"])

    def test_thresholds_strict_omissions_and_physical_flags(self):
        self.passed[1] = False
        # Turning three ties into hits passes 1 pp but not 3 pp.
        for g in range(3):
            i = np.flatnonzero(self.index[:, 0] == g)[0]
            self.bank[:, :, 150, i] = self.truth[i]
            self.bank[:, :, 45, i] = -self.truth[i]
        # The candidate advantage against reader 46 is confined to one group.
        self.bank[:, :, 46] = self.bank[:, :, 150]
        self.bank[:, :, 46, i] = -self.truth[i]
        j = np.flatnonzero(self.index[:, 0] == 2)[1]
        self.bank[:, :, 46, j] = -self.truth[j]
        result = self.result()
        self.assertFalse(result["accepted"][:, 0, 0].any())
        self.assertTrue(result["accepted"][:, 0, 1].all())
        self.assertGreater(result["delta"][0, 0, 0, 2], 0.01)
        self.assertEqual(result["delta"][3, 0, 0, 2], 0)
        self.assertFalse(result["accepted"][:, 0, 2].any())
        self.assertFalse(result["accepted"][:, 1].any())

    def test_invalid_layout_or_values(self):
        with self.assertRaises(ValueError):
            audit(self.index, self.bank[:, :, :-1], self.state, self.mass, self.passed)
        with self.assertRaises(ValueError):
            audit(self.index, self.bank, self.state, self.mass, np.ones(2, int))
        for field in (self.index, self.bank, self.state, self.mass):
            saved = field.flat[0]
            field.flat[0] = 9
            with self.assertRaises(ValueError):
                self.result()
            field.flat[0] = saved
