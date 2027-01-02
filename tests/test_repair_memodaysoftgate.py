"""Synthetic checks for public site ordering and soft source decisions."""

import unittest

import numpy as np
from rtm_repair_memodaysoftgate_data import reconstruct
from rtm_repair_memodaysoftgate_policy import choose
from rtm_repair_memodaysoftgate_score import grade

eq = np.testing.assert_array_equal


def example():
    order = np.roll(np.arange(32), 5)
    ranks = np.arange(0, 16, 2)
    sites = np.full((2, 2, 9), -1, dtype=int)
    bits = np.full_like(sites, -1)
    sites[:, :, :8] = order[ranks]
    bits[0, :, :8] = [0, 0, 0, 0, 1, 0, 0, 1]
    bits[1, :, :8] = [0, 0, 0, 0, 1, 1, 1, 0]
    sites[:, 1, 8] = order[[1, 17]]
    bits[:, 1, 8] = [1, 0]
    table = {"ranks": np.tile(ranks, (16, 1)), "posterior": np.zeros((16, 32))}
    after = np.zeros((16, 32, 2, 32))
    p = np.arange(32) / 32
    table["posterior"][9] = p
    table["posterior"][14] = 1 - p
    after[9, 1, 1] = p / 2
    after[14, 17, 0] = 1 - p / 2
    return order, sites, bits, table, {"after": after}


def constant_results():
    results = np.zeros((64, 4, 4, 5, 2))
    results[:, :3, :, :, 0] = 300
    results[:, :3, 0, 3, 0] = 307
    results[:, :3, 0, 4, 0] = 308
    results[:, :3, 0, 3, 1] = 0.001
    results[:, 3, :, :, 0] = 512
    return results


class SoftGateTest(unittest.TestCase):
    def test_ninth_rank_and_outcome_use_public_order(self):
        order, sites, bits, table, plan = example()
        posterior = reconstruct(order, sites, bits, table, plan)
        self.assertEqual(posterior.shape, (2, 2, 32))
        for rank, public in enumerate(order):
            p = rank / 32
            eq(posterior[:, :, public], [[p, p / 2], [1 - p, 1 - p / 2]])

    def test_reject_duplicate_ninth_site(self):
        order, sites, bits, table, plan = example()
        sites[1, 1, 8] = sites[1, 0, 7]
        with self.assertRaisesRegex(ValueError, "repeats"):
            reconstruct(order, sites, bits, table, plan)

    def test_both_policies_must_observe_the_same_opening(self):
        order, sites, bits, table, plan = example()
        bits[0, 0, 4] ^= 1
        with self.assertRaises(AssertionError):
            reconstruct(order, sites, bits, table, plan)
        bits[0, 1, 4] ^= 1
        sites[0, :, 2] = order[3]
        with self.assertRaises(AssertionError):
            reconstruct(order, sites, bits, table, plan)

    def test_rounding_applies_only_to_hard_choices(self):
        values = np.array([0, 0.499999, 0.5, 0.5 + 1e-13, 0.5 + 1e-12, 1])
        p = np.zeros((64, 4, 64, 2, 32))
        p[..., 0, :6] = values
        p[..., 1, :6] = values[::-1]
        scores = np.broadcast_to(
            np.arange(6)[None, :, None, None, None], (3, 6, 2, 64, 4)
        )
        output = choose(p, scores)
        eq(output["base"][:, 0, 0, 0], [0, 1, 4, 5])
        self.assertFalse(output["p"][..., 0, :].any())
        eq(output["p"][..., 2::2, :], p)
        hard = [0, 0, 0, 0, 1, 1]
        eq(output["p"][0, 0, 0, 1, :6], hard)
        eq(output["p"][0, 0, 0, 3, :6], hard[::-1])
        p[2, 0, 0, 0, 0] = -0.01
        with self.assertRaises(ValueError):
            choose(p, scores)

    def test_exact_hit_error_and_comparator_thresholds(self):
        data = constant_results()
        result = grade(data)
        eq(result["exceptions"][:, :, 0], 512)
        eq(result["ci"][0, 0], [1, 1])
        np.testing.assert_allclose(result["ci"][0, 1], [0.001, 0.001])
        eq(result["advCI"], np.full((3, 2), 8))
        for key in ("adopt", "calibration", "candidate"):
            self.assertTrue(result[key])
        data[:, :3, 3, 4, 0] += 0.25
        self.assertFalse(grade(data)["candidate"])
        data[:, :3, 0, 4, 1] = 0.002
        bad = grade(data)
        self.assertFalse(bad["adopt"])
        self.assertFalse(bad["calibration"])

    def test_calibration_tolerates_half_a_hit(self):
        data = constant_results()
        data[:, :3, 0, 4, 0] = 306.5
        result = grade(data)
        self.assertTrue(result["calibration"])
        self.assertFalse(result["adopt"])
        self.assertFalse(result["candidate"])
        data[:, :3, 0, 4, 0] -= 0.125
        self.assertFalse(grade(data)["calibration"])

    def test_one_influential_history_cannot_secure_positive_lower_bounds(self):
        data = constant_results()
        data[:, :3, 0, 3] = [307, 0]
        data[:, :3, 0, 4] = [307, 0]
        data[0, :3, 0, 3, 1] = 0.125
        data[0, :3, 0, 4, 0] += 64
        result = grade(data)
        eq(result["effect"][0, :2], [1, 0.125 / 64])
        eq(result["ci"][0, :2, 0], [0, 0])
        self.assertFalse(result["adopt"])
        self.assertFalse(result["calibration"])
