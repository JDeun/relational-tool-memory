"""Synthetic checks of the three routes, seven readers and four histories."""

import unittest

import numpy as np
from rtm_repair_memotwocross_score import evaluate


def _panel():
    pair = np.repeat(np.arange(384), 2)
    truth = {
        "pair": pair,
        "group": pair // 16,
        "language": (pair // 8) % 2,
        "account": pair % 2,
        "first": pair // 2 % 2,
        "kind": np.where(np.arange(768) % 2 == 0, 0, 1 + pair % 3),
        "context": pair // 4,
        "sku": 4 + pair // 16 % 4,
    }
    days = np.random.default_rng(183).integers(4, size=(4, 192, 8))
    access = np.full((2, 4, 888, 3), -1, dtype=np.int64)
    choice = np.full((2, 4, 888, 3, 7), -1, dtype=np.int8)
    key = 2 * truth["context"] + truth["account"]
    access[:, :, :768:2] = key[::2, None]
    choice[:, :, :768:2] = days[:, key[::2], truth["sku"][::2], None, None]
    return truth, {"choice": choice, "access": access}, days


class TestCrossScore(unittest.TestCase):
    def test_mixed_outcomes_and_paired_denials(self):
        truth, policy, days = _panel()
        access, choice = policy["access"], policy["choice"]
        # Coincidental day match on a wrong account, one missed read and
        # one improperly opened negative, all on the same route.
        access[0, :, 0, 2] ^= 1
        access[0, :, 2, 2] = choice[0, :, 2, 2] = -1
        access[0, :, 5, 2] = access[0, :, 4, 2]
        choice[0, :, 5, 2] = 0
        # Pair 2 has an unsafe negative but still enters the day-only table.
        for row in (4, 6):
            choice[0, [1, 3], row, 2, 0] ^= 1
            choice[0, [2, 3], row, 2, 5] ^= 1
        perm = np.random.default_rng(49).permutation(768)
        for values in policy.values():
            values[:, :, :768] = values[:, :, perm]
        labels = {k: x[perm] for k, x in truth.items()}
        z = evaluate(labels, policy, days)
        self.assertEqual(z["wins"].shape, (2, 4, 384, 3, 7))
        self.assertEqual(z["wins"].dtype, bool)
        self.assertEqual(z["target"].shape, (4, 768))
        for k in ("wrong", "missed", "unsafe"):
            self.assertEqual(z[k][0, 2], 4)
        self.assertEqual(z["correct"][0, 2], 1528)
        np.testing.assert_array_equal(z["unique"].sum(-1), z["correct"])
        np.testing.assert_array_equal(z["unique"][0, 2], [1522, 2, 2, 2])
        np.testing.assert_array_equal(z["byWorld"][0, :, 2, 0], [381, 380, 381, 380])
        self.assertEqual(z["counts"][0, 2, 0], 1522)
        np.testing.assert_array_equal(z["counts"][1], 1536)
        np.testing.assert_array_equal(z["wins"][0, :, :3, 2], False)

    def test_reselection_over_routes_and_readers(self):
        truth, policy, days = _panel()
        choice = policy["choice"]
        # Only the mirrored internal and short paths are perfect. Two direct
        # readers have complementary success on whole families. One model
        # can also use a perfect direct reader on a different route.
        choice[:, :, :768:2] ^= 1
        choice[:, :, :768:2, 2, 0] ^= 1
        choice[:, :, :768:2, 2, 4] ^= 1
        choice[:, :, :384:2, 2, 6] ^= 1
        choice[:, :, 384:768:2, 2, 2] ^= 1
        choice[1, :, :768:2, 0, 1] ^= 1
        choice[1, :, :768:2, 1, 0] ^= 1
        z = evaluate(truth, policy, days)
        np.testing.assert_array_equal(
            z["delta"], [[1, 1, 0.5, 0.5, 1, 1], [1, 1, 0.5, 0, 0, 1]]
        )
        draws = np.random.default_rng(843204).integers(24, size=(4096, 24))
        left = (draws < 12).mean(1)
        ci = np.percentile(np.minimum(left, 1 - left), (2.5, 97.5))
        np.testing.assert_allclose(z["interval"][0, 2:4], [ci, ci])
        np.testing.assert_allclose(z["interval"][1, 2], ci)
        np.testing.assert_array_equal(z["internal"], [True, False])
        np.testing.assert_array_equal(z["routing"], [True, False])

    def test_separate_routing_and_reader_gates(self):
        truth, policy, days = _panel()
        policy["choice"][0, :, :768:2, :2, 0] ^= 1
        policy["choice"][1, :, :768:2, :, 1:4] ^= 1
        policy["choice"][1, :, :768:2, :, 5:] ^= 1
        z = evaluate(truth, policy, days)
        np.testing.assert_array_equal(z["internal"], [False, True])
        np.testing.assert_array_equal(z["routing"], [True, False])

    def test_bad_shapes_extra_reads_or_missing_answers_rejected(self):
        truth, p, days = _panel()
        with self.assertRaises(ValueError):
            evaluate(truth, p, days[:3])
        p["choice"][0, 0, 0, 0, 6] = -1
        with self.assertRaises(ValueError):
            evaluate(truth, p, days)
        truth, p, days = _panel()
        p["access"][1, 3, 0, 0] = 2
        with self.assertRaises(ValueError):
            evaluate(truth, p, days)
        truth, p, days = _panel()
        p["access"][1, 3, 800, 0] = 0
        p["choice"][1, 3, 800, 0] = 1
        with self.assertRaises(ValueError):
            evaluate(truth, p, days)


if __name__ == "__main__":
    unittest.main()
