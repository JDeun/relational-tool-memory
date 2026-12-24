"""Exercise actual in-memory reads and transaction rollback on synthetic data."""

import unittest

import numpy as np
from rtm_repair_memodayprobepriority_measure import measure, ordered
from rtm_repair_memodaytwincache_measure import probe


class PriorityMeasure(unittest.TestCase):
    def setUp(self):
        self.priority = np.stack([np.arange(16), -np.arange(16)]).astype(float)
        rng = np.random.default_rng(310)
        self.bank = {
            "route": np.arange(64).reshape(32, 2),
            "order": np.stack([rng.permutation(32) for _ in range(2)]),
            "old": rng.choice([-1, 1], (2, 32)),
            "truth": rng.choice([-1, 1], (2, 2, 32)),
            "cache": rng.choice([-1, 1], (2, 2, 2, 2, 32)),
        }

    def test_ties_and_copy(self):
        order = [16, 31, 0, 15, 17, 1]
        self.assertIsNot(ordered(order, self.priority, 0), order)
        self.assertEqual(ordered(order, self.priority, 1), [31, 15, 17, 1, 16, 0])
        self.assertEqual(ordered(order, self.priority, 2), [16, 0, 17, 1, 31, 15])
        self.assertEqual(order, [16, 31, 0, 15, 17, 1])

    def test_sqlite_dp_replay(self):
        bank = self.bank
        raw = measure(bank, self.priority)
        rng = np.random.default_rng(961302)
        self.assertEqual(raw["ns"].shape, (2, 2, 2, 4, 3, 2))
        self.assertTrue((raw["pages"] > 0).all())
        self.assertTrue((raw["ns"] > 0).all())
        for i, shared, twin, phase in np.ndindex(2, 2, 2, 4):
            prefix = (i, shared, twin, phase)
            np.testing.assert_array_equal(raw["schedule"][prefix], rng.permutation(3))
            table = (
                bank["cache"][i, shared, twin]
                if phase % 2
                else np.tile(bank["truth"][i, twin], (2, 1))
            )
            for arm in range(3):
                idx = (*prefix, arm)
                order = bank["order"][i]
                if arm:
                    order = order[
                        np.argsort(-self.priority[arm - 1, order % 16], kind="stable")
                    ]
                log, prob = probe(
                    lambda replica, site, t=table: int(t[replica, site]),
                    bank["old"][i],
                    order.tolist(),
                    "dp",
                )
                for name, seq in zip(
                    ("site", "copy", "reply"), zip(*log, strict=True), strict=True
                ):
                    np.testing.assert_array_equal(raw[name][idx], seq)
                np.testing.assert_array_equal(raw["prob"][idx], prob)

    def test_invalid_priority(self):
        for p in (
            self.priority[:1],
            self.priority.astype(np.float32),
            np.full((2, 16), np.nan),
        ):
            with self.assertRaises(ValueError):
                measure(self.bank, p)


if __name__ == "__main__":
    unittest.main()
