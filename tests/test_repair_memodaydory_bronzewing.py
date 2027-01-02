import unittest

import rtm_repair_memodaydory_bronzewing as r
import torch


class Check(unittest.TestCase):
    def test_interval(self):
        draws = torch.tensor([[0, 0], [0, 1], [1, 1]])
        row = r.interval([-2, 4], draws)
        self.assertEqual(row["mean"], 1)
        self.assertAlmostEqual(row["low"], -1.85)
        self.assertAlmostEqual(row["high"], 3.85)
        self.assertEqual(row["positive"], 1)

    def test_decompose(self):
        data = {
            k: {"contrast": {"all": {"before": v}}}
            for k, v in zip(("raw", "sum", "write"), (18, 19, 12), strict=True)
        }
        self.assertEqual(
            r.shifts(data, "before"),
            {"first_and_policy": 1, "last_readout": -7, "both": -6},
        )

    def test_new(self):
        def seeds(pool):
            return {
                s + t
                for s in pool
                for t in (
                    0,
                    10000,
                    320000,
                    320100,
                    330000,
                    340000,
                    420000,
                    420100,
                    430000,
                    440000,
                )
            }

        self.assertTrue(seeds(r.SEEDS).isdisjoint(seeds(r.f.SEEDS)))
        self.assertEqual(len(seeds(r.SEEDS)), 24 * 10)
