"""Synthetic protocol checks without launching any registered benchmark jobs."""

import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_head_study as s
    from rtm_repair_memodaydory_head_study import bench


@unittest.skipIf(torch is None, "requires torch")
class Protocol(unittest.TestCase):
    def test_order(self):
        order = list(bench.schedule())
        self.assertEqual(len(set(order)), 30)
        self.assertEqual(len(order), 30)
        self.assertEqual([j for _, _, j in order[::5]], [0, 1, 2, 0, 1, 2])
        self.assertEqual([j for _, _, j in order[3::5]], [3, 4, 3, 4, 3, 4])

    def test_bounds(self):
        ref = np.array([1.0, -2.0, 0.0])
        self.assertEqual(
            s.compare(ref, ref + [0.25, -0.375, 0.126], 0.125)["violations"], 1
        )
        self.assertEqual(s.compare(ref, ref, 0)["violations"], 0)
        with self.assertRaises(ValueError):
            s.compare(ref, ref * np.nan, 1.0)

    def test_cost(self):
        ref = s.summarize(np.arange(1, 10), [10, 13, 21])
        self.assertEqual((ref["sumNS"], ref["medianNS"], ref["extra"]), (45, 5, 11))
        row = s.summarize(np.ones(9, dtype=int), [9, 10, 20])
        self.assertEqual(s.wins(row, ref), [True, True, False])
        with self.assertRaises(ValueError):
            s.summarize(np.arange(1, 10), [10, 13, 12])

    def test_mini_sample(self):
        x = torch.randn(2, 8, 13)
        k = torch.randn(13, 4)
        with (
            patch.object(bench, "inputs", return_value=(x, k)),
            patch.object(bench, "resident", return_value=123),
            patch.object(bench, "peak", side_effect=(120, 231, 120, 231)),
        ):
            a, b = (bench.measure(5, op) for op in ("tap", "unfold"))
        self.assertEqual(a["rss"], [123, 120, 231])
        self.assertEqual(len(b["ns"]), 9)
        self.assertEqual(len(a["output"]), 64)
        self.assertEqual(len(b["output"]), 64)

    def test_replay(self):
        rng = torch.Generator().manual_seed(555)
        args = (
            torch.randn(2, 5, 2, 4, generator=rng),
            torch.randn(2, 5, 3, 2, 4, generator=rng),
            torch.randn(2, 5, 3, 6, 3, generator=rng),
            -torch.rand(2, 5, 6, generator=rng),
            torch.rand(2, 5, 3, 6, generator=rng),
            torch.tensor([4, 4]),
        )
        conv = (torch.randn(2, 8, 11, generator=rng), torch.randn(11, 4, generator=rng))
        data = {
            "ns": np.ones((*s.GRID, 9), dtype=np.int64),
            "rss": np.ones((*s.GRID, 3), dtype=np.int64),
            "output": np.zeros((*s.GRID, 32), dtype=np.uint8),
        }

        def small(t, op):
            return args if op in bench.OPS[:3] else conv

        with patch.object(bench, "inputs", side_effect=small), torch.inference_mode():
            for j, op in enumerate(bench.OPS):
                h = bench.digest(bench.operation(op, small(5, op)))
                data["output"][:, :, j] = np.frombuffer(
                    bytes.fromhex(h), dtype=np.uint8
                )
            data["output"][1, 1, 0, 0] ^= 1
            check = s.check_ops(data)
        self.assertEqual(check["matches"]["64_parallel"], [True, False, True])
        self.assertFalse(any(check["costPass"].values()))
        self.assertTrue(
            all(not item["violations"] for item in check["numeric"].values())
        )
