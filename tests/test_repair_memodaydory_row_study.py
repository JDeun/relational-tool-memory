"""Protocol and precision checks on scaled-down synthetic inputs only."""

import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_row_study as s
    from rtm_repair_memodaydory_row_study import bench


@unittest.skipIf(torch is None, "requires torch")
class RowProtocol(unittest.TestCase):
    def test_schedule(self):
        order = list(bench.schedule())
        self.assertEqual(len(order), 18)
        self.assertEqual(len(set(order)), 18)
        for start in (0, 9):
            for i in range(3):
                self.assertEqual(
                    [j for _, _, j in order[start + i : start + 9 : 3]],
                    [(i + r) % 3 for r in range(3)],
                )
        self.assertEqual(s.expected()["ops"], ["base", "shared", "packed"])
        self.assertEqual(s.expected()["toySeeds"], list(s.SEEDS))

    def test_results(self):
        args = bench.inputs(7, b=5, h=3, n=9, d=4, f=3, m=3)
        orig = [x.clone() for x in args[:-1]]
        a, b, c = [bench.operation(op, *args) for op in bench.OPS]
        self.assertEqual(a.shape, (5, 7, 9, 3))
        torch.testing.assert_close(b, a, rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(c, b, rtol=0, atol=0)
        for x, y in zip(orig, args[:-1], strict=True):
            self.assertTrue(torch.equal(x, y))

    def test_audit(self):
        args = bench.inputs(8, b=4, h=2, n=6, d=3, f=2, m=3)
        ns = np.broadcast_to(
            np.array([20, 16, 16])[None, None, :, None], (*s.GRID, 9)
        ).copy()
        rss = np.broadcast_to(
            np.array([[12, 13, 19], [12, 13, 17], [12, 13, 15]]), (*s.GRID, 3)
        ).copy()
        output = np.zeros((*s.GRID, 32), dtype=np.uint8)
        with torch.inference_mode(), patch.object(bench, "inputs", return_value=args):
            for j, op in enumerate(bench.OPS):
                d = bench.digest(bench.operation(op, *args))
                output[:, :, j] = np.frombuffer(bytes.fromhex(d), dtype=np.uint8)
            output[0, 1, 0, 2] ^= 1
            r = s.check_ops({"ns": ns, "rss": rss, "output": output})
        self.assertEqual(r["matches"]["48_base"], [True, False, True])
        self.assertEqual(
            r["costPass"], {"shared": True, "packed": True, "packedVsShared": False}
        )

    def test_routes(self):
        saved = s.toy.READERS
        with patch.object(s, "SEEDS", (7514,)):
            trial = s.sweep()
            checked = s.check_toy({**trial, "rss": None, "ns": None, "output": None})
        self.assertTrue(all(checked["matches"].values()))
        self.assertFalse(any(c["violations"] for c in checked["numeric"].values()))
        self.assertIs(saved, s.toy.READERS)
