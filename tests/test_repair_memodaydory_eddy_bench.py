"""Toy inputs distinct from the scheduled benchmark and the rational grid."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_eddy_bench as bench
    import rtm_repair_memodaydory_eddy_grade as grade


@unittest.skipIf(torch is None, "requires torch")
class Transport(unittest.TestCase):
    def test_transport(self):
        for t in (0, 1, 3):
            args = bench.inputs(415, n=5, t=t, d=7, f=3)
            reference = grade.replay(args, 415)
            frozen = bench.digest(args)
            for fn in bench.OPS.values():
                value = fn(*args)
                torch.testing.assert_close(
                    value.double(), reference, rtol=1e-5, atol=1e-6
                )
                self.assertEqual(bench.digest(args), frozen)

    def test_zero_delta(self):
        args = bench.inputs(810, n=7, t=2, d=5, f=2)
        args[2].zero_()
        for fn in bench.OPS.values():
            self.assertFalse(fn(*args).any())

    def test_order(self):
        runs = list(bench.schedule())
        self.assertEqual(len(set(runs)), 9)
        for pos in range(3):
            self.assertEqual({method for _, method in runs[pos::3]}, set(bench.METHODS))

    def test_quantile(self):
        args = bench.inputs(811, n=4, t=2, d=3, f=6)
        y = bench.forward(*args)
        record = {
            "timingsNs": list(range(11, 0, -1)),
            "bits": bench.bits(y, args[-1]),
            "outputDigest": bench.digest([y]),
            "peak": 12,
            "peakBefore": 11,
            "residentStart": 10,
            "threads": 1,
        }
        result = grade.case(record, y, y.double(), args[-1])
        self.assertEqual(
            (result["p95Ns"], result["medianNs"], result["extra"], result["growth"]),
            (11, 6, 2, 1),
        )
        record["bits"] = ""
        with self.assertRaises(ValueError):
            grade.case(record, y, y.double(), args[-1])
