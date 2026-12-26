"""GASKET measurement checks on constructed times only."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_gasket as g


@unittest.skipIf(torch is None, "torch")
class Schedule(unittest.TestCase):
    def test_crossover(self):
        plan = list(g.order())
        self.assertEqual(len(set(plan)), 12)
        self.assertEqual([k for r, k in plan if r == 2], list(g.MODES[::-1]))
        self.assertEqual(plan[8], (3, "shared"))

    def test_tail_and_tie(self):
        ns = list(range(1, 25))
        sample = {"batchNs": ns, "totalNs": 330, "startPeak": 100, "peak": 125}
        got = g.stats(sample)
        self.assertEqual(got["extra"], 25)
        self.assertEqual(got["medianMs"], 12.5 / 1e6)
        self.assertEqual(got["p95Ms"], 23 / 1e6)
        rows = [dict(sample, mode=m, repeat=r) for r, m in g.order()]
        self.assertFalse(g.compare(rows)["comparisons"]["shared"]["strict"])
        with self.assertRaises(ValueError):
            g.stats(dict(sample, totalNs=299))

    def test_hash(self):
        a = torch.arange(8).reshape(4, 2)
        self.assertEqual(g.digest([a.T]), g.digest([a.T.contiguous()]))
        self.assertNotEqual(g.digest([a]), g.digest([a.T]))
        with self.assertRaises(ValueError):
            g.check({"runs": []})
