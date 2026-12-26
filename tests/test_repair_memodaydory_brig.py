import unittest

import rtm_repair_memodaydory_brig as b
import torch


class BrigTest(unittest.TestCase):
    def test_antisymmetry(self):
        x = b.k.GRID.new_tensor(
            [[0, 0, 1, 0, 3, 4], [1, 0, 1, 1, 4, 1], [1, 0, 2, 3, 0, 2]]
        )
        theta = {
            m: torch.arange(6 if m == "linear" else 86, dtype=b.g.DT).cos() * 0.1
            for m in b.y.MODES
        }
        model = b.g.network(907)
        out = b.predict(model, x, theta)
        b.audit(out, b.predict(model, b.y.mirror(x), theta))
        self.assertTrue(all(float(v[1]) == 0 for v in out.values()))

    def test_reversal(self):
        w = b.k.GRID.new_tensor([0.25, 0.5])
        with self.assertRaises(ArithmeticError):
            b.audit({"matrix": w}, {"matrix": w})

    def test_differences(self):
        x = b.k.GRID
        cases = b.a.targets(x, 101)
        plan = b.a.plan(x, "F", 1)
        stats = b.paired({"matrix": plan, "plain_matrix": plan}, cases, x, "F")
        self.assertEqual(stats["wins"] + stats["losses"], 0)
        self.assertEqual(stats["minExcludingOne"], 0)
        self.assertEqual(sum(v[0] for v in stats["bySigma"]), 48)
