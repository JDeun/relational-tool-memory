"""Handwritten THIMBLE checks without registered seeds or timings."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_thimble as th
    from rtm_repair_memodaydory_model import Dory
    from rtm_repair_memodaydory_wake import fixture


@unittest.skipIf(torch is None, "requires torch")
class Thimble(unittest.TestCase):
    def test_all_scores_and_states(self):
        cfg, weights, _ = fixture(231, rows=1, length=1)
        net = Dory(cfg, weights)
        head = torch.arange(-5, 12, dtype=torch.float64) / 11
        batch = (
            torch.arange(-32, 32, dtype=torch.float64).reshape(2, 4, 8) / 15,
            torch.tensor([[0.25, -0.5], [1.75, 0]], dtype=torch.float64),
            torch.tensor([[1, 1, -1, 1], [-1, 1, -1, -1]], dtype=torch.float64),
        )
        saved = [t.clone() for t in batch]
        refs = th.references(net, head, batch)
        outputs = {}
        for mode in th.MODES:
            out = torch.empty((4, 2), dtype=torch.float64)
            sizes, _, _ = th._replay(net, head, batch, mode, out, refs)
            outputs[mode] = out
            width = 9 if mode in th.HIDDEN else 1
            copies = 2 if mode in th.PACKED else int(mode in th.HIDDEN)
            first = (8 + width + copies * (3 * 48 + 4 * 3 * 2)) * 16
            final = (4 + 2 * width) * 16
            self.assertEqual(sizes, (first, final, max(first, final)))
            for x, y in zip(batch, saved, strict=True):
                self.assertTrue(torch.equal(x, y))
        for lhs, rhs in th.PAIRS:
            torch.testing.assert_close(outputs[lhs], outputs[rhs], rtol=0, atol=1e-9)
        self.assertFalse(torch.equal(outputs["plus"], outputs["packed"]))

    def test_fixed_head_intercept(self):
        head = torch.zeros(17, dtype=torch.float64)
        head[0] = 3.0
        head[1:5] = 1.0
        head[5:9] = -2.0
        batch = (
            None,
            torch.zeros((1, 2), dtype=torch.float64),
            torch.ones((1, 4), dtype=torch.float64),
        )
        for mode in ("raw", "rawFold"):
            out = torch.empty((4, 1), dtype=torch.float64)
            th.series(None, head, batch, mode, out)
            self.assertEqual(out[:, 0].tolist(), [1.0, 2.0, 1.0, 2.0])

    def test_order_comparison_and_corruption(self):
        self.assertEqual(len(set(th.order())), 24)
        self.assertEqual(
            [m for _, m in list(th.order())[::8]], ["plus", "joint", "rawFold"]
        )
        rows = {m: {"rows": [dict.fromkeys(th.base.METRICS, 2)] * 3} for m in th.MODES}
        rows["folded"]["rows"] = [dict.fromkeys(th.base.METRICS, 1) for _ in range(3)]
        rows["folded"]["rows"][1]["extra"] = 2
        outputs = {m: torch.zeros(1) for m in th.MODES}
        result = th.comparisons(rows, outputs)["foldedVsJoint"]
        self.assertTrue(result["timePass"])
        self.assertFalse(result["pass"])
        for bad in (1e-12, float("nan")):
            outputs["packed"].fill_(bad)
            with self.assertRaises(ArithmeticError):
                th.comparisons(rows, outputs)
        with self.assertRaises(ValueError):
            th.check({"rows": []})
