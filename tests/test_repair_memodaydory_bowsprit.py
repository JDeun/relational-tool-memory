"""Isolated BOWSPRIT checks with explicit small inputs."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_bowsprit as b


@unittest.skipIf(torch is None, "torch")
class Bowsprit(unittest.TestCase):
    def test_two_sources(self):
        self.assertEqual(b.responses(-1, 1, 0), [-1, 1])
        self.assertEqual(b.responses(-1, 1, 1), [1, -1])
        self.assertEqual(b.responses(-1, 1, 2), [-1, -1])
        self.assertEqual(b.responses(-1, 1, 3), [1, 1])
        v = torch.tensor(
            [[1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, 1.0]], dtype=b.DTYPE
        )
        self.assertEqual(b.joint_truth(v).argmax(1).tolist(), [1, 2, 3, 0])

    def test_invalid_measure(self):
        p = torch.tensor(
            [[0.2, 0.5, -0.1, 0.4], [0.25, 0.25, 0.25, 0.25]], dtype=b.DTYPE
        )
        y = torch.tensor([[1.0, 1.0], [-1.0, 1.0]], dtype=b.DTYPE)
        out = b.diagnostic(p, y)
        self.assertEqual(out["invalidRows"], 1)
        self.assertAlmostEqual(out["negativeMass"], 0.1)
        with self.assertRaises(ArithmeticError):
            b.diagnostic(p + 1, y)

    def test_write(self):
        x = torch.eye(8, dtype=b.DTYPE)[None].repeat(2, 1, 1)
        p = x.new_tensor([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
        r = torch.tensor([[0, 1], [1, 0]])
        h = b.pair_write(x, p, r)
        self.assertEqual(h[:, 0, -1, 7].tolist(), [1.0, 0.0])
        self.assertEqual(h[:, 1, -1, 7].tolist(), [-1.0, 0.0])
        self.assertTrue(b.identical(h[:, 0, :7], h[:, 1, :7]))
        self.assertTrue(b.identical(h[1, 0], h[1, 1]))
        self.assertTrue(b.identical(b.unit_write(x, p, r[:, 0]), h[:, 0]))
        self.assertTrue(b.identical(x[0], torch.eye(8, dtype=b.DTYPE)))
        with self.assertRaises(ValueError):
            b.unit_write(x, p, r)

    def test_no_reuse(self):
        a, b1 = b.history(0, 0), b.history(1, 1)
        events = ((a, b1), (b1, a))
        index = torch.tensor([1, 0, 0, 1])
        old = b.roles(events, index)
        new = b.roles(b.revise(events), index)
        self.assertEqual(
            (old != new).tolist(),
            [[False, False], [True, False], [True, False], [False, False]],
        )
        self.assertTrue(b.identical(old, b.roles(events, index)))

    def test_cluster_contrast(self):
        # Eight groups with a pair of expressions each.
        y = torch.ones(16, 2)
        a = y > 0
        c = a.clone()
        c[:2] = False
        flags = torch.zeros(16, dtype=torch.long)
        out = b.compare(a, c, y, flags, flags)
        self.assertEqual(out["net"], 4)
        self.assertEqual(out["minSituation"], 0)
        self.assertEqual(out["minTool"], 0)
        self.assertEqual(out["fixedLost"], [4, 0])
