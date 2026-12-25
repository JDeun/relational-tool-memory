"""Fixed synthetic cases for the two non-overlapping layer-42 write supports."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_crossing_policy import MODES, plan


@unittest.skipIf(torch is None, "requires torch")
class Policy(unittest.TestCase):
    def setUp(self):
        self.h = torch.tensor(
            [
                [0.1, 1.0],
                [-0.1, 1.0],
                [0.25, 0.05],
                [-0.1, 1.0],
                [0.1, 0.9],
                [0.1, 1.0],
                [-0.02, 1.0],
                [-0.02, 1.0],
            ],
            dtype=torch.float64,
        )
        self.theta = self.h.new_tensor([1.0, 0.0, 0.0])
        self.w = self.h.new_zeros(6)
        self.probe = torch.arange(8, dtype=torch.float64)
        self.shared = torch.tensor([False, True, False, True])

    def call(self, mode):
        return plan(self.h, self.probe, self.shared, self.w, self.theta, mode)

    def test_rule_only_on_uncertain_rows(self):
        self.w[-1] = 0.249999
        rows = [self.call(m) for m in MODES]
        expected = rows[0][1]
        self.assertTrue(expected[0].any() and expected[3].any())
        self.assertFalse(expected[2].any())
        self.assertGreater(float(expected[3, 0]), 0.0)
        self.assertTrue(torch.equal(expected[0], -expected[1]))
        for g, a, b, s in rows[:-1]:
            self.assertFalse(g.any() or b.any() or s.any())
            torch.testing.assert_close(a, expected, atol=0, rtol=0)
        self.assertFalse(rows[-1][1].any())

    def test_equality_at_cut_and_balanced_contrast(self):
        self.w[-1] = 0.25
        g, d, _, _ = self.call("learned")
        self.assertTrue((g == 0.25).all())
        self.assertTrue(torch.equal(d[0], -d[1]))
        self.assertGreater(float(d[0, 0]), 0)
        self.assertFalse(d[2:4].any() or d[:, 1].any() or d[6:].any())
        self.assertTrue(torch.equal(-d, self.call("reverse")[1]))
        self.assertTrue(torch.equal(d, self.call("bypass")[2]))
        for m in ("plain", "bypass", "direct", "off"):
            self.assertFalse(self.call(m)[1].any())
        self.assertEqual(self.call("direct")[3][:2].tolist(), [0.1, -0.1])
        self.w[-1] = -3
        g, d, _, _ = self.call("learned")
        self.assertTrue((g == -1.0).all())
        self.assertFalse(d[:2].any())
        self.assertTrue(torch.equal(d[4], d[5]))
        self.assertGreater(float(d[4, 0]), 0.0)
        self.assertFalse(self.call("zero")[0].any())

    def test_swap(self):
        for r in (0.0, 0.5, -0.5):
            self.w[-1] = r
            swap = torch.arange(8) ^ 1
            for mode in MODES:
                a = self.call(mode)
                b = plan(
                    self.h[swap],
                    self.probe[swap],
                    self.shared,
                    self.w,
                    self.theta,
                    mode,
                )
                for i in range(4):
                    torch.testing.assert_close(
                        a[i] if not i else a[i][swap], b[i], atol=0, rtol=0
                    )

    def test_bad_modes_shapes_and_coefficients(self):
        with self.assertRaises(ValueError):
            self.call("reused")
        self.w[0] = float("nan")
        with self.assertRaises(ValueError):
            self.call("zero")
        self.w.zero_()
        self.shared = self.shared.int()
        with self.assertRaises(ValueError):
            self.call("off")
