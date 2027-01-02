import unittest

import rtm_repair_memodaydory_tantalum as ta
import torch


class Tantalum(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = ta.encode(1734491)
        cls.x = torch.eye(7, dtype=ta.DT)

    def test_groups(self):
        delta = ta.writes(self.x, torch.ones(51, dtype=ta.DT))
        self.assertEqual(delta.shape, (7, 4, 6))
        self.assertEqual(delta.sum().item(), 42)
        self.assertTrue(torch.equal(delta[:, :, 0], ta.MASK.T))

    def test_grad(self):
        for key in ta.DIMS:
            v = ta.initialize(1734491, key).requires_grad_()
            out = ta.predict(self.frames, key, self.x, v)
            self.assertEqual(out.shape, (7, 4))
            grad = torch.autograd.grad(out.sum(), v)[0]
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad[:7].abs().max(), 0)

    def test_no_write(self):
        for key in ("site0", "site2", "site4"):
            v = ta.initialize(1734491, key)
            z = ta.predict(self.frames, key, self.x * 0, v)
            torch.testing.assert_close(z, ta.head(self.frames["base"], v).expand_as(z))

    def test_exact(self):
        v = ta.initialize(1734491, "site4")
        torch.testing.assert_close(
            ta.predict(self.frames, "site4", self.x, v),
            ta.predict(self.frames, "site4", self.x, v, "direct"),
            rtol=0,
            atol=1e-10,
        )

    def test_shape(self):
        with self.assertRaises(ValueError):
            ta.writes(self.x[:, :3], torch.ones(51, dtype=ta.DT))
