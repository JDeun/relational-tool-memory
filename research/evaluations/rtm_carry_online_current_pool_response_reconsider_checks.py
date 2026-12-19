"""R2950. Symmetry, boundary decisions, initialization and training split."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_response_reconsider as study
import torch


class Reconsider(unittest.TestCase):
    def test_bounds(self):
        a = torch.linspace(0, 1, 101, dtype=torch.float64)[:, None]
        u = torch.linspace(-1, 1, 201, dtype=torch.float64)
        for kind in study.VARIANTS[1:]:
            d = study.width(a, u, kind)
            v = a + d
            self.assertGreaterEqual(v.min(), -1e-14)
            self.assertLessEqual(v.max(), 1 + 1e-14)
            torch.testing.assert_close(d, -study.width(1 - a, -u, kind))
            self.assertTrue((v.diff(dim=1) >= -1e-14).all())
        end = study.width(a, u, "endpoints")
        torch.testing.assert_close(end[1:-1], study.width(a, u, "bounded")[1:-1])
        torch.testing.assert_close(end[[0, -1]], study.width(a, u, "all")[[0, -1]])
        self.assertEqual(end[0, -1], 1)
        self.assertEqual(end[-1, 0], -1)

    def test_center(self):
        a = torch.tensor([0.0, 0.25, 1.0], dtype=torch.float64)
        for kind, reference in (
            ("all", [0.5] * 3),
            ("endpoints", [0.5, 0.1875, 0.5]),
            ("bounded", [0.0, 0.1875, 0.0]),
        ):
            u = torch.zeros_like(a, requires_grad=True)
            y = study.width(a, u, kind)
            self.assertEqual(y.abs().max(), 0.0)
            y.sum().backward()
            np.testing.assert_array_equal(u.grad.numpy(), reference)

    def test_exclusion(self):
        g = np.random.default_rng(2950)
        rows = []
        for _ in range(4):
            x, z, target, a, d = (
                g.normal(size=(256, 1, 9, *shape))
                for shape in ((2, 20), (6, 4), (2,), (2,), (2,))
            )
            rows.append((((x, z, None, target), None), np.clip(a, 0, 1), d))
        for kind in study.VARIANTS[2:]:
            w, _ = study.train([None, *rows], 0, kind)
            other, _ = study.train([*rows, None], 4, kind)
            np.testing.assert_array_equal(w, other)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
