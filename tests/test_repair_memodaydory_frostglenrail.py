import json
import unittest

import rtm_repair_memodaydory_frostglenrail as m
import torch


class Coupling(unittest.TestCase):
    def test_basis(self):
        values = torch.tensor([0.0, 1.0, 0.5, 0.03, 0.8], dtype=torch.double)
        other = values.flip(0)
        q = m.joint(values, other)
        for t in (-1.0, 0.0, 1.0):
            d = m.radius(values, other, torch.full((5, 1, 1, 1), t)).flatten()
            v = q + d[:, None] * q.new_tensor([1.0, -1.0, -1.0, 1.0])
            self.assertGreaterEqual(float((v - 0.1 * q).min()), -1.0e-14)
            torch.testing.assert_close(v[:, 0] + v[:, 1], values)
            torch.testing.assert_close(v[:, 1] + v[:, 3], other)
            self.assertAlmostEqual(float(v[2, 0] + v[2, 3]), 0.5 + 0.45 * t)
            self.assertTrue(torch.equal(v[[0, 1, 3, 4]], q[[0, 1, 3, 4]]))

    def test_training(self):
        z = m.study(range(466366001, 466366002))
        z = json.loads(json.dumps(z, sort_keys=True, allow_nan=False))
        self.assertLess(max(z["errors"]), 1.0e-10)
        self.assertEqual(len(z["trace"][0][0]), 143)
        self.assertEqual(len(z["gold"]), 8)
        for i, call in enumerate(z["checks"]):
            at = call[0]
            for t, row in enumerate(z["trace"][i]):
                if t != at + 1:
                    self.assertEqual(max(map(abs, row[102:142])), 0.0)
            for k in ("base", "none", "flip", "even", "score", "tag"):
                for t in range(at + 2):
                    test = z["predictions"]
                    self.assertLess(
                        max(
                            abs(a - b)
                            for a, b in zip(
                                test["live"][i][t], test[k][i][t], strict=True
                            )
                        ),
                        1.0e-10,
                    )
