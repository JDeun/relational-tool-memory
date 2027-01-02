import json
import unittest

import rtm_repair_memodaydory_hazelwoodpetrel as m
import torch


class Transfer(unittest.TestCase):
    def test_conservation(self):
        x = torch.arange(40, dtype=torch.double).reshape(1, 2, 10, 2)
        h = (x - 20.0) / 20.0
        x = x / x.sum()
        score = h.flip(-1)
        for r in [0.0, 0.02, 0.3, 0.5, 0.99, 1.0]:
            d = m.redistribute(x, h, score, "live", x.new_tensor([r]))
            self.assertLess(abs(float((x * d).sum())), 1.0e-12)
            self.assertGreaterEqual(d.min(), -0.9 * r - 1.0e-12)
            self.assertLessEqual(d.max(), 0.9 * (1 - r) + 1.0e-12)
            self.assertEqual(d.flatten()[0], 0.0)
        no = m.redistribute(x, h, score, "none", x.new_tensor([0.3]))
        self.assertEqual(float(no.abs().max()), 0.0)

    def test_training(self):
        z = m.study(range(466566001, 466566002))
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
