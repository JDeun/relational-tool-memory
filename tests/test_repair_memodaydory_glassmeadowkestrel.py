import json
import unittest

import rtm_repair_memodaydory_glassmeadowkestrel as m
import torch


class Verification(unittest.TestCase):
    def test_roundtrip(self):
        z = m.study(range(468166001, 468166002))
        b = json.loads(json.dumps(z, allow_nan=False))
        self.assertLess(max(b["errors"]), 1.0e-10)
        self.assertEqual(len(b["trace"][0][0]), 70)
        self.assertEqual(len(b["checks"]), 8)
        self.assertIn("repair", b["predictions"])
        self.assertTrue(all(len(v) == 20 for v in b["gold"]))
        for i, (t, *_) in enumerate(b["checks"]):
            self.assertTrue(0.0 < b["trace"][i][t][67] < 1.0)
            self.assertTrue(
                all(
                    sum(map(abs, x[62:])) == 0
                    for j, x in enumerate(b["trace"][i])
                    if t != j
                )
            )

    def test_identical(self):
        q = torch.tensor([[0.1, 0.2, 0.3, 0.4]], dtype=torch.float64)
        f = m.cues(q[:, 1], q, q, q, q)
        self.assertEqual(f[0, 2], -1.0)
        self.assertEqual(f[0, 4], 0.0)
        self.assertEqual(m.gate(f, m.env.init(5), "threshold")[0], 1.0)
