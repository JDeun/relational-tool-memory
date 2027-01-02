import json
import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_opalcreektern as m
import torch


class Routing(unittest.TestCase):
    def test_roundtrip(self):
        z = m.study(range(468366001, 468366002))
        b = json.loads(json.dumps(z, allow_nan=False))
        self.assertEqual(len(b["checks"]), 8)
        self.assertLess(max(b["errors"]), 1.0e-10)
        for i, (at, *_) in enumerate(b["checks"]):
            use = b["trace"][i][at][-1]
            self.assertIn(use, (0, 1))
            self.assertEqual(len(b["trace"][i][0]), 72)
            for t in range(20):
                v = b["trace"][i][t]
                self.assertEqual(v[-1], -1 if t < at else use)
                if not use and t > at:
                    self.assertEqual(sum(map(abs, v[40:58])), 0)

    def test_one_route(self):
        x = torch.ones((1, 2, 10, 2), dtype=torch.float64) / 40.0
        ab = x.new_full((1, 2, 9), 0.3)
        state = x, ab, x.new_tensor([[0.8, 0.2, 0.3]]), x.new_tensor([0.5])
        for pick, other in ((True, "fast"), (False, "long_path")):
            with patch.object(m, other, side_effect=AssertionError("unused branch")):
                got = m.branch(
                    state,
                    torch.arange(1),
                    ab,
                    x.new_ones((1, 3)),
                    x.new_zeros((4, 3)),
                    torch.ones_like(x),
                    pick,
                    "internal",
                )
                self.assertAlmostEqual(got[0].sum().item(), 1.0)
