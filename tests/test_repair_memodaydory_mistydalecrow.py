import json
import unittest

import rtm_repair_memodaydory_mistydalecrow as m
import torch


class Reliability(unittest.TestCase):
    def test_threshold(self):
        p = torch.tensor([[0.499, 0.501], [0.5, 0.5], [0.501, 0.499]])
        self.assertEqual(m.accept(p).tolist(), [True, False, False])

    def test_replay(self):
        report = json.loads(
            json.dumps(
                m.study(range(466766001, 466766002)), sort_keys=True, allow_nan=False
            )
        )
        v = report["predictions"]
        self.assertLess(max(report["errors"]), 1.0e-10)
        for i, w in enumerate(report["initial"][0]):
            key = "base" if w[0] < 0.5 else "noverify"
            self.assertEqual(report["gate"]["use"][i], w[0] < 0.5)
            for p, q in zip(v["gate"][i], v[key][i], strict=True):
                self.assertLess(
                    max(abs(x - y) for x, y in zip(p, q, strict=True)), 1.0e-10
                )
