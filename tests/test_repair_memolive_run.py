import io
import unittest
from contextlib import redirect_stdout

import numpy as np
import rtm_repair_memolive_run as m
import torch
from rtm_repair_memolearn_run import materialize
from test_repair_apimemo_run import Chars
from test_repair_memolearn_tail import Gemma4, Network
from test_repair_memolive_layer import weights


class Read(unittest.TestCase):
    def setUp(self):
        self.data = {
            "rows": np.array(list(np.ndindex(32, 2, 2))),
            "runs": np.array(
                [[["(5,)", "6", "-4"], ["(8,)", "9", "-7"], ["(10,)", "11", "-10"]]]
                * 32
            ),
            "general": ["hello"] * 24,
            "assigned": np.zeros((24, 3), int),
        }

    def test_choice(self):
        for w in range(2):
            for r in range(2):
                calls = self.data["runs"][0]
                good, wrong, off, restored = m.stages(calls, w, r)
                self.assertEqual(good, restored)
                self.assertEqual(good.past, ("(5,)", calls[0, 1 + w]))
                self.assertEqual(good.query[1], calls[2, 1 + r])
                self.assertEqual(wrong.past[1], calls[0, 2 - w])
                self.assertIsNone(off.past)
                self.assertEqual(off.probe, good.probe)
        self.assertEqual(
            m.tokens(Chars(), self.data),
            materialize(Chars(), self.data["runs"], self.data["rows"])[0],
        )

    def test_complete(self):
        net = Network(Gemma4(3)).eval()
        net.keep = 1
        net.embedding = torch.nn.Embedding(65536, 5)
        layer = m.Live(weights(), "cpu")
        with redirect_stdout(io.StringIO()):
            result = m.capture(net, Chars(), layer, self.data, "cpu", [2, 4])
        normal = m.ordinary(net, Chars(), layer, self.data, "cpu")
        np.testing.assert_array_equal(result["logits"][0], result["logits"][3])
        self.assertTrue((result["forwards"] == 32).all())
        self.assertFalse(normal["ordinaryError"][:, 0].any())
        self.assertTrue((normal["ordinaryNorm"][:, 1] > 0).all())
        self.assertFalse(net._forward_pre_hooks)
