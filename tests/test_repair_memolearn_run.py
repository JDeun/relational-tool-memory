import io
import unittest
from contextlib import redirect_stdout

import numpy as np
import rtm_repair_memolearn_run as m
import torch
from rtm_repair_memolearn_policy import trace
from test_repair_apimemo_run import Chars
from test_repair_memolearn_tail import Gemma4, Network, Qwen35


class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.rows = np.array(list(np.ndindex(32, 2, 2)))
        self.features = np.random.default_rng(47).normal(size=(32, 3, 2, 7))
        self.runs = np.array(
            [[["(1,)", "11", "21"], ["(2,)", "12", "22"], ["(3,)", "13", "23"]]] * 32
        )

    def test_index(self):
        for k in (0, 1):
            a, b, q = m.observations(self.features, self.rows, k)
            np.testing.assert_array_equal(a[::4], self.features[:, 0, k])
            np.testing.assert_array_equal(b[::4], self.features[:, 1, k])
            np.testing.assert_array_equal(q[::4], self.features[:, 2])
            np.testing.assert_array_equal(q[1::4], self.features[:, 2, ::-1])
        with self.assertRaises(ValueError):
            m.observations(self.features, self.rows[::-1], 0)

    @torch.no_grad()
    def test_train_and_live(self):
        for block in (Qwen35(), Gemma4(3)):
            net = Network(block)
            net.embedding = torch.nn.Embedding(65536, 5)
            t = m.Tail(net, [2, 4])
            tok = Chars()
            with redirect_stdout(io.StringIO()):
                models, raw, error = m.training(
                    t, tok, "cpu", self.runs, self.features, self.rows
                )
                test, e = m.evaluate(
                    t,
                    tok,
                    "cpu",
                    {"rows": self.rows, "runs": self.runs, "testPhi": self.features},
                    models,
                )
            self.assertEqual(test["logits"].shape, (13, 2, 128, 2))
            self.assertEqual(raw["curve"].shape, (3, 80))
            self.assertTrue(np.isfinite(raw["curve"]).all())
            trace({**raw, **test})
            damaged = test["written"].copy()
            damaged[0, 2, 3] += 1
            with self.assertRaises(AssertionError):
                trace({**raw, **test, "written": damaged})
            self.assertEqual(error.size + e.size, 512)
            np.testing.assert_allclose(test["logits"][5], test["live"], atol=1e-5)
            np.testing.assert_array_equal(test["logits"][5], test["logits"][11])
            np.testing.assert_array_equal(test["logits"][0, 0], test["logits"][0, 1])
            self.assertTrue((test["written"] != test["neutral"]).any())
            self.assertFalse(any(p.grad is not None for p in net.parameters()))
            self.assertEqual(raw["parameters"][0], raw["parameters"][1])
