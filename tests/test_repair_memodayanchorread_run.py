import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memodayanchorread_run as live
import torch
from test_repair_memodayplatform_text import Tokenizer
from test_repair_memodaythin_run import Fake


class TestResidual(unittest.TestCase):
    def test_directed_intervention(self):
        x = torch.tensor([[1.0, 2.0], [5.0, 6.0]])
        for b, p in enumerate((0.25, 0.75)):
            pair = x.roll(b, dims=0)
            scores = torch.tensor([-0.05, 1.0]).roll(b, dims=0)
            y, hit = live.residual(pair, torch.tensor(p), scores, True)
            self.assertTrue(hit)
            torch.testing.assert_close(y[b], torch.tensor([4.0, 5.0]))
            torch.testing.assert_close(y[1 - b], pair[1 - b])
            for s, prob, enabled in (
                (scores, p, False),
                (-scores.abs(), p, True),
                (scores, 0.5, True),
                (scores.flip(0), p, True),
            ):
                z, hit = live.residual(pair, torch.tensor(prob), s, enabled)
                self.assertFalse(hit)
                torch.testing.assert_close(z, pair)
        torch.testing.assert_close(x, torch.tensor([[1.0, 2.0], [5.0, 6.0]]))

    def setUp(self):
        self.tail = SimpleNamespace(net=Fake())
        self.tok = Tokenizer()
        self.obs = {
            "questions": ["q"] * 64,
            "reports": np.tile(["pos", "neg"], (64, 4, 1)),
            "symbols": [["C", "D"]],
        }
        self.ep = {"weight": [0.75] * 64, "choice": [0] * 32 + [1] * 32}

        def mid(x, lang):
            return torch.tensor([0.04, -1.0])

        def final(x, lang):
            return x @ torch.arange(32, dtype=torch.float)

        self.args = (self.tail, self.tok, (mid, final), self.obs)

    def test_forwards(self):
        mem = live.layer.remember(self.tail, self.tok, self.obs, self.ep, 0, 3)
        with self.assertRaises(ValueError):
            live.response(*self.args, 0, 0, 3, "cpu", memory=mem, external=0.25)
        vals = []
        for k in range(7):
            kw = (
                {"external": 0 if k == 1 else 0.25}
                if k in (1, 2, 6)
                else {
                    "memory": live.layer.remember(
                        self.tail, self.tok, self.obs, self.ep, 0, 5 if k == 5 else 3
                    )
                }
            )
            trace, _, _ = live.response(*self.args, 0, 0, k, "cpu", **kw)
            vals.append(trace)
        self.assertEqual(vals[3], vals[6])
        self.assertEqual(vals[1][0], vals[4][0])
        self.assertNotEqual(vals[3][0], vals[4][0])
        self.assertEqual([v[2] for v in vals], [0, 0, 0, 1, 0, 0, 1])

    def test_crossed_binding(self):
        out = live.diagnostics(*self.args, self.ep, 0, "cpu")
        for key in ("interventionGate", "interventionScore", "interventionP"):
            v = out[key]
            np.testing.assert_array_equal(v[0], v[2])
            np.testing.assert_array_equal(v[0], v[3])
        self.assertEqual(out["interventionGate"].sum(), 16)

    def test_simultaneous_calibration(self):
        obs = {
            "trainQuestions": ["q"] * 64,
            "trainReports": self.obs["reports"],
            "trainTruth": np.tile([1, 0], (64, 4, 1)),
        }
        info, _ = live.calibrate(self.tail, self.tok, obs, "cpu")
        np.testing.assert_array_equal(info["midHidden"], info["trainHidden"])
        np.testing.assert_allclose(info["midCoef"], info["coef"])
