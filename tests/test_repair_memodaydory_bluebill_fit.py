import unittest

import numpy as np
import rtm_repair_memodaydory_bluebill_fit as f
import torch


class Hand(unittest.TestCase):
    def test_check(self):
        v = {"emb": (0.0, 1.0, 0.0, 1.0), "native": (0.0, 1.0)}
        for law, reverse in [((1 / 16, 15 / 16), 0), ((15 / 16, 1 / 16), 1)]:
            x, y = f.branch("internal", v, 0, 0.5, 0, law)
            z, w = f.branch("fold", v, 0, 0.5, 0, law)
            self.assertTrue(np.allclose(y, w))
            self.assertEqual(x["action"], [1, 1])
            self.assertEqual(x["bits"], z["bits"])
            self.assertEqual(x["clear"], 1)
            self.assertEqual(x["sensitive"], 1)
            for passive in (0, 1):
                for s in (0, 1):
                    self.assertEqual(x["bits"][passive][s], s ^ reverse)
                    self.assertEqual(x["route"][passive][s], 1 + (s ^ reverse))

    def test_stop(self):
        x, _ = f.branch(
            "internal", {"emb": (0.2, 0.7, 1.0, 1.0)}, 1, 0.25, 0, (0.1, 0.9)
        )
        self.assertEqual(x["route"], [[0, 0], [0, 0]])
        self.assertEqual(x["sensitive"], 0)

    def test_xor(self):
        x = torch.tensor([[-1.0, -1.0], [-1, 1], [1, -1], [1, 1]] * 3)
        y = torch.tensor([1, 0, 0, 1] * 2)
        ids = torch.tensor([0] * 4 + [1] * 4)
        cal, _, oof, *_ = f.quadratic(x, y, ids)
        self.assertTrue(torch.equal(oof > 0.5, y.bool()))
        self.assertTrue(torch.equal(cal > 0.5, y[:4].bool()))
        self.assertLess(float((f.calibrated(x, y, ids)[2] - 0.5).abs().max()), 1e-8)

    def test_tool_held_out(self):
        x = torch.eye(5, dtype=torch.double)
        y = torch.tensor([1.0, 0.0, 0.0, 1.0])
        _, _, oof, _, s, _ = f.calibrated(x, y, torch.tensor([0, 0, 1, 1]))
        self.assertEqual(s, 1)
        self.assertTrue(torch.equal(oof, torch.full_like(oof, 0.5)))

    def test_revision(self):
        n = 2
        h = np.arange(4 * 4 * 3 * 3, dtype=np.float32).reshape(4, 4, 3, 3)
        x = np.asarray(
            [[[1.0, 0, 0], [0, 1.0, 0]], [[0, 1.0, 0], [1.0, 0, 0]]] * 2,
            dtype=np.float32,
        )
        info = np.zeros((4, 2, 15), dtype=np.int64)
        info[:, 1, 0] = 1
        y = x[n:].copy()
        y[0, 0] = y[0, 1]
        cache = {
            "fields": h,
            "info": info,
            "native": x,
            "written": x,
            "mlp": x,
            "edited": np.array([[True, False], [False, False]]),
            "editNew": y,
            "editUndo": x[n:],
            "editAgain": y,
        }
        train = {
            "forced": [[0, 1], [1, 0]],
            "observed": [[0, 1], [1, 0]],
            "parts": [[0, 1, 0, 1], [1, 0, 0, 1]],
        }
        audit = [[[[0, 0]] * 12 + [[0, 1]] * 4] * 2] * 2
        pair = [[[[0, 1]] + [[0, 0]] * 15 + [[1, 0]] + [[1, 1]] * 15] * 2] * 2
        hist = {"tools": [0, 1], "audit": audit, "paired": pair}
        pred, arrays, flags = f.fit(cache, train, [hist, hist])
        self.assertEqual(set(pred), set(f.ARMS))
        self.assertEqual(len(flags), 14)
        for field in (
            "otherRead",
            "restoredRead",
            "reappliedRead",
            "stopsSkip",
            "foldAgreement",
        ):
            self.assertTrue(flags[field], field)
        self.assertEqual(arrays["score_internal"].shape, (2, 2, 7))
