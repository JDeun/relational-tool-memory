import unittest

import numpy as np
import rtm_repair_memodaydory_scaup_fit as f
import torch


class Hand(unittest.TestCase):
    def test_stop(self):
        v = {"emb": (0.0, 1.0, 1.0, 1.0)}
        x, _ = f.branch("internal", v, 0, 0.25, 0)
        self.assertEqual(x["action"], [0, 0])
        self.assertEqual(x["route"], [[0, 0], [0, 0]])
        self.assertEqual(x["bits"], [[1, 1], [1, 1]])

    def test_observed_switch(self):
        v = {"emb": (0.0, 1.0, 0.0, 1.0), "native": [(0.0, 0.0, 1.0), (1.0, 0.0, 1.0)]}
        x, a = f.branch("internal", v, 1, 0.5, 0)
        y, b = f.branch("fold", v, 1, 0.5, 0)
        self.assertEqual(x, y)
        self.assertTrue(np.allclose(a, b))
        self.assertEqual(x["action"], [1, 1])
        self.assertEqual(x["route"], [[1, 2], [1, 2]])
        for passive in (0, 1):
            for observed in (0, 1):
                self.assertEqual(x["bits"][passive][observed], observed)

    def test_small(self):
        n = 2
        shared = torch.arange(4 * 4 * 3 * 3).reshape(4, 4, 3, 3).float().numpy()
        x = shared[0][:, [[0, 2], [1, 2]]]
        info = np.zeros((4, 2, 15), dtype=np.int64)
        info[:, 1, 0] = 1
        edited = np.array([[True, False], [False, False]])
        y = x[n:].copy()
        y[0, 0] = y[0, 1]
        cache = {
            "fields": shared,
            "info": info,
            "native": x,
            "mlp": x,
            "pooled": x,
            "edited": edited,
            "editNew": y,
            "editUndo": x[n:],
            "editAgain": y,
        }
        training = {
            "forced": [[0, 1], [1, 0]],
            "observed": [[0, 1], [1, 0]],
            "parts": [[0, 1, 0, 1], [1, 0, 0, 1]],
        }
        audit = [[[0, 0]] * 16, [[1, 1]] * 16]
        hist = [{"tools": [0, 0]}, {"tools": [0, 0], "audit": [audit]}]
        pred, values, checks = f.fit(cache, training, hist)
        self.assertEqual(set(pred), set(f.ARMS))
        self.assertTrue(
            checks["restoredRead"] and checks["reappliedRead"] and checks["otherRead"]
        )
        self.assertTrue(checks["foldAgreement"] and checks["stopsSkip"])
        self.assertEqual(values["score_internal"].shape, (n, 2, 7))
