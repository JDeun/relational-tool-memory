import unittest

import numpy as np
import torch
from rtm_repair_memodaydory_goldeneye_fit import estimate, fit
from rtm_repair_memodaydory_goldeneye_grade import ARMS
from rtm_repair_memodaydory_goldeneye_worker import READ_FLAGS


class Fits(unittest.TestCase):
    def test_tool_and_wording(self):
        ids = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
        x = torch.eye(4).repeat(3, 1)
        y = torch.tensor([0, 1, 0, 1] * 2)
        out, held, _ = estimate("hand", x, y, ids, False, {})
        self.assertTrue(torch.equal(held[1], torch.full_like(held[1], 0.5)))
        self.assertTrue(torch.equal(held[0] > 0.5, y.bool()))
        self.assertTrue(torch.equal(out > 0.5, y[:4].bool()))

    def test_no_validation_fit(self):
        x = torch.eye(3).repeat(2, 1)
        ids = torch.arange(3)
        y = torch.tensor([1, 0, 0])
        a, b = {}, {}
        estimate("hand", x, y, ids, True, a)
        x[3:] *= -1
        estimate("hand", x, y, ids, True, b)
        for k, val in a.items():
            self.assertEqual(np.array_equal(val, b[k]), k != "estimate_hand")

    def test_replay_hand(self):
        rows = [0, 1, 2, 3]
        audit = [[0, 0]] * 10 + [[0, 1]] * 6
        pairs = [[0, 0], [1, 1]] * 14 + [[0, 1], [1, 0]] * 2
        hs = {
            "tools": rows,
            "audit": [[audit, audit]] * 4,
            "paired": [[pairs, pairs]] * 4,
            "reference": [[pairs, pairs]] * 4,
        }
        train = {
            "parts": [[i % 2, i // 2, 0, 1] for i in rows],
            "forced": [[i % 2, i // 2] for i in rows],
            "observed": [[i % 2, i // 2] for i in rows],
        }
        info = np.zeros((8, 2, 15), dtype=np.int64)
        info[:, 1, 0] = 1
        mask = np.zeros((4, 2), dtype=bool)
        mask[0, 0] = True
        base = np.arange(8 * 2 * 2 * 4, dtype=float).reshape(8, 2, 2, 4) % 7
        before = base[4:]
        change = before.copy()
        change[0, 0] = before[0, 1]
        cache = {
            "info": info,
            "edited": mask,
            "native": base,
            "mlp": base,
            "written": base,
            "fields": np.arange(4 * 8 * 3 * 4, dtype=float).reshape(4, 8, 3, 4) % 5,
            "edges": base,
            "last2": base[:, :, 0],
            "editNew": change,
            "editUndo": before,
            "editAgain": change,
        }
        pred, arrays, proof = fit(cache, train, (hs, hs))
        self.assertEqual(set(proof), READ_FLAGS)
        self.assertTrue(all(type(v) is bool for v in proof.values()))
        self.assertTrue(
            all(
                proof[k]
                for k in ["restoredRead", "reappliedRead", "otherRead", "foldAgreement"]
            )
        )
        self.assertEqual(set(pred), set(ARMS))
        self.assertEqual(arrays["score_internal"].shape, (4, 2, 11))
        self.assertEqual(pred["internal"], pred["fold"])
