import unittest

import numpy as np
import torch
from rtm_repair_memodaydory_redhead_fit import fit, matches
from rtm_repair_memodaydory_redhead_grade import ARMS
from rtm_repair_memodaydory_redhead_worker import READ_FLAGS


class Fits(unittest.TestCase):
    def test_exclusion(self):
        x = torch.eye(4).repeat(3, 1)[:, None, :].repeat(1, 3, 1)
        x[-1, 2] *= -1
        seen, folds = matches(x, torch.arange(8))
        self.assertEqual(seen.all(-1).tolist(), [True, True, True, False])
        self.assertEqual(folds.all(-1).tolist(), [True] * 8 + [False] * 8)

    def test_field_isolation(self):
        x = torch.eye(4).repeat(3, 1)[:, None, :].repeat(1, 3, 1)
        x[-1, 0] *= -1
        test, _ = matches(x, torch.arange(8))
        self.assertEqual(test[-1].tolist(), [False, True, True, True])
        x[-1, 2] *= -1
        test, _ = matches(x, torch.arange(8))
        self.assertEqual(test[-1].tolist(), [False, True, False, False])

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
        base = np.arange(8 * 2 * 3 * 4, dtype=float).reshape(8, 2, 3, 4) % 7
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
            "nonzero": np.ones((4, 2), dtype=bool),
            "cost": np.full((8, 2), 12),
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
