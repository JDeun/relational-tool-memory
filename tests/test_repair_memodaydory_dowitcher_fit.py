import unittest

import numpy as np
from rtm_repair_memodaydory_dowitcher_fit import fit
from rtm_repair_memodaydory_dowitcher_grade import ARMS
from rtm_repair_memodaydory_dowitcher_worker import READ_FLAGS


class Fits(unittest.TestCase):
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
            "tri": np.arange(8 * 3 * 5, dtype=np.int32).reshape(8, 3, 5) % 7 + 1,
            "triple": base[:, 0],
            "lowrank": np.tile(base[:, 0], (1, 1, 3)),
            "edited": mask,
            "native": base,
            "position": base[:, 0],
            "lexical": np.arange(8 * 3 * 5, dtype=np.int32).reshape(8, 3, 5) % 6 + 1,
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

        from rtm_repair_memodaydory_dowitcher_grade import _validate_predictions

        _validate_predictions(
            {arm: {key: v * 256 for key, v in row.items()} for arm, row in pred.items()}
        )
        self.assertEqual(arrays["basis_nativeCmd"].shape, (16, 4))
        self.assertEqual(arrays["basis_l2Cmd"].shape, (8, 4))
        self.assertEqual(arrays["calibration"].shape, (2, 4))
        self.assertTrue(np.isfinite(arrays["revised_removed_bits"]).all())
