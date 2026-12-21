import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_casetransfer_run as run


class LocalUpdate(unittest.TestCase):
    def test_mutation(self):
        idx = np.array(list(np.ndindex(8, 2, 2, 2)))
        sign = 1 - 2 * idx[:, 2]
        before = sign.copy()
        for stage in range(7):
            y = run.labels(sign, idx, stage)
            changed = idx[y != sign, 0]
            expected = [64, 8][stage == 5] if stage in (3, 5) else 0
            self.assertEqual(len(changed), expected)
            if stage == 5:
                self.assertTrue((changed == 3).all())
        np.testing.assert_array_equal(before, sign)
        with self.assertRaises(ValueError):
            run.labels(sign, idx, 7)

    def test_local_capture(self):
        data = run.src.io.load(run.src.DEST, run.src.PINS[7057])
        gen = np.random.default_rng(8123)
        x = gen.normal(size=(64, 8))
        h = gen.normal(size=(64, 2, 8))
        signs = []

        def mock(net, tok, ids, device, prompts, scope=None, mem=None, mode=None):
            row = {
                "state": h,
                "key": x,
                "tokens": np.ones((64, 2)),
                "logits": np.zeros((64, 2, 2)),
            }
            if mem is not None:
                signs.append(mem.local_signs.numpy().copy())
                self.assertEqual(scope.shape, (64, 2))
                row.update(score=np.zeros(64), delta=np.zeros((64, 2)))
            return row

        with patch.object(run, "collect", mock):
            raw = run.capture(None, None, None, data, "cpu")
        self.assertEqual(raw["logits"].shape, (7, 64, 2, 2))
        self.assertEqual((signs[5] != signs[2]).sum(), 8)
        np.testing.assert_array_equal(signs[4], signs[6])
