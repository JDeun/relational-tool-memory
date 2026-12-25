"""Independent joins with synthetic labels, including swapped settings."""

import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_shift_train as train


@unittest.skipIf(torch is None, "requires torch")
class TransferTests(unittest.TestCase):
    def test_order(self):
        flip, layout = train.calls.arrangement()
        bits = np.random.default_rng(988103).integers(2, size=(8, 2, 2)).astype(bool)
        rows = {(t, 0, k): {"bits": bits[t, k]} for t, k in np.ndindex(8, 2)}
        mock = tuple(
            {
                "name": str(t),
                "settings": ["X", "Y"],
                "inputs": ["A", "B"],
                "questions": [["1", "2"], ["3", "4"]],
            }
            for t in range(8)
        )
        with patch.object(train.calls, "SPECS", mock):
            data = train.inputs(rows)
        for (b, j), q in np.ndenumerate(layout):
            t = q // 4
            for s in (0, 1):
                k = int(flip[t]) ^ s
                self.assertEqual(data["e"][b, 2 * j + s] > 0, bits[t, k, (q % 4) // 2])
                for i in (0, 1):
                    self.assertEqual(
                        data["text"][i, 4 * b + j, 1 + s],
                        f"{t}, {'XY'[k]}. Now: {'AB'[i]}.",
                    )
                    self.assertEqual(data["text"][i, 4 * b + j, 0], str(q % 4 + 1))
        picks = np.arange(8) % 2
        order = train.calls.ids(True, picks)
        self.assertEqual(len(set(order)), 16)
        self.assertTrue(
            all(
                t == i and j == 1 and (k ^ flip[t]) == picks[t]
                for i, (t, j, k) in enumerate(order[:8])
            )
        )
        with self.assertRaises(ValueError):
            train.calls.ids(True)

    def test_absence_of_new_labels_and_cross_tool_training(self):
        r = np.random.default_rng(988102)
        h = r.standard_normal((7, 8, 16, 9)).astype(np.float32)
        y = r.integers(2, size=(8, 16)).astype(bool)
        base = r.standard_normal(y.shape)
        pred = train.predict(h, y, base)
        y[2, 8:] = ~y[2, 8:]
        other = train.predict(h, y, base)
        self.assertTrue(any(not np.array_equal(pred[k], other[k]) for k in pred))
        for key in pred:
            np.testing.assert_array_equal(pred[key][2], other[key][2])
