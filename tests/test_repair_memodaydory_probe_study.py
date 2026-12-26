"""Blind joining and history assignment use the same physical ordering."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_probe_study as grade


@unittest.skipIf(torch is None, "requires torch")
class ProbeJoin(unittest.TestCase):
    def test_all_possible_single_positive_labels(self):
        for tool in range(8):
            for option in (0, 1):
                for question in (0, 1):
                    target = {
                        (t, 2, j): {
                            "bits": [
                                (t, j, q) == (tool, option, question) for q in range(2)
                            ]
                        }
                        for t in range(8)
                        for j in range(2)
                    }
                    y, layout = grade.outcomes(target)
                    fake = {
                        (t, k, j): {
                            "bits": target[t, 2, j]["bits"],
                            "input": "trial",
                            "output": "ok",
                        }
                        for t in range(8)
                        for k in (0, 1)
                        for j in (0, 1)
                    }
                    prepared = grade.prepare.inputs(fake)
                    self.assertEqual(y.sum(), 2)
                    for k in (0, 1):
                        np.testing.assert_array_equal(
                            y, prepared["history"][:, :, k].reshape(8, 8) > 0
                        )
                    for b, r in np.argwhere(y):
                        slot = layout[b, r // 2]
                        self.assertEqual(tool, slot // 4)
                        self.assertEqual(question, slot // 2 % 2)
                        record = prepared["text"][4 * b + r // 2, 1 + r % 2]
                        self.assertIn(
                            grade.calls.SPECS[tool]["settings"][option], record
                        )
                    d = grade.contrasts(fake, target)
                    self.assertEqual(
                        d[grade.calls.SPECS[tool]["name"]][question],
                        [2 * option - 1] * 3,
                    )
