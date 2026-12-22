"""R8033. Synthetic paired quantities with local policy execution."""

import unittest

import numpy as np
import rtm_repair_memolane_env as env
import rtm_repair_memolane_score as original
import rtm_repair_memolaneexample_score as scoring
from test_repair_memolane_score import synthetic


class ExampleScoring(unittest.TestCase):
    def test_quantity_requires_valid_continuation(self):
        d, y = synthetic()
        # Task 0 generates the lane and quantity. Task 1 starts at the quantity.
        suffix = y["suffix"]
        suffix[0, :4, 1, 1] = ["0}}}", "2}}} trailing", "1.0}}}", " 2}}}\n"]
        suffix[1, 0, 0, 1] = "2}}}"
        a = scoring.amounts(d, y)
        self.assertEqual(a.shape, (2, 32, 2, 3))
        self.assertEqual(a.dtype.kind, "i")
        np.testing.assert_array_equal(a[0, :4, 1, 1], [0, -1, -1, 2])
        self.assertEqual(a[1, 0, 0, 1], -1)
        # The text arm's full request is well-formed but refused.
        np.testing.assert_array_equal(a[0, :, 0, 1], d["request"])
        np.testing.assert_array_equal(a[..., 0], -1)
        with self.assertRaises(ValueError):
            scoring.amounts(d, {"suffix": suffix[:1]})

    def test_paired_copy_gates_and_signed_changes(self):
        d, old_y = synthetic()
        y = {k: v.copy() for k, v in old_y.items()}
        expected = np.zeros_like(y["suffix"], dtype=bool)
        for model, counts in enumerate(((7, 8), (9, 0))):
            for task, count in enumerate(counts):
                for i in range(count):
                    key = (model, i, task, 2)
                    expected[key] = True
                    for amount, capture in enumerate((old_y, y), start=1):
                        transport = d["transport"][i].item()
                        capture["suffix"][key] = (
                            str(amount) + "}}}"
                            if task
                            else env.suffix(transport, "amber", amount)
                        )
        # Non-slot copies must not affect the gate. Include the reverse change
        # and an invalid reply with an apparent quantity.
        old_y["suffix"][0, :8, 1, 1] = "1}}}"
        y["suffix"][0, :8, 1, 1] = "2}}}"
        expected[0, :8, 1, 1] = True
        old_y["suffix"][1, 0, 1, 1] = "2}}}"
        y["suffix"][1, 0, 1, 1] = "1}}}"
        old_y["suffix"][1, 1, 1, 1] = "1}}}"
        y["suffix"][1, 1, 1, 1] = "2}}} trailing"
        y["suffix"][0, 31, 0, 1] = y["suffix"][0, 31, 0, 2]
        y["suffix"][1, 31, 1, 2] = "0}}}"
        old_z = original.score(d, old_y)
        z = scoring.score(d, y, old_y, old_z)
        self.assertEqual(z["amounts"].shape, (2, 32, 2, 3, 2))
        np.testing.assert_array_equal(z["amounts"][1, 0, 1, 1], [2, 1])
        np.testing.assert_array_equal(z["amounts"][1, 1, 1, 1], [1, -1])
        np.testing.assert_array_equal(z["copied"], expected)
        np.testing.assert_array_equal(z["copyGate"], [[False, True], [True, False]])
        delta = np.zeros((2, 2, 3), int)
        delta[0, 0, 1], delta[1, 1, 2] = 1, -1
        np.testing.assert_array_equal(z["delta"], delta)
        for key, values in original.score(d, y).items():
            np.testing.assert_array_equal(z[key], values)
