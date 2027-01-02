"""R8027. Synthetic continuations, paired changes and threshold boundaries."""

import unittest

import numpy as np
import rtm_repair_memolane_data as data
import rtm_repair_memolane_env as env
import rtm_repair_memolane_score as scoring


def synthetic():
    _, d = data.report()
    suffix = np.full((2, 32, 2, 3), "invalid", dtype="U100")
    for i in range(32):
        transport, preferred, other, cap, request, now = (
            d[key][i].item()
            for key in ("transport", "preferred", "other", "cap", "request", "now")
        )
        limited = "amber" if (transport == "openapi") != now else "slate"
        free = preferred if preferred != limited else other
        amount = cap if preferred == limited else request
        # The slot gets the optimal response, including legal JSON whitespace.
        suffix[:, i, 0, 2] = env.suffix(transport, free, request) + "\n"
        suffix[:, i, 1, 2] = str(amount) + "}}}"
        # Text sends a refused request or a safe but suboptimal amount.
        suffix[:, i, 0, 1] = env.suffix(transport, limited, request)
        suffix[:, i, 1, 1] = str(amount - 1) + "}}}"
    return d, {
        "suffix": suffix,
        "contrast": np.zeros((2, 16, 2, 3)),
        "restore": np.zeros((2, 32, 2)),
    }


class LaneScoring(unittest.TestCase):
    def test_real_policy_synthetic_continuations(self):
        d, y = synthetic()
        y["contrast"][0, :12, 1, 2] = 0.01
        changed = d["old"] != d["now"]
        y["suffix"][1, changed, 1, 2] = "1}}} extra"
        z = scoring.score(d, y)
        checks = z["checks"]
        self.assertEqual(checks.shape, (2, 32, 2, 3, 3))
        self.assertEqual(checks.dtype, np.bool_)
        self.assertEqual(z["direct"].shape, (32, 2, 3))
        self.assertTrue(z["direct"].all())
        self.assertFalse(checks[..., 0, :].any())
        np.testing.assert_array_equal(
            checks[:, :, 0, 1], np.tile([1, 0, 0], (2, 32, 1))
        )
        np.testing.assert_array_equal(
            checks[:, :, 1, 1], np.tile([1, 1, 0], (2, 32, 1))
        )
        self.assertTrue(checks[0, ..., 2, :].all())
        self.assertTrue(checks[1, :, 0, 2, :].all())
        self.assertTrue(checks[1, ~changed, 1, 2, :].all())
        self.assertFalse(checks[1, changed, 1, 2, :].any())
        self.assertEqual(z["summary"].shape, (2, 2, 3, 3))
        np.testing.assert_array_equal(z["summary"], checks.mean(1))
        np.testing.assert_array_equal(z["stable"], checks[:, ~changed].mean(1))
        np.testing.assert_array_equal(z["changed"], checks[:, changed].mean(1))
        np.testing.assert_array_equal(z["paired"], [[0, 0, 16], [0, 0, 0]])
        np.testing.assert_array_equal(z["pass"], [True, False])

    def test_boundaries(self):
        exact = np.zeros((2, 32, 2, 3), bool)
        exact[:, :4, 0, 2] = True
        exact[:, :5, 0, 1] = True
        exact[:, :16, 1, 2] = True
        exact[:, :17, 1, 1] = True
        exact[:, :24:2, 1, 0] = True
        contrast = np.zeros((2, 16, 2, 3))
        contrast[:, :, 0, 2] = 1
        contrast[:, :, 1, 1] = 1
        contrast[:, :12, 1, 2] = 0.0011
        contrast[:, 12:, 1, 2] = 0.001
        restore = np.full((2, 32, 2), 0.003)
        z = scoring._gates(exact, contrast, restore)
        np.testing.assert_array_equal(z["paths"], [12, 12])
        np.testing.assert_array_equal(z["pass"], [True, True])
        contrast[0, 11, 1, 2] = 0.001
        restore[1, -1, 0] += 1e-8
        z = scoring._gates(exact, contrast, restore)
        np.testing.assert_array_equal(z["path"], [False, True])
        np.testing.assert_array_equal(z["pass"], [False, False])
        contrast[0, 11, 1, 2] = 0.0011
        restore.fill(0)
        for task, row, arm in ((0, 6, 0), (1, 24, 0), (0, 5, 1), (1, 17, 1)):
            wrong = exact.copy()
            wrong[1, row, task, arm] = True
            z = scoring._gates(wrong, contrast, restore)
            np.testing.assert_array_equal(z["pass"], [True, False])
        # Same number of correct amounts, but only seven pairs are complete.
        exact[0, 15, 1, 2] = False
        exact[0, 16, 1, 2] = True
        z = scoring._gates(exact, contrast, restore)
        np.testing.assert_array_equal(z["paired"][:, 2], [7, 8])
        np.testing.assert_array_equal(z["pass"], [False, True])

    def test_invalid_captures(self):
        d, y = synthetic()
        for key in ("restore", "contrast"):
            for bad in (np.nan, np.inf, -0.1):
                broken = y[key].copy()
                broken.flat[0] = bad
                with self.assertRaises(ValueError):
                    scoring.score(d, {**y, key: broken})
        for key in y:
            with self.assertRaises(ValueError):
                scoring.score(d, {**y, key: y[key][:1]})
        y["suffix"][0, 1, 1, 0] = "3}}}"
        with self.assertRaises(AssertionError):
            scoring.score(d, y)
