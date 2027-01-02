import unittest

import numpy as np
import rtm_repair_memolearn_policy as p


def capture():
    return {
        "logits": np.zeros((13, 2, 128, 2)),
        "live": np.zeros((2, 128, 2)),
        "norm": np.ones((2, 128)),
        "curve": np.zeros((3, 80)),
        "ordinaryFirst": np.arange(24),
        "ordinaryLast": np.arange(24),
        "ordinaryError": np.zeros(24),
        "replayError": np.zeros(512),
    }


class MemoLearnPolicy(unittest.TestCase):
    def setUp(self):
        self.d = {"rows": np.array(list(np.ndindex(32, 2, 2)))}

    def test_canonical_display_and_tie_boundary(self):
        left, right = capture(), capture()
        # Pair 17, language 1. Reversing the display reverses the evidence sign.
        left["logits"][3, 1, 70:72] = [[7, 3], [2, 5]]
        right["logits"][12, 0, 126:128] = [[1, 3], [3, 1]]
        left["logits"][7, :, 0, 0] = [1e-12, -1.1e-12]
        z = p.freeze(self.d, [left, right])
        self.assertEqual(z["margin"].shape, (2, 32, 2, 2, 13))
        self.assertEqual(z["margin"].dtype, np.float64)
        self.assertEqual(z["votes"].dtype, np.int8)
        self.assertEqual(z["margin"][0, 17, 1, 1, 3], 7)
        self.assertEqual(z["margin"][1, 31, 1, 0, 12], -4)
        np.testing.assert_array_equal(z["votes"][0, 0, 0, :, 7], [0, -1])
        self.assertEqual(np.count_nonzero(z["votes"]), 3)
        np.testing.assert_array_equal(z["passed"], [True, True])
        np.testing.assert_array_equal(z["threshold"], [0.05, 0.01, 0.01, 0.01, 0.01])
        np.testing.assert_array_equal(z["control"], np.arange(5))

    def test_live_and_repaired_checks(self):
        r = capture()
        r["live"][0, 0, 0] = 0.003
        r["live"][1, 1, 1] = -0.002
        r["logits"][11, 1, 127, 0] = 1e-6
        r["ordinaryError"][17] = 2e-6
        r["ordinaryLast"][:3] += 1
        r["replayError"][-1] = 0.002
        np.testing.assert_array_equal(
            p.physical(r), [0.003, 2, 1e-6, 1, 2e-6, 3, 0.002]
        )
        np.testing.assert_array_equal(
            p.freeze(self.d, [r, capture()])["passed"], [False, True]
        )

    def test_limits_allow_equal_logit_drift_only_with_unchanged_votes(self):
        within = capture()
        within["live"][:] = 0.003
        within["logits"][11] = 1e-5
        within["ordinaryError"][:] = 1e-5
        within["replayError"][:] = 0.003
        within["norm"][:, 1:] = 0
        np.testing.assert_array_equal(p.physical(within), p.LIMITS)
        for key, limit in (
            ("live", 0.003),
            ("ordinaryError", 1e-5),
            ("replayError", 0.003),
        ):
            outside = capture()
            outside[key][:] = np.nextafter(limit, np.inf)
            np.testing.assert_array_equal(
                p.freeze(self.d, [within, outside])["passed"], [True, False]
            )

    def test_invalid_measurements_and_inactive_world(self):
        for key, index, value in (
            ("logits", (0, 1, 0, 0), 1e-14),
            ("logits", (6, 1, 0, 0), np.nan),
            ("norm", 0, 0),
            ("norm", (1, 5), -1),
            ("norm", (1, 9), np.inf),
            ("curve", (0, 2), np.nan),
            ("replayError", 3, -1),
            ("ordinaryFirst", 5, -1),
            ("ordinaryError", 0, -0.01),
        ):
            r = capture()
            r[key][index] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                p.physical(r)
        for key in capture():
            r = capture()
            r[key] = r[key][:-1]
            with self.subTest(key=key), self.assertRaises(ValueError):
                p.physical(r)

    def test_rows_and_backbones(self):
        with self.assertRaises(ValueError):
            p.freeze(self.d, [capture()])
        with self.assertRaises(ValueError):
            p.freeze({"rows": self.d["rows"][::-1]}, [capture(), capture()])
        with self.assertRaises(ValueError):
            p.paired(np.zeros((13, 128, 2)))
