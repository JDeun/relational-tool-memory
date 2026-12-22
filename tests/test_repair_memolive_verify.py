"""Synthetic replay and routing controls for R7462."""

import unittest

import numpy as np
from rtm_repair_memolive_verify import verify


def _capture():
    # Six short prompts and 122 longer ones require 17 batches per world.
    lengths = np.r_[np.full(6, 3), np.full(122, 4)]
    ids = np.full((128, 4), 7, dtype=np.int32)
    ids[:6, 3] = -1
    base = np.zeros((13, 2, 128, 2))
    base[[5, 9, 10, 11], :, ::2, 0] = np.array([2, -1, 0, 2])[:, None, None]
    old = {"logits": base, "neutral": ids, "tokens": lengths}
    raw = {
        "logits": base[[5, 9, 10, 11]].astype(np.float32),
        "neutral": ids.copy(),
        "tokens": lengths.copy(),
        "norm": np.ones((4, 2, 128)),
        "forwards": np.full(4, 34),
        "ordinaryError": np.tile([1e-5, 3.0], (24, 1)),
        "ordinaryFirst": np.tile([1, 1], (24, 1)),
        "ordinaryLast": np.tile([1, 2], (24, 1)),
        "ordinaryNorm": np.tile([0.0, 1.0], (24, 1)),
    }
    return raw, old


class Verify(unittest.TestCase):
    def setUp(self):
        self.d = {"rows": np.array(list(np.ndindex(32, 2, 2)))}

    def check(self, raw, old):
        control, reference = _capture()
        result = verify(self.d, [control, raw], [reference, old])
        self.assertTrue(result["passed"][0])
        return result

    def test_blocked_and_active_diagnostics(self):
        r = self.check(*_capture())
        np.testing.assert_array_equal(r["passed"], [True, True])
        np.testing.assert_array_equal(r["active"], [24, 24])
        np.testing.assert_array_equal(r["ordinaryChanged"], [[0, 24], [0, 24]])
        np.testing.assert_array_equal(r["ordinaryError"], [[1e-5, 3], [1e-5, 3]])
        np.testing.assert_array_equal(r["liveError"], np.zeros((2, 4)))
        np.testing.assert_array_equal(r["restore"], [0, 0])
        np.testing.assert_array_equal(r["flips"], np.zeros((2, 4), int))

    def test_flips_are_counted_per_pair_and_world(self):
        raw, old = _capture()
        raw["logits"][2, 0, :2, 0] = [1e-3, 1e-3]
        raw["logits"][2, 0, 3, 1] = 1e-13
        raw["logits"][2, 1, 1, 1] = 1e-3
        r = self.check(raw, old)
        np.testing.assert_array_equal(r["flips"][1], [0, 0, 1, 0])
        self.assertLess(r["liveError"].max(), 0.003)
        self.assertFalse(r["passed"][1])

    def test_separate_failure_gates(self):
        for key, index, value in (
            ("ordinaryError", (5, 0), 1.1e-5),
            ("ordinaryLast", (7, 0), 3),
            ("ordinaryNorm", (9, 1), 0.0),
            ("ordinaryNorm", (9, 0), 1e-8),
            ("forwards", 2, 32),
            ("neutral", (10, 1), 8),
            ("logits", (1, 0, 0, 0), -1.004),
            ("logits", (3, 1, 0, 0), 2.0001),
        ):
            with self.subTest(key=key, index=index):
                raw, old = _capture()
                raw[key][index] = value
                self.assertFalse(self.check(raw, old)["passed"][1])

    def test_malformed_inputs(self):
        for key, value in (("norm", np.nan), ("norm", -1.0), ("ordinaryError", np.inf)):
            raw, old = _capture()
            raw[key].flat[0] = value
            with self.assertRaises(ValueError):
                self.check(raw, old)
        raw, old = _capture()
        raw["logits"] = raw["logits"][:, :, :-1]
        with self.assertRaises(ValueError):
            self.check(raw, old)
