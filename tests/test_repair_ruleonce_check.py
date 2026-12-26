"""Synthetic checks for matched single-use internal and direct votes."""

import unittest

import numpy as np
from rtm_repair_ruleonce_check import verify
from rtm_repair_ruleprobe_policy import bank


class RuleOnceCheck(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7353)
        routes = rng.permutation(np.repeat(list(np.ndindex(8, 2)), 8, axis=0))
        slot = routes @ [2, 1]
        history = rng.normal(size=(16, 4, 4, 6))
        query = rng.normal(size=(128, 4, 6))
        signs = rng.choice([-1, 1], size=(16, 2))
        self.d = {
            "index": routes,
            "order": np.stack([4 * s + rng.permutation(4) for s in slot]),
            "historyIndex": np.array(list(np.ndindex(8, 2, 2, 2))),
            "receipt": np.column_stack([signs, -signs]).ravel(),
            "beta": rng.normal(size=20),
            "gram": history @ history.swapaxes(-1, -2),
            "cross": np.einsum("tcd,tcid->tci", query, history[slot]),
            "score": rng.uniform(-1, 1, size=(7, 4, 128)),
        }
        self.x = {
            "logits": rng.normal(size=(31, 128, 2, 2)),
            "hidden": rng.normal(size=(128, 2, 5, 9)).astype(np.float32),
        }

    def _matched(self):
        # Feed the earlier two-use implementation an experiment in which
        # both observed probe scores have been replaced by the initial score.
        score = self.d["score"].copy()
        score[[3, 6]] = score[0]
        return bank({**self.d, "score": score}, self.x)

    def test_no_probe_scores_or_answers_required(self):
        raw = self._matched()
        self.d["score"] = self.d["score"][:1]
        self.assertIsNone(verify(self.d, self.x, raw))
        np.testing.assert_array_equal(raw[:, 0, :, 6:], raw[:, 1, :, 6:])

    def test_rejects_repeated_probe_information(self):
        raw = bank(self.d, self.x)
        with self.assertRaises(AssertionError):
            verify(self.d, self.x, raw)

    def test_rejects_corrupt_captures_in_each_block(self):
        good = self._matched()
        for i in (0, 1, 2, 3, 4, 5, 6, 86, 87, 167, 168, 248, 249, 250):
            damaged = good.copy()
            damaged[3, 1, 29, i] = 1 if good[3, 1, 29, i] != 1 else -1
            with self.subTest(method=i), self.assertRaises(AssertionError):
                verify(self.d, self.x, damaged)

    def test_threshold_and_reference_stages(self):
        self.x["logits"].fill(0)
        self.d["score"][0, 0, :4] = [1e-12, -1e-12, 1.1e-12, -1.1e-12]
        self.x["logits"][[9, 13, 17, 25, 21], 0, 0, 0] = [1e-12, 1, -1, -1, 1]
        raw = self._matched()
        verify(self.d, self.x, raw)
        np.testing.assert_array_equal(raw[0, :, 0, 3:6], [[0, 1, -1], [0, -1, 1]])
        np.testing.assert_array_equal(raw[0, 1, :4, 249], [0, 0, 1, -1])

    def test_invalid_inputs(self):
        raw = self._matched()
        for invalid in (raw[..., :-1], raw.astype(float), raw + 2):
            with self.assertRaises(ValueError):
                verify(self.d, self.x, invalid)
        self.d["score"][0, 1, 37] = np.nan
        with self.assertRaises(ValueError):
            verify(self.d, self.x, raw)
