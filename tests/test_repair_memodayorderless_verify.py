"""Synthetic history-order and calibration audit tests."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayorderless_score as score
import rtm_repair_memodayorderless_verify as audit

eq = np.testing.assert_array_equal


def fixture():
    history = np.tile([[1, 2, 1], [3, 4, 3]], (256, 64, 1, 1))
    history[:, :12, 1, 2] = 4
    actions = np.tile([5, 6, 7], (3, 256, 8, 1))
    obs = {"history": history, "actions": actions, "seeds": np.arange(256)}
    source = np.zeros((3, 256, 64), dtype=np.int64)
    eligible = [0, 1, 2, 3, 4, 8, 9, 10, 11]
    mask = np.zeros_like(source, dtype=bool)
    mask[..., eligible] = True
    p = np.full((3, 256, 5, 64), 0.5)
    p[:, :, 0, eligible] = 0.75
    p[:, :, 1, eligible] = 0.25
    # Exactly one of ten flips remains outside the correction in regime zero.
    p[:2, :, (0, 2), 12] = 0.75
    p[:2, :, (1, 3), 12] = 0.25
    p[1, 0, (0, 2), 13] = 0.8
    # Probability moves without a single choice flip in the final regime.
    p[2, :, 1, eligible] = 0.85
    return obs, {"prob": p, "mask": mask}, source


class OrderlessVerifyTest(unittest.TestCase):
    def setUp(self):
        self.obs, self.lock, self.source = fixture()

    def check(self):
        return audit.check(
            self.lock, self.source, score.summarize(self.lock, self.source)
        )

    def test_exact_reduction_threshold_and_no_initial_flips(self):
        result = self.check()
        eq(result["eligible"], 9 * 256)
        eq(result["swaps"], [[2560, 256], [2561, 257], [0, 0]])
        eq(result["moved"][2], [2304, 0])
        eq(result["passed"], [True, False, False])
        eq(result["meanHits"][0], [54, 64, 63, 64, 64])
        eq(result["gain"], 9 * (0.75**2 - 0.5**2) / 64)

    def test_loss_gain_and_lower_limit_can_veto_success(self):
        p = self.lock["prob"]
        p[0, :, 0][self.lock["mask"][0]] = 0.5001
        result = self.check()
        self.assertTrue(0 < result["gain"][0] < 0.00005)
        self.assertFalse(result["passed"][0])
        p[0, :, 0][self.lock["mask"][0]] = 0.75
        self.source[0, :159] = 1
        result = self.check()
        self.assertGreater(result["gain"][0], 0.00005)
        self.assertLess(result["ci"][0, 0], 0)
        self.assertFalse(result["passed"][0])

    def test_ties_and_movement_tolerance(self):
        p = self.lock["prob"]
        p[2, 0, (0, 2), 42] += 0.5e-12
        p[2, 0, (0, 2), 43] += 2e-12
        p[2, 0, 4, 0] += 0.5e-12
        result = self.check()
        eq(result["swaps"][2], [1, 1])
        eq(result["moved"][2], [2305, 1])
        p[2, 0, 4, 0] += 2e-12
        with self.assertRaisesRegex(ValueError, "Analytic"):
            audit.check(self.lock, self.source, result)

    def test_corrections_must_be_confined_to_mask(self):
        result = self.check()
        for idx in ((2, 0), (3, 12)):
            with self.subTest(idx=idx):
                p = self.lock["prob"].copy()
                p[0, 0, idx[0], idx[1]] = 0.9
                with self.assertRaisesRegex(AssertionError, "correction mask"):
                    audit.check(self.lock | {"prob": p}, self.source, result)

    def test_mask_reconstruction_handles_repeated_probes(self):
        eq(audit._eligible(self.obs), self.lock["mask"])
        self.obs["actions"][0, 4, 0] = [6, 6, 6]
        mask = audit._eligible(self.obs)
        eq(mask[0, 4, :8], [True, True, True, True, True, True, False, True])
        eq(mask[1:], self.lock["mask"][1:])
        self.obs["history"][0, 0, 0, 2] = 7
        with self.assertRaisesRegex(ValueError, "receipt"):
            audit._eligible(self.obs)

    def test_mock_report_and_corrupt_metrics(self):
        rng = np.random.default_rng(312)
        self.source[:] = rng.integers(2, size=self.source.shape)
        result = score.summarize(self.lock, self.source)
        source = {8987: self.obs, 8988: self.lock, 8989: result}
        with (
            patch.object(audit.data, "read", side_effect=source.__getitem__),
            patch.object(audit.data, "labels", return_value=self.source),
            patch.object(audit.data, "PINS", {k: str(k) for k in source}),
        ):
            meta, checked = audit.report()
            eq(checked["passed"], result["passed"])
            self.assertEqual(meta["run"], 8990)
            self.assertEqual(meta["sources"], list(map(str, source)))
            self.obs["actions"][0, 1, 1, 0] = 1
            with self.assertRaisesRegex(AssertionError, "mask"):
                audit.report()
        for key, value in result.items():
            with self.subTest(key=key):
                bad = ~value if value.dtype.kind == "b" else value + 1
                with self.assertRaisesRegex(AssertionError, key):
                    audit.check(self.lock, self.source, result | {key: bad})
