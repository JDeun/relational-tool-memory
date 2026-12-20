"""Verify the post-observation controls and reject inconsistent restoration traces."""

import unittest

import numpy as np
import rtm_regex_adaptive as task
import rtm_regex_adaptive_verify as check


class VerifyRecovery(unittest.TestCase):
    def test_recovered_posteriors_on_both_models(self):
        inputs = task.load(task.DEST, task.INPUT)
        for name, sha in (
            (
                "qwen",
                "5221be79b2948d33e36272de10d43ae5edb66ff0038db500b2054756dee15f38",
            ),
            (
                "gemma",
                "0515f4da78a9f948c2f14f815b8d64e0e855a66df3dde919cae0219af222f9a1",
            ),
        ):
            path = task.DEST.with_name(
                f"rtm-autoresearch-5805-regex-adaptive-{name}.json"
            )
            rows = task.load(path, sha)
            result = check.verify(inputs, rows, True)
            self.assertLess(result["maximum"], 1e-8)
            self.assertLess(result["errors"]["restoredProbabilities"], 1e-8)
            np.testing.assert_array_equal(rows["trace"][:, 0], rows["trace"][:, 2])
            np.testing.assert_array_equal(rows["changed"], [2048, 2048])
            np.testing.assert_allclose(
                rows["recovered"], rows["conditional"][:, :, [0, 7]], atol=1e-8, rtol=0
            )
        for key in ("recovered", "trace"):
            other = rows[key].copy()
            other.flat[0] += 0.001
            with self.assertRaises((ValueError, AssertionError)):
                check.verify(inputs, {**rows, key: other}, True)
