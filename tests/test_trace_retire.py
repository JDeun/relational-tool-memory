import unittest

import numpy as np
import rtm_trace_retire_feed as feed
import rtm_trace_retire_regret as risk
import rtm_trace_retire_score as score


class TestRetirement(unittest.TestCase):
    def test_adoption_thresholds_and_shift_damage(self):
        shape = (2, 15, 5)
        delta = np.zeros(shape)
        delta[:, 14, 3] = 0.01
        se = np.ones(shape) * 0.004
        share = np.zeros(shape)
        share[:, 14, 3] = 0.3
        share[:, 0, 4] = 0.3
        rates = np.zeros((*shape, 4))
        self.assertTrue(score.check(delta, se, share, rates)["improved"].all())
        delta[0, 14, 2] = -0.006
        se[1, 14, 3] = 0.006
        result = score.check(delta, se, share, rates)
        self.assertTrue(result["predicted"].all())
        self.assertFalse(result["improved"].any())
        share[1, 0, 4] = 0.1
        self.assertFalse(score.check(delta, se, share, rates)["predicted"][1])

    def test_synthetic_reference_agrees(self):
        rng = np.random.default_rng(122)
        keys = rng.integers(0, 2, (7, 24, 3))
        counts = rng.multinomial(8, [0.4, 0.3, 0.3], size=(7, 24))[..., :2]
        est = risk.reference(keys, counts)
        other = score.plan.filt.predict(keys, counts)
        np.testing.assert_allclose(est, other[:, :, 1], rtol=0, atol=1e-12)

    def test_return_preserves_pre_and_post_records(self):
        r, _, _ = feed.held(feed.data.tools.table())
        for sl in (slice(8), slice(16, None)):
            np.testing.assert_array_equal(r["state"][0, :, sl], r["state"][4, :, sl])
        np.testing.assert_array_equal(r["error"][4, :, 8:16], 0.5)
        np.testing.assert_array_equal(
            np.isin(r["state"][4], [1, 2]), np.isin(r["state"][0], [1, 2])
        )
        np.testing.assert_array_equal(r["state"][3, :, 12:16], r["state"][4, :, 12:16])
