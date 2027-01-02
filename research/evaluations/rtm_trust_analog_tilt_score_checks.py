"""R1840. Interventions must leave the direct predictor intact when disabled."""

import unittest

import numpy as np
import rtm_trust_analog_tilt_score as study
import rtm_trust_analog_write_checks as sample


class TiltScores(unittest.TestCase):
    def test_coupled_readout(self):
        fixture = sample.Analog()
        fixture.setUp()
        pair = fixture.pair
        zero = np.zeros((6, 2, 8, 14))
        s = np.zeros((*zero.shape, 4))
        s[0, 1, 3, :, 0] = 1.0
        e = 0.1
        y = fixture.y
        data = study.risks((zero, s), pair, y, e)
        self.assertEqual(len(data), 24)
        ref = data["new_internal_after"]
        for name, v in data.items():
            if name != study.PRIMARY:
                np.testing.assert_allclose(v, ref, atol=1e-12, rtol=0)
        self.assertGreater(np.max(abs(data[study.PRIMARY][3] - ref[3])), 1e-6)
        np.testing.assert_allclose(
            np.delete(data[study.PRIMARY], 3, 0),
            np.delete(ref, 3, 0),
            atol=1e-12,
            rtol=0,
        )

    def test_bayes_then_tilt(self):
        fixture = sample.Analog()
        fixture.setUp()
        z, q = fixture.pair
        w = np.array([[0.6, 0.9, 1.7, 1.2]])
        e = 0.25
        p, _ = study.tilt.causes.verify((z, q), e, w)
        # First tilt joint mass for the clean answer, then apply the noise channel.
        raw = (q[..., None] * z[:2]).reshape(2, -1, 4, 2) * w[..., None]
        mixed = (1 - e) * raw + e * raw[::-1]
        expect = mixed[..., 1].sum(-1) / mixed.sum((-2, -1))
        np.testing.assert_allclose(p, expect, atol=1e-12, rtol=0)
