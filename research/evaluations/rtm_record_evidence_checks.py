"""R1138. Direction, abstention, and exact evidence baseline recovery."""

import unittest

import numpy as np
import rtm_record_evidence_update as study


class Odds(unittest.TestCase):
    def test_return_and_abstention(self):
        q = np.array([0.0, 1.0, 0.5, 0.3, 0.7, 0.4])
        r = np.array([0.0, 0.0, 1.0, 0.8, 0.0, 0.2])
        z = np.zeros_like(q)
        for s, d in ((q, z), (z, q)):
            w = study.route(q, r, s, d, d)["align"]
            np.testing.assert_allclose(w, (1 - r) * q, atol=1e-14, rtol=0)
        for w in study.route(q, r, q, q, 1 - q).values():
            np.testing.assert_array_equal(w[:3], [0.0, 1.0, 0.0])

    def test_exchange_and_logit(self):
        rng = np.random.default_rng(1138)
        q, r = rng.uniform(0.1, 0.9, size=(2, 1024))
        s, d, f = rng.uniform(-0.2, 0.2, size=(3, 1024))
        ref = study.route(q, r, s, d, f)
        flip = study.route(q, r, -s, -d, -f)
        for k in ("align", "external", "away"):
            np.testing.assert_array_equal(ref[k], flip[k])
        z = ref["align"] / (1 - r)
        np.testing.assert_allclose(
            np.log(z / (1 - z)) - np.log(q / (1 - q)),
            16 * s * np.sign(d),
            rtol=0,
            atol=1e-12,
        )
        self.assertTrue(np.all((ref["align"] - ref["away"]) * s * d > 0))
