"""R1613. Equal score magnitudes, distinct persistence and zero substitution."""

import unittest

import numpy as np
import rtm_carry_entry as study


class EntryChecks(unittest.TestCase):
    def test_persistence(self):
        rng = np.random.default_rng(161301)
        s = rng.normal(size=(5, 6, 3))
        enter = np.array([False, True, False, False, True, False])
        weights = study.decay.retention(np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0]), 0.3)[0]
        full, now = study.interventions(s, enter, weights)
        for t in range(6):
            for j in range(6):
                for outputs, persist in ((full, True), (now, False)):
                    z = outputs[:, t, :, j]
                    if enter[j] and (persist or t == j):
                        np.testing.assert_allclose(z[5:10], -z[:5], atol=1e-12, rtol=0)
                        np.testing.assert_allclose(z[-1], 0, atol=1e-12)
                    else:
                        np.testing.assert_allclose(
                            z, np.broadcast_to(z[0], z.shape), atol=1e-12
                        )
        self.assertGreater(abs(now[1, 2, :, 1] - full[1, 2, :, 1]).max(), 1e-6)
        np.testing.assert_allclose(full[0], now[0])
