"""A corrected bit either informs related records or only changes itself."""

import unittest

import numpy as np
import rtm_carry_delivery_propagation as study


class PropagationTests(unittest.TestCase):
    def test_independent(self):
        for j in (2, 3):
            joint, local = study.channels(study.run.priors()[j])
            np.testing.assert_allclose(local, joint, rtol=0, atol=1e-14)

    def test_unselected_joint_marginal(self):
        prior = study.run.priors()[-1]
        joint, local = study.channels(prior)
        for k in range(8):
            indices = study.run.IDS ^ (study.run.MASKS[:, k] << k)
            expected = np.bincount(indices, weights=prior, minlength=256)
            for e in range(2):
                np.testing.assert_allclose(
                    np.bincount(indices, weights=local[k, e], minlength=256),
                    expected,
                    rtol=0,
                    atol=1e-14,
                )
            self.assertGreater(
                (joint[k, 1] - joint[k, 0]) @ study.run.MASKS[:, (k + 1) % 8], 0
            )
        np.testing.assert_allclose(
            np.einsum("i,kij->kj", np.array([0.9, 0.1]), joint),
            np.tile(prior, (8, 1)),
            rtol=0,
            atol=1e-14,
        )
