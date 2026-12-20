import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_reliability_input as source
import rtm_carry_online_budget_confirmation_reliability_read as m


class ReliabilityRead(unittest.TestCase):
    def test_same_input_no_target(self):
        left, right = [m.Reliability(k).inputs(source.DEST) for k in m.RUN]
        for a, b in zip(left, right, strict=True):
            np.testing.assert_array_equal(a, b)
        x = left[0].numpy().reshape(3, m.N, 4, 8, 2, 8)
        np.testing.assert_array_equal(x[:, :, 1], x[:, :, 3])
        np.testing.assert_array_equal(x[:, :, 0, ::2], x[:, :, 0, 1::2])
        np.testing.assert_array_equal(
            x[..., 0, 4:7].sum(-1),
            np.broadcast_to(0.25 + 0.5 * source.BITS[:, 0], x.shape[:4]),
        )
        with np.load(source.DEST) as f:
            self.assertFalse(
                set(f.files) & {"posterior", "target", "mass", "accuracy", "labels"}
            )

    def test_input_digest_rejects_wrong_artifact(self):
        with self.assertRaises(AssertionError):
            m.Reliability("gemma").inputs(source.previous.DEST)
