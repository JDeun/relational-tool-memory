import unittest

import numpy as np
import rtm_carry_online_budget_stream_suffix as suffix


class TestSuffix(unittest.TestCase):
    def test_check_with_delayed_answer(self):
        # Joint distributions of an answer and a future reading under two hypotheses.
        joint = np.array([[[0.1, 0.2], [0.3, 0.4]], [[0.4, 0.1], [0.15, 0.35]]])
        for p in (0.0, 0.1, 0.7, 1.0):
            mix = (1 - p) * joint[0] + p * joint[1]
            q = np.array(p)

            def log_answer(x, q=q):
                mass = x.sum(1)
                return suffix.answer(
                    q,
                    x[0, 1] / mass[0],
                    np.log(mass[1] / mass[0]),
                    np.log(x[1, 1] / x[0, 1]),
                )

            score = log_answer(joint[:, :, 1]) - log_answer(joint.sum(2))
            expected = np.log(mix[1, 1] / mix[1].sum()) - np.log(mix[:, 1].sum())
            self.assertAlmostEqual(float(score), float(expected))

    def test_no_new_record(self):
        x = np.array([0.1, 0.8, 0.3])
        a = suffix.answer(x, x, x, x)
        np.testing.assert_allclose(a, np.log(x), atol=1e-14, rtol=0)
        with self.assertRaises(ValueError):
            suffix.answer(x, np.zeros_like(x), x, x)
