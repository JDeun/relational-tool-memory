import unittest

import numpy as np
import rtm_repair_causecal_policy as p


class Conditional(unittest.TestCase):
    def test_no_world_input_to_inference(self):
        data = {
            "historyExample": np.array(
                [
                    (str(i), str(i) + str(j))
                    for k in range(16)
                    for j in range(2)
                    for i in [2 * k, 2 * k + 1]
                ]
            )
        }
        raw, m = p.responses(data, lambda g, b, x: x + str(b))
        self.assertEqual(raw.shape, (16, 2, 2))
        probs = p.event_rates(m)
        np.testing.assert_allclose(probs[1, 0], 0.32 * (1 - p.GRID))
        np.testing.assert_allclose(probs[0, 0], 0.2 + 0.6 * 0.32 * (1 - p.GRID))
        self.assertEqual(probs[1, 0, -1], 0.0)
        post, mu, _ = p.infer(probs[:, 0])
        np.testing.assert_allclose(post.sum(-1), 1.0)
        self.assertTrue((np.diff(mu, axis=1) < 0).all())
        with self.assertRaises(ValueError):
            p.infer(probs)
        with self.assertRaises(ValueError):
            p.responses(data, lambda *args: "wrong")

    def test_limits(self):
        z = p.binomial(np.array([0.0, 1.0]))
        np.testing.assert_array_equal(z[:, [0, -1]], np.eye(2))
        with self.assertRaises(ValueError):
            p.binomial(np.array([np.nan]))
