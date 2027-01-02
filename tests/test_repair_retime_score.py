import unittest

import numpy as np
import rtm_repair_retime_score as score

policy = score.policy


class Replay(unittest.TestCase):
    def test_active_uses_only_same_seed_and_ticket(self):
        rng = np.random.default_rng(6698)
        sign = rng.integers(-1, 2, size=(2, 2, 7, 4, 2, 48, 4, 2, 32), dtype=np.int8)
        sign[:, :, 0] = 1
        sign[:, :, 6] = -1
        gate = rng.random((2, 4, 2, 48)) > 0.5
        gate[1] = True
        slope = rng.uniform(-1, 1, (48, 4, 2, 32))
        topic = rng.integers(0, 2, 48)
        literal = rng.integers(0, 2, 48)
        m = score.grade(sign, gate, slope, topic, literal)
        self.assertEqual(m.shape, (2, 2, 2, 7, 4, 4, 2, 32, 4))
        np.testing.assert_array_equal(m[:, :, 0, 0], m[:, :, 1, 0])
        np.testing.assert_array_equal(m[:, :, :, 0, ..., 1], 0)
        for i in range(100):
            s, h, w, k, f, c, g, p = map(int, rng.integers(m.shape[:-1]))
            action, text = np.where(gate[h, f], sign[s, w, k, f, :, :, c, g, p], 1)
            y = 1 - 2 * (topic if f < 2 else literal)
            expected = [
                (0.61375 + 0.21375 * action * slope[:, c, g, p]).mean(),
                ((y == 1) & (text != y)).mean(),
                (text == y).mean(),
                (action == 1 - 2 * topic).mean(),
            ]
            np.testing.assert_allclose(
                expected, m[s, h, w, k, f, c, g, p], rtol=0, atol=1e-12
            )
        gate[1, 0, 0, 0] = False
        with self.assertRaises(ValueError):
            score.grade(sign, gate, slope, topic, literal)

    def test_paired_signs(self):
        v = np.ones((2, 2, 7, 4, 2, 48, 4, 2, 32), np.float32)
        old = np.ones((2, 7, 18, 2, 48, 1, 1, 1))
        v[:, 1, 1] = -1
        actual = policy.inspect(v, old)
        np.testing.assert_array_equal(actual, np.sign(v))
        for h in (0, 6):
            v[1, 1, h, 1, 1, 0, 2, 1, 31] = -1
            with self.assertRaises(AssertionError):
                policy.inspect(v, old)
            v[1, 1, h] = 1
