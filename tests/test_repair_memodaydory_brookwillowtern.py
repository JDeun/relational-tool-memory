import unittest

import numpy as np
import rtm_repair_memodaydory_brookwillowtern as b


class TestProjection(unittest.TestCase):
    def test_affine(self):
        full = np.arange(1, 37).reshape(3, 3, 2, 2) / 666
        state = b.compact(full)
        ev = np.array([0.26, 0.74])
        signs = [1, 0, 0, 1, 1, 1, 0]
        left = b.step(state, ev, signs, (0.0, 0.0))
        right = b.step(state, ev, signs, (1.0, 1.0))
        mid = b.step(state, ev, signs, (0.3, 0.3))
        ref = b.expand(state, ev, signs, (0.3, 0.3))
        for a, x, y, z in zip(left, right, mid, ref, strict=True):
            np.testing.assert_allclose(0.7 * a + 0.3 * x, y, atol=1e-12, rtol=0)
            np.testing.assert_allclose(y, z, atol=1e-12, rtol=0)

    def test_live(self):
        seed = 256366001
        counts = b.m.train(seed, b.z.Clock)
        train = b.training(seed, counts)
        theta = b.fit(train)
        self.assertTrue(np.all((theta >= 0) & (theta <= 1)))
        self.assertTrue(all(not s.done for row in train for _, s, *_ in row))
        result = b.validate(seed, 6, counts, theta)
        self.assertEqual(result["diag"]["revision"], 3)
