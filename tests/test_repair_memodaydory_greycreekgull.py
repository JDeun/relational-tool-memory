import unittest

import numpy as np
import rtm_repair_memodaydory_greycreekgull as b

SEED = 244166001


class Joint(unittest.TestCase):
    def test_basis(self):
        p = np.ones((5, 10)) / 50
        m = np.array([0.1, -0.2, 0.2, -0.3])
        hi = np.array([[0.2, -0.1, 0.2, 0.4], [-0.3, 0, 0.3, -0.1]])
        lo = -hi
        sign = np.array([2, 0, 4, 3])
        y = np.array([1.0, 0.0, -1.0, 1.0])
        z = b.pair(p, m, hi, lo, sign, y, "memory", True)
        d = b.pair(p, m, hi, lo, sign, y, "direct", True)
        np.testing.assert_allclose(z, d, atol=2e-12, rtol=0)
        self.assertGreater(
            abs(z[0, 0, 0] - z[0, 0].sum() * z[0, :, 0].sum() / z[0].sum()), 1e-6
        )

    def test_locks(self):
        p = np.array([[[0.2, 0.8], [0.8, 0.2]], [[0.9, 0.1], [0.1, 0.9]]])
        probs = np.array([[[0.1, 0.2], [0.4, 0.3]]])
        scores = p[:, 0].T @ probs[0] @ p[:, 1]
        for i in range(4):
            locks = np.array([i & 1, i & 2], bool)
            pub = np.array([0, 1])
            ref = scores.copy()
            if locks[0]:
                ref[1, :] = -np.inf
            if locks[1]:
                ref[:, 0] = -np.inf
            ans, _ = b.decode(p, probs, locks, pub, False, True)
            np.testing.assert_array_equal(ans, np.unravel_index(ref.argmax(), (2, 2)))

    def test_balance(self):
        for z in (0, 1):
            codes = [b.a.assignment(SEED + 100 * k, k, 67) for k in range(z, 8, 2)]
            self.assertEqual(sorted(b.a.MODES[codes].tolist()), [0, 1, 2, 3])

    def test_trial(self):
        model = b.unpack(b.train(SEED)["params"])
        for k in (0, 1):
            row = b.a.trial(
                SEED + 100 * k, k, 128, model, b.CONTROLS, b.episode, b.shifted, 67
            )
            self.assertEqual(row["paths"]["direct"], row["paths"]["memory"])
            self.assertEqual(row["diagnostic"]["parallel"][-1][1], 0)
            self.assertEqual(row["switches"]["separate"][5], 0)
