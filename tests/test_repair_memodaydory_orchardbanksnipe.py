import unittest

import numpy as np
import rtm_repair_memodaydory_orchardbanksnipe as w


class TestAssociation(unittest.TestCase):
    def test_outer(self):
        d = np.array([[-1.0, 0.0, 0.0, 0.1, 0.2], [0.3, 0.1, -0.6, 0.0, 0.0]])
        delta = np.array([[d[1], -d[0]], [d[0], -d[1]]])
        ref = np.maximum(d[:, None, None, :] + delta[:, :, :, None], 0.0).mean(
            (1, 2, 3)
        )
        np.testing.assert_allclose(w.product(d, delta), ref, atol=1e-13)
        self.assertAlmostEqual(
            float(w.product(np.array([[-0.1, 0.1]]), np.array([[[0.1, -0.1]]]))[0]),
            0.05,
        )

    def test_live(self):
        seed = 261166001
        params = w.fit(seed)
        st = np.arange(1, 37, dtype=float).reshape(3, 3, 2, 2)
        st /= st.sum()
        for cfg in params[1].values():
            states = np.stack([st] * 6)
            r = states.sum((1, 2, 3))
            q = w.e.joint(states, [1, 0, 1, 0], (0, 1, 1), False)
            exact = w.e.action_values(r, q, cfg[0])[0]
            np.testing.assert_allclose(
                exact, w.continuation(r, q, cfg, False), atol=1e-12, rtol=0
            )
        row = w.e.compare(seed, 4, *params, w.ARMS, w.choose)
        self.assertEqual(row["diag"]["raw"], 22 * 384)
