import unittest

import numpy as np
import rtm_repair_memodaydory_mistclifftern as a


class Direction(unittest.TestCase):
    def test_empty(self):
        np.testing.assert_allclose(a.posterior(np.zeros(5)), [0.0, 0.5], atol=1e-15)

    def test_cancellation(self):
        p = np.array([0.3, -0.2, 0.1])
        q = np.array([0.1, 0.2, -0.4])
        z = np.array([-1.0, 1.0, 1.0])
        logs = np.log1p(z[:, None] * (p[:, None] + q[:, None] * a.a.GRID))
        post = a.posterior(logs.sum(0))
        raw = np.prod(np.exp(logs), axis=0)
        np.testing.assert_allclose(
            post, [raw @ a.a.GRID / raw.sum(), raw @ (a.a.GRID**2) / raw.sum()]
        )
        for j in range(3):
            np.testing.assert_allclose(
                a.posterior(logs.sum(0) - logs[j]),
                a.posterior(np.delete(logs, j, 0).sum(0)),
            )

    def test_matched(self):
        seed = 241956001
        model = a.unpack(a.train(seed)["params"])
        for k in (0, 1, 7):
            pack = a.trial(seed + 100 * k, k, 256, model)
            self.assertEqual(pack["paths"]["direct"], pack["paths"]["memory"])
            self.assertEqual(
                pack["switches"]["action"][:5], pack["switches"]["memory"][:5]
            )
