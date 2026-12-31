import unittest

import numpy as np
import rtm_repair_memodaydory_eveningcoastlark as r


class Check(unittest.TestCase):
    def test_service(self):
        first = 308766001
        coef = r.m.fit(first + 50000, 1)[1]
        models, _ = r.train(first + 60000, coef, 1)
        z = r.run(
            first,
            0,
            r.q.u.KINDS[0],
            False,
            coef,
            r.damage(first, 0, r.variant(first, 0, 0)),
            models,
        )
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])
        self.assertEqual(len(z["retain"]), 20)

    def test_residual(self):
        z = np.arange(360, dtype=float).reshape(9, 2, 10, 2)
        z /= z.sum()
        joint = np.stack([r.moments(v) for v in z])
        cut = r.reduce_moments(joint, 0.0)
        np.testing.assert_allclose(cut.sum(0), joint.sum(0), atol=1e-14)
        np.testing.assert_allclose(joint, r.reduce_moments(joint, 1.0), atol=1e-14)
