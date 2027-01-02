import unittest

import numpy as np
import rtm_repair_memodaydory_olivebrooktern as m


class TestC(unittest.TestCase):
    def test_edits(self):
        for j in range(4):
            z = 204556001 + j
            R, F, bad, clean, ids = m.incident(z, 0)
            archive = m.Compact(R, F, bad)
            self.assertLessEqual(archive.X.shape[1], 10)
            np.testing.assert_array_equal(archive.count.sum(1), 256)
            archive.revise(
                ids, archive.epoch[ids], archive.events[ids], clean.ravel()[ids]
            )
            np.testing.assert_array_equal(archive.events, clean.ravel())
            u = archive.fit()
            w = archive.refit()
            self.assertEqual(u[0], w[0])
            np.testing.assert_allclose(u[1], w[1], atol=2.0e-12, rtol=0)

    def test_tied(self):
        R, F, bad, _clean, _ids = m.incident(204556014, 0)
        model = m.Compact(R, np.zeros_like(F), bad)
        self.assertEqual(model.fit()[0], 0)
        self.assertEqual(model.fallback, 1)

    def test_joint(self):
        z = 204556021
        trained = m.a.c.fit(z + 50)
        state = m.b.train(z)
        for k in (0, 3, 7):
            m.trial(z + 100 * k, k, trained, 64, state)
