import unittest

import numpy as np
import rtm_repair_memodaydory_birchhilldove as t


class TestCross(unittest.TestCase):
    def test_boundary(self):
        for z in (np.zeros((36, 861)), np.arange(30996) % 7, np.arange(30996) % 523):
            np.testing.assert_array_equal(
                t.retain(z), np.sort(np.argsort(-z.ravel(), kind="stable")[:512])
            )

    def test_gather(self):
        seed = 206956001
        R, F, M, _, ask, _ = t.rel.circuit(seed, 0)
        obs = t.rel.u.collect(seed, R, ask)
        tags = t.rel.joint.c.b.augment(M)
        levels = t.rel.joint.paired(R, tags, obs)
        for prior in (1, 6):
            np.testing.assert_array_equal(
                t.ranked(F, tags, prior, levels)[0],
                t.ranked(F, tags, prior, levels, "stable")[0],
            )
            np.testing.assert_allclose(
                t.ranked(F, tags, prior, levels, "full")[0],
                t.rel.joint.predict(F, tags, prior, levels, "mix")[0],
                atol=2.0e-12,
                rtol=0.0,
            )

    def test_cross(self):
        s = 206956002
        trained = t.a.c.fit(s + 50)
        r = t.probe.learn(s)
        for k in [0, 7]:
            w = t.trial(s + 100 * k, k, trained, r, 48)
            left, right, over, only1, only2 = w["info"]["cross"][:5]
            self.assertEqual((left, right), (over + only1, over + only2))
            self.assertEqual(right, w["info"]["review"][3])
