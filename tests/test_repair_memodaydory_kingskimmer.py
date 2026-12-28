import unittest

import numpy as np
import rtm_repair_memodaydory_kingskimmer as a


class Joint(unittest.TestCase):
    def test_held(self):
        rng = np.random.default_rng(118999001)
        logit = rng.normal(size=(144, 4))
        par = a.fit_errors(logit, a.g.c.drawsign(rng, logit.shape))
        t = rng.dirichlet(np.ones(16), size=144)
        ind, joint = a.estimate(logit, par)
        np.testing.assert_allclose(
            a.mix(t, ind), a.live.soften(t, np.array(par["risk"])[a.live.bins(logit)])
        )
        np.testing.assert_allclose(a.mix(t, joint).sum(1), 1)
        np.testing.assert_array_equal(a.mask(0.44 * np.ones((2, 4))), [15, 15])
        np.testing.assert_array_equal(a.mask(0.45 * np.ones((2, 4))), [0, 0])
