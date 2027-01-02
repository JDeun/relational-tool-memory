import unittest

import numpy as np
import rtm_repair_memodaydory_pipitjay as p


class Shrink(unittest.TestCase):
    def test_local(self):
        rng = np.random.default_rng(991387)
        w = p.h.draw(rng, 24, 7)
        param = p.o.a.params()
        first = p.data(w, param)[0]
        models = {k: rng.normal(size=x.shape[1]) for k, x in first.items()}
        _, levels = p.predict(w, param, models)
        self.assertEqual(np.ptp(levels["device"], axis=1).sum(), 0.0)
        other = w._replace(slot=(w.slot + 1) % 4, task=(w.task + 1) % 3)
        for k, x in p.data(other, param)[0].items():
            np.testing.assert_array_equal(x, first[k])

    def test_no_signal(self):
        z = np.zeros((8, 8, 4, 3))
        state = np.ones((8, 4)) * 0.25
        self.assertTrue((p.design(z, state, state)["local"][:, 4:] == 0).all())
