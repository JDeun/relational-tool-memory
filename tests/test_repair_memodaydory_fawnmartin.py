import unittest

import numpy as np
import rtm_repair_memodaydory_fawnmartin as t


class Frozen(unittest.TestCase):
    def test_without_measurement(self):
        class Net:
            def layer(self, x, i):
                return x

        rng = np.random.default_rng(88708)
        m, o, r, b = t.s.train(rng, n=24)
        p, l = t.d.decode(m, o)
        v = [
            t.f.vec(rng.normal(size=shape))
            for shape in [(8, 8)] * 3 + [(4, 8), (r[0].shape[1], 8), (8, 1)]
        ]
        model = (m, b, t.f.backbone(Net()), dict.fromkeys([*t.MODES, "output"], v))
        a = t.policies(model, o, p, l)
        np.testing.assert_array_equal(a["pair"], a["split_off"])
        np.testing.assert_array_equal(a["early"], a["recurrent"])
