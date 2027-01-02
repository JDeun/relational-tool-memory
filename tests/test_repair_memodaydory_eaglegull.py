import unittest

import numpy as np
import rtm_repair_memodaydory_eaglegull as t


class Restore(unittest.TestCase):
    def test_unread(self):
        p = t.State(2, 0, b"", b"", (), ())
        self.assertIs(t.read(None, None, None, p, 2), p)

    def test_record(self):
        class Net:
            def layer(self, x, i):
                return x

        rng = np.random.default_rng(88450)
        params = [
            t.f.vec(rng.normal(size=s))
            for s in [(8, 8)] * 3 + [(4, 8), (20, 8), (8, 4), (4,)]
        ]
        model = t.h.fit(rng, 24), t.f.backbone(Net()), {"split": params}
        for i in (0, 7):
            out = t.single(model, rng, 0, i)
            if not i:
                self.assertTrue(out[0])
