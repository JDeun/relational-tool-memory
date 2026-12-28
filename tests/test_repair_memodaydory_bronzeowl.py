import unittest

import numpy as np
import rtm_repair_memodaydory_bronzeowl as h


class Delay(unittest.TestCase):
    def test_partition(self):
        rng = np.random.default_rng(86199001)
        net = h.p.train(rng)
        r, _, _ = h.acquire(rng, 1)
        r = r._replace(y=r.y * 0)
        late = np.ones(24, bool)
        plus = np.ones(24, int)
        one = h.event(net, r, late, plus, "final")
        two = h.event(net, r, late, -plus, "final")
        never = h.event(net, r, ~late, 0 * plus, "final")
        np.testing.assert_allclose(one + two, h.event(net, r, late, plus, "timing"))
        np.testing.assert_allclose(
            one + two + never, h.event(net, r, late, plus, "timeout")
        )

    def test_paths(self):
        rng = np.random.default_rng(86199002)
        record = np.log(rng.uniform(0.01, 0.9, size=(48, 3)))
        np.testing.assert_allclose(
            h.direct(record), h.m.update(record[:24], record[24:])
        )
