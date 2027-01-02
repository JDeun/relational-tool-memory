import unittest

import numpy as np
import rtm_repair_memodaydory_pearlskua as x


class Timing(unittest.TestCase):
    def test_orders(self):
        rng = np.random.default_rng(79399011)
        for i in range(x.NENV):
            x.audit(rng, 16, i)

    def test_mask(self):
        dev = x.draw(np.random.default_rng(79399012), 24, 7)
        ids = np.arange(24) % 8
        new = dev.w.sensor.copy()
        new[:, 7:] *= -1
        changed = dev._replace(w=dev.w._replace(sensor=new))
        np.testing.assert_array_equal(x.prefix(dev), x.prefix(changed))
        np.testing.assert_array_equal(x.execute(dev, ids), -x.execute(changed, ids))
