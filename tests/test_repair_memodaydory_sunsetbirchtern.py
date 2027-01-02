import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_sunsetbirchtern as x


class Choice(unittest.TestCase):
    def test_branch(self):
        first = np.array([0, 3, 1, 3])
        allowed = np.ones(4, bool)
        fee = np.full(4, 0.4)
        value = np.full((4, 3, 3), 0.6)
        value[0, 0, 1] = 0.1
        keep = x.safe_switch(first, allowed, fee, (value, np.ones(4), np.zeros(4, int)))
        self.assertFalse(keep[0])
        self.assertTrue(keep[2])

    def test_response(self):
        seed = 239956001
        job = x.environment(seed + 100, 1, 32)
        w = job.observe()
        coef = np.array([[0.3, 0.2, 0.4], [0.2, -0.1, 0.3]])
        acts = np.arange(64) % 3
        y = np.ones(64)
        use = np.ones(64, bool)
        a, _ = x.peers(w, coef, acts, y, use, True)
        y[8:10] *= -1
        b, _ = x.peers(w, coef, acts, y, use, True)
        np.testing.assert_array_equal(a[8:10], b[8:10])

    def test_study(self):
        seed = 239956001
        model = x.unpack(x.train(seed)["params"])
        for k in (0, 7):
            with patch.object(x.probes, "audit", wraps=x.probes.audit) as actual:
                r = x.trial(seed + 100 * k, k, 128, model)
                self.assertEqual(actual.call_count, len(x.CONTROLS))
                self.assertLessEqual(r["switching"][2], r["switching"][0])
