import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_pineislegull as x


class Timing(unittest.TestCase):
    def test_worlds(self):
        self.assertEqual(x.worlds(), [[1, 1], [1, 2]])

    def test_pair_hist(self):
        p = np.array([0, 1, 0, 0])
        q = np.array([0, 0, 1, 0])
        t = [np.array([0, -1, -1, 0]), p, None, None, p, p]
        r = [np.array([-1, 0, -1, 1]), q, None, None, q, q]
        rates, hist = x.compare(t, r, p > 0, q > 0)
        self.assertEqual(rates[:6], [2, 2, 0, 0, 2, 2])
        self.assertEqual(sum(a[-1] for a in hist), 2)

    def test_protocol(self):
        seed = 233956001
        fit = x.train(seed)
        model = x.unpack(fit["params"])
        for k in (0, 6):
            z = seed + 100 * k
            with patch.object(x.probes, "audit", wraps=x.probes.audit) as actual:
                row = x.trial(z, k, 128, model)
                self.assertEqual(actual.call_count, len(x.CONTROLS))
                self.assertEqual(row["switch"][2:4], [0, 0])

    def test_lengths(self):
        seed = 233956002
        model = x.unpack(x.train(seed)["params"])
        for name in ("memory", "late", "expanded"):
            info = []
            _it, t = x.episode(seed, 0, 64, *model, name, True, trace=info)
            self.assertEqual(len(info), 10)
            self.assertEqual(len(t), 9)
            self.assertLessEqual(sum(info[7:]), t[3])
            self.assertLessEqual(info[5], info[6])
