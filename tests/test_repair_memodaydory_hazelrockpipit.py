import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_hazelrockpipit as x


class Direction(unittest.TestCase):
    def test_two_hypotheses(self):
        p = 0.5
        q = np.array([[0.9, 0.1], [0.1, 0.9]])

        def top(z):
            return (np.array([z, 1 - z]) @ q).argmax()

        self.assertEqual(top(x.posterior(p, 0.8, 0.2)), 0)
        self.assertEqual(top(x.posterior(p, 0.2, 0.8)), 1)
        self.assertEqual(x.posterior(p, 0.3, 0.3), p)
        self.assertEqual(top(x.posterior(p, 0.3, 0.3)), top(p))

    def test_consistent(self):
        seed = 235956001
        model = x.unpack(x.train(seed)["params"])
        for k in (0, 7):
            with patch.object(x.probes, "audit", wraps=x.probes.audit) as actual:
                row = x.trial(seed + 100 * k, k, 128, model)
                self.assertEqual(actual.call_count, len(x.CONTROLS))
            a = row["counts"]
            self.assertEqual(a[0], sum(a[1:5]))
            self.assertEqual(a[5], sum(a[21:24]))

    def test_cost(self):
        seed = 235956002
        model = x.unpack(x.train(seed)["params"])
        for arm in ("expanded", "type", "mask", "memory"):
            diag = []
            _item, t = x.episode(seed, 0, 64, *model, arm, True, trace=diag)
            self.assertEqual(len(diag), 10)
            self.assertEqual(len(t), 9)
            self.assertLessEqual(diag[5], diag[6])
