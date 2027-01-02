import unittest

import numpy as np
import rtm_repair_memopersistcal_score as s
from rtm_repair_memoparallel_score import evaluate
from test_repair_memoparallel_score import _example


class Transfer(unittest.TestCase):
    def test_fix(self):
        z, raw = _example()
        x = s.p.policy(z)
        base = evaluate(z, raw)
        y = s.evaluate(z, x, base)
        np.testing.assert_allclose(y["summary"][:, 9:], base["summary"][:, [0, 9]])
        self.assertEqual(y["adjusted"].shape, (2, 2))
        self.assertEqual(y["againstDirect"].shape, (2, 7))
        base["preserved"][:] = False
        b = s.evaluate(z, x, base)
        self.assertFalse(b["keep"].any() or b["directPass"].any())
        base["groups"][0, 1, 0, 0] += 0.01
        with self.assertRaises(AssertionError):
            s.evaluate(z, x, base)
