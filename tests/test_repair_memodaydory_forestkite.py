import unittest

import numpy as np
import rtm_repair_memodaydory_forestkite as t


class Audit(unittest.TestCase):
    def test_bits(self):
        a = np.array([[0.0], [1.0], [2.0]])
        b = np.array([[-0.0], [1.0], [3.0]])
        np.testing.assert_array_equal(t.identical([a], [b]), [False, True, False])

    def test_retract(self):
        rng = np.random.default_rng(86109)
        (fields, _), _ = t.g.generate(rng, t.g.ENV[-1])
        rev = t.g.f.edit(fields, 1)
        self.assertFalse(np.array_equal(fields[-1], rev[-1]))
        np.testing.assert_array_equal(fields[-1], t.g.f.edit(rev, 1)[-1])
