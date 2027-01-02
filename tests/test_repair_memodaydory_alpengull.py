import unittest

import numpy as np
import rtm_repair_memodaydory_alpengull as x


class Action(unittest.TestCase):
    def test_prefix(self):
        a = np.random.default_rng(91599001).uniform(0.2, 0.8, (13, 81))
        for i in range(len(a)):
            w = x.h.unit((x.next_prior(a[:i]) * a[i]) @ x.operator(a[i + 1 :]))
            np.testing.assert_allclose(w, x.h.change(a, initial=x.s.a.PRIOR))
