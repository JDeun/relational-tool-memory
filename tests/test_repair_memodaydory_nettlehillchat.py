import unittest

import numpy as np
import rtm_repair_memodaydory_nettlehillchat as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(192756001)
        for k in range(8):
            m.trial(192756001 + 100 * k, k, trained, 32)

    def test_exact_tie(self):
        self.assertFalse(
            m.signed.safe(np.ones((2, 3)), np.zeros(2), np.ones(3), np.zeros(3)).any()
        )
