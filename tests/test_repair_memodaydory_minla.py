import unittest

import rtm_repair_memodaydory_minla as m


class Moments(unittest.TestCase):
    def test_independent(self):
        w = m.b.prior(3, -2, 3)
        counts = m.marginal(w)
        self.assertEqual([i * sum(counts) for i in w], [j * sum(w) for j in counts])
        for j, n in enumerate(m.b.values(w, m.b.STRENGTH[0])):
            self.assertEqual(m.realized(w, w, m.b.STRENGTH[0], j), n)
