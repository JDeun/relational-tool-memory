import unittest

import rtm_repair_memodaydory_savannahfinch as s


class Shared(unittest.TestCase):
    def test_normalized(self):
        for a in (True, False):
            self.assertEqual(sum(sum(s.likelihood(x, a)) for x in s.BITS), 1)

    def test_marginal(self):
        self.assertEqual(
            s.likelihood((0, -1, -1), True), s.likelihood((0, -1, -1), False)
        )

    def test_unsupported(self):
        self.assertEqual(s.optimal((1, 1, 1), True)[1], "hold")
