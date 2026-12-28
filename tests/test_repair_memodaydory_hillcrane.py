import unittest

import rtm_repair_memodaydory_hillcrane as r


class Revision(unittest.TestCase):
    def test_cancellation(self):
        x = {0: 0, 3: 1, 5: 1}
        self.assertEqual(list(r.propose(x, r.index(x), 0)), [(0, 0), (3, 5)])
        self.assertFalse(list(r.propose(x, r.index(x), 2)))
