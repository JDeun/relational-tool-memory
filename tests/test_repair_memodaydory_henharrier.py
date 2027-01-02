import unittest

import rtm_repair_memodaydory_henharrier as h


class Distinct(unittest.TestCase):
    def test_last(self):
        plan = h.d.Plan(n=2, schedule=(2,))
        x = h.alternatives(plan, ((1, 0), (-1, 0)))
        self.assertEqual(len({s for _, _, s in x}), 2)
        self.assertEqual({a[-1] for _, a, _ in x}, {1, -1})

    def test_known(self):
        plan = h.d.Plan(n=2, schedule=(2,))
        self.assertEqual(len(h.alternatives(plan, ((1, 0), (-1, 1)))), 1)
        self.assertEqual(h.recover(plan, None)["all"], "1")
