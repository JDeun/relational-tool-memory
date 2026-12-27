import unittest

import rtm_repair_memodaydory_rockthrush as r


class Ledger(unittest.TestCase):
    def test_no_change(self):
        plan = r.d.Plan(n=3)
        q = r.compare(plan, None)
        self.assertEqual(q["different"], "0")
        self.assertEqual(q["fixed"], q["clean"])

    def test_actions(self):
        plan = r.d.Plan(n=3, schedule=(1, 3))
        self.assertEqual(r.compare(plan, 0)["missing"], "0")
