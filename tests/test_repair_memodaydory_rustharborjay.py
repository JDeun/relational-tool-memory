import unittest

import rtm_repair_memodaydory_rustharborjay as own


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(346166001, 346166002))
        self.assertLess(max(z["errors"]), 1e-10)
        for audit in z["audits"]:
            self.assertEqual(len(audit["limits"]), 8)
            for trace in audit["limits"]:
                self.assertEqual(len(trace), 20)
                for p in trace:
                    self.assertGreater(p[1], 0)
                    self.assertEqual(p[1] & p[2], p[1])
                    self.assertTrue(all(0 <= s <= 2 for s in p[6]))

    def test_control(self):
        flat = [0.25] * 4
        self.assertEqual(own.examine(flat, flat)[:4], [1] * 4)
        y, n = [0.37, 0.63, 0.0, 0.0], [0.37, 0.0, 0.63, 0.0]
        self.assertEqual(own.examine(y, n)[:3], [7] * 3)
        self.assertEqual(own.examine(n, y)[:3], [7] * 3)
        # In these integer units epsilon=1, and candidate 0 wins only at q=1/2.
        n, v = [30, 26, 36, 8], [0, 10, -10, 0]
        pts = own.partition(n, v, 1)
        self.assertEqual({k for _, k in pts}, {0, 1, 2})
        self.assertEqual([q for q, k in pts if k == 0], [0.5])
        self.assertEqual(own.feasible(n, v, 1, 0)[0], 0.5)
        self.assertEqual(set(own.feasible([30, 33, 36, 1], [0] * 4, 4, 0)), {1})
        self.assertEqual(own.feasible([49, 51, 0, 0], [-49, 49, 0, 0], 2, 0)[0], 0)
