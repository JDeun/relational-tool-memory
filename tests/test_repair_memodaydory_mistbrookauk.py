import unittest

import rtm_repair_memodaydory_mistbrookauk as r
import rtm_repair_memodaydory_seafieldtern as f


class Replication(unittest.TestCase):
    def test_assignment(self):
        for k in range(8):
            self.assertEqual(sum(f.assignment(r.SEEDS[0], k)), 4)

    def test_continuation(self):
        seed = 292166001
        coef = r.m.fit(seed + 50000, 1)[1]
        d = f.run(seed, 6, "switch", True, coef, True)
        self.assertEqual(set(d["curves"]), {"memory", "instant", "low", "greedy"})
        self.assertEqual(d["scores"]["direct"], d["scores"]["memory"])
        self.assertEqual(d["scores"]["oracle"][:3], d["scores"]["invert"][:3])
        self.assertEqual([len(v) for v in d["curves"].values()], [21] * 4)
