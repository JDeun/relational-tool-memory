import unittest

import numpy as np
import rtm_repair_memodaydory_silverheathauk as b


class Impact(unittest.TestCase):
    def test_exact(self):
        s = 223156001
        book = b.Archive(s, 0)
        R, _, M, _, ask, _ = book.device(s, 0, True)
        log = b.Ledger(R, M, b.agent.u.collect(s, R, ask, 768, 6))
        idx = book.suspect[:80]
        for a, c in zip(
            b.influence(log, idx), b.influence(log, idx, True), strict=True
        ):
            np.testing.assert_array_equal(a, c)

    def test_restore(self):
        s = 223156002
        q = b.trial(s, 0, b.core.a.c.fit(s + 50), b.core.sensor.learn(s), 64)
        self.assertEqual(q["scores"]["protected"], q["scores"]["checked"])
        self.assertEqual(q["scores"]["dirty"], q["scores"]["undo"])
        self.assertEqual(len(q["info"]["audit"]), 15)
        self.assertEqual(q["info"]["opstats"][-1] >= 32, True)
        self.assertEqual(len(q["info"]["unseen"]), 92)
