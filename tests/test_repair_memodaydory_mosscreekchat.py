import unittest

import numpy as np
import rtm_repair_memodaydory_mosscreekchat as b


class Impact(unittest.TestCase):
    def test_spread(self):
        k = [(1, 2, 3), None, (1, 2, 3), (3, 2, 4)]
        np.testing.assert_array_equal(b.spread([2, 0, 3, 1], k), [2, 3, 0, 1])

    def test_exact(self):
        s = 231156001
        book = b.Archive(s, 0)
        R, _, M, _, ask, _ = book.device(s, 0, True)
        log = b.Ledger(R, M, b.agent.u.collect(s, R, ask, 768, 6))
        idx = book.suspect[:80]
        route = {}
        _, changed, terms, _ = b.bounded(log, idx, route=route)
        self.assertEqual(set(route), set(np.flatnonzero(changed | (terms > 0))))
        for a, c in zip(b.bounded(log, idx), b.influence(log, idx, True), strict=True):
            np.testing.assert_array_equal(a, c)

        for left, right in zip(
            b.joint(log, idx[:16]), b.joint(log, idx[:16], True), strict=True
        ):
            np.testing.assert_array_equal(left, right)

    def test_restore(self):
        s = 231156002
        q = b.trial(s, 0, b.core.a.c.fit(s + 50), b.core.sensor.learn(s), 64)
        self.assertEqual(q["scores"]["protected"], q["scores"]["checked"])
        self.assertEqual(q["scores"]["dirty"], q["scores"]["undo"])
        self.assertEqual(len(q["info"]["audit"]), 15)
        self.assertEqual(q["info"]["opstats"][-1] >= 32, True)
        self.assertEqual(len(q["info"]["unseen"]), 92)
        self.assertEqual(len(q["info"]["phases"]), 17)
        self.assertEqual(len(q["info"]["pairs"]), 5)
        self.assertEqual(len(q["info"]["follow"]), 21)
        self.assertEqual(q["info"]["bounds"][::4], [224, 216, 208])
        self.assertEqual(q["info"]["follow"][14:16], q["info"]["follow"][:2])
        self.assertEqual(q["info"]["follow"][7], q["info"]["follow"][9])
        self.assertGreaterEqual(q["info"]["opstats"][-1], 32)

    def test_batches(self):
        s = 231156003
        book = b.Archive(s, 0)
        R, _, M, _, ask, _ = book.device(s, 0, True)
        ev = b.agent.u.collect(s, R, ask, 768, 6)
        from rtm_repair_memodaydory_granitepondtern import observations

        R1, F1, M1, _, ask1, _ = b.agent.device(s, 0)
        obs, _, _ = observations(s, R1, ask1)
        seq = b.order(s, book.suspect)
        for mode in ("influence", "opposite", "rank"):
            book.reads = {}
            idx, _, _, _, _, _ = b.sequence_review(
                book,
                R,
                M,
                ev,
                seq,
                mode,
                (R1, F1, M1, obs),
                b.views(s, 0, R1),
                check=True,
            )
            self.assertEqual(len(idx), 64)
            self.assertEqual(sum(book.reads.values()), 64)
            with self.assertRaises(AssertionError):
                book.open_view("step2", seq[:16])
