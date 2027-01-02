import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_alderbrooksnipe as b


class Evidence(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(set(b.schedule())), 42)
        self.assertEqual(len(list(b.schedule())), 42)

    def test_bayes(self):
        first = (3, np.array([0, 5]))
        sup = np.unique(b.inferred.hypotheses(first)[0])
        feat = SimpleNamespace(rhs=np.zeros(37 * 42), diag=4.0)
        for i in [None, sup[0], next(j for j in range(37 * 42) if j not in sup)]:
            feat.rhs.fill(0.0)
            if i is not None:
                feat.rhs[i] = 6.0
            q = b.evidence(feat, first, "memory")
            self.assertEqual(q, b.evidence(feat, first, "expanded"))
            self.assertEqual(np.sign(q), 0 if i is None else (-1 if i in sup else 1))

    def test_execution(self):
        seed = 232166001
        with patch.object(b, "execute", wraps=b.execute) as fun:
            b.collect(seed, 0, "memory", [], np.array([0.5, 0.5]))
            self.assertEqual(fun.call_count, 1)

    def test_equal(self):
        seed = 232166002
        model = b.unpack(b.a.train(seed)["params"])
        for k, n in ((0, 32), (4, 256), (7, 1024)):
            rows = {}
            for arm in b.ARMS:
                rec = []
                it, parts = b.episode(
                    seed + 100 * k, k, n, *model, arm, True, trace=rec
                )
                rows[arm] = it
                self.assertEqual(len(parts), 9)
                self.assertLessEqual(rec[5], rec[6])
                self.assertEqual(rec[6], 24 * it[1][4])
                if arm == "expanded":
                    self.assertEqual(rec[6], rec[5])
            self.assertEqual(rows["memory"], rows["expanded"])
            self.assertEqual(rows["memory"], rows["direct"])
            self.assertEqual(rows["memory"], rows["external"])
        b.trial(seed, 0, 64, model)

    def test_training(self):
        seed = 232166003
        base = b.a.train(seed, True)
        self.assertEqual(base["quality"], [])
        self.assertEqual(base["params"][-1], [])
