import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_mistleaflark as h


class TestLedger(unittest.TestCase):
    def test_cert(self):
        mat = np.array([[0.2, 0.3, 0, 0], [0.3, 0.2, 0, 0]])
        pool = np.zeros((8, 8))
        pool[:4, :4] = pool[4:, :4] = np.eye(4)
        self.assertIsNone(h.certify(mat, pool, 0.04, 0.96))
        self.assertEqual(h.certify(mat, pool, 0.6, 0.9), 0)
        with patch.object(h.t, "advance", side_effect=AssertionError):
            h.route([(mat, pool, 1)] * 5, [(np.eye(8)[0], None, None)] * 5, 0)

    def test_replay(self):
        seed = 253366001
        trace = h.f.collect(seed, 4, 7, h.m.train(seed, h.z.Clock))
        stream = h.encode(trace)
        coef = np.array([0.1, 0.6, 0.2, 1.5])
        fast = h.model(stream, coef, "normal")
        rows = h.route(stream, fast, 1)
        oracle = h.exact(stream)
        self.assertEqual([r[0] for r in rows], [r[0] for r in oracle])
        self.assertEqual(
            sum(q[3] for q in rows), max([0] + [i for i, u in enumerate(rows) if u[2]])
        )
        h.audit(stream, coef, 1, fast, rows)
        self.assertTrue(
            all(len(s.calls["same"]) == 2 and not s.done for _, s, *_ in trace)
        )
