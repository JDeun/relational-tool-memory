import unittest

import numpy as np
import rtm_repair_memodaydory_sandharborchat as t


class Value(unittest.TestCase):
    def test_variance(self):
        self.assertEqual(t.example(), [["9/64", "0"], ["1/11", "1/24"]])

    def test_action(self):
        C = np.array([[0.4, 0.6]])
        D = np.array([[[0.3, -0.2], [0.1, 0.15]]])
        t.close(t.bonus(C, D), [[0.15, 0.0]])

    def test_factor(self):
        p = t.m.Memory(np.zeros((5, 10))).mass()
        for j in (1, 2):
            q = t.joint(p, j)
            t.close(q.sum(-1), np.broadcast_to(t.mass(p, j)[:, None], (6, 6, 5, 3)))
            t.close(q.sum(-2), np.broadcast_to(t.mass(p, j + 1)[None], (6, 6, 5, 3)))

    def test_repair(self):
        seed = 247366001
        model = t.m.fit(seed)
        blocks = [
            t.collect(seed + 100 * k + off, k, model[k], off >= 70)
            for k in (1, 2)
            for off in (60, 70)
        ]
        policy, q = t.train(blocks)
        self.assertGreater(q[0], 0)
        for k in (0, 3):
            row = t.validate(seed + 100 * k + 85, k, model[k], True, policy)
            self.assertEqual(row["edits"], 1)
            self.assertEqual(
                row["scores"]["plan"][1:], row["scores"]["plan_direct"][1:]
            )
