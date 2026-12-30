import unittest

import numpy as np
import rtm_repair_memodaydory_oakbaymartin as b

SEED = 245166001


class Write(unittest.TestCase):
    def test_log(self):
        x = np.linspace(-0.25, 0.25, 150).reshape(3, 5, 10)
        z = np.zeros((5, 10))
        for arm in ("memory", "direct", "external"):
            state = b.State(z, arm, True)
            for mask in ([True, False, True], [False] * 3):
                state.write(x, np.array(mask), lambda log: np.array([np.argmax(log)]))
            np.testing.assert_allclose(state.log, x[0] + x[2], atol=1e-14)
            self.assertEqual(state.count, [3, 2, 3, 0])

    def test_gate(self):
        pos = (np.zeros(5), np.ones((3, 5)) * 0.25, np.zeros((3, 5)))
        neg = (pos[0], -pos[1], pos[2])
        post = np.full((5, 10), 1.0 / 50)
        y = np.ones(5)
        for n in (0, 5):
            act = np.where(np.arange(5) < n, 1, 3)
            gate = np.zeros(23)
            keep = b.retain(pos, neg, post, act, y, gate)
            self.assertEqual(len(keep), n)
            self.assertFalse(keep.any())
            gate[0] = 1.0
            self.assertTrue(b.retain(pos, neg, post, act, y, gate).all())

    def test_trial(self):
        model = b.a.unpack(b.a.train(SEED)["params"])
        coef, gate, report = b.develop(SEED, model)
        self.assertGreater(report[-1][0], 0)
        for k in (0, 1):
            row = b.r.trial(
                SEED + 100 * k,
                k,
                64,
                (*model, coef, gate),
                b.CONTROLS,
                b.episode,
                b.shifted,
                75,
            )
            self.assertEqual(row["paths"]["memory"], row["paths"]["external"])
            mem = row["diagnostic"]["memory"][-1]
            self.assertLessEqual(mem[2], mem[15])
            self.assertEqual(row["diagnostic"]["always"][-1][2], mem[15])
            self.assertEqual(row["switches"]["always"][2:5], [0, 0, 0])
