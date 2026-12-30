import unittest

import numpy as np
import rtm_repair_memodaydory_ashpointlark as a

SEED = 243956001


class Recovery(unittest.TestCase):
    def test_balance(self):
        for z in (0, 1):
            states = [a.assignment(SEED + 100 * k, k) for k in range(z, 8, 2)]
            self.assertEqual(sorted(a.MODES[states].tolist()), list(range(4)))
            self.assertEqual(sorted(a.SOURCES[states].tolist()), list(range(4)))

    def test_evidence(self):
        hi = (np.ones(2) * 0.1, np.full((3, 2), 0.5), np.full((3, 2), 0.1))
        lo = (-hi[0], hi[1], hi[2])
        for sign in (a.FRONT, a.BACK):
            log, n = a.ledger(
                hi, lo, np.array([0, 0]), np.array([1.0, -1.0]), sign, True
            )
            self.assertEqual(n, [2, 0, 0])
            self.assertTrue((log[1:] == 0).all())
            p = a.distribution(log.sum(0), "memory")
            self.assertAlmostEqual(float(p[:, 1].sum()), float(p[:, 7].sum()))
            self.assertTrue((a.information(hi, lo, np.arange(2), p) > 0).all())
            q, _ = a.ledger(hi, lo, np.array([0, 3]), np.array([1.0, 0.0]), sign, True)
            self.assertAlmostEqual(
                np.exp(q[0, 0, 7] - q[0, 0, 1]), 3.0 if sign is a.BACK else 1.0
            )

    def test_instrument(self):
        class Job:
            def ask(self, value):
                return np.where(value < 3, 1.0, 0.0)

        for k in range(8):
            s = SEED + 100 * k
            code = a.assignment(s, k)
            ask = a.instrument(Job(), s, k, 32)
            act = np.full(32, max(0, a.SOURCES[code] - 1))
            front = np.arange(32) // 2 % 2 == 0
            out = ask(act)
            np.testing.assert_array_equal(
                out, ask(np.where(front, act, 3)) + ask(np.where(front, 3, act))
            )
            if a.MODES[code] == 3:
                np.testing.assert_array_equal(out, np.where(front, -1.0, 1.0))

    def test_trial(self):
        model = a.unpack(a.train(SEED)["params"])
        for k in (0, 1):
            row = a.trial(SEED + 100 * k, k, 64, model)
            self.assertEqual(row["paths"]["memory"], row["paths"]["direct"])
            self.assertLessEqual(
                max(row["diagnostic"]["roundrobin"][3])
                - min(row["diagnostic"]["roundrobin"][3]),
                1,
            )
