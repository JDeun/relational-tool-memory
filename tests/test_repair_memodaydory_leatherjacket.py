import unittest

import numpy as np
import rtm_repair_memodaydory_leatherjacket as m


class Test(unittest.TestCase):
    def test_reversal(self):
        p = m.normalize(np.arange(1, 9))
        self.assertTrue(np.array_equal(p, p[m.REVERSE][m.REVERSE]))
        a = m.likelihood(m.HISTORIES, m.BLIND)
        b = a[:, :8] + a[:, 8:]
        np.testing.assert_array_equal(b, b[:, m.REVERSE])
        g = m.likelihood(m.HISTORIES, m.ARCHIVE)
        self.assertEqual(np.linalg.matrix_rank(g[:, :8] + g[:, 8:]), 8)

    def test_clocks(self):
        env = m.schedule(9200000, 1)[0]["base"]
        x = m.run(np.ones(8) / 8, env, 7, 11)
        self.assertEqual(x["metrics"]["stop"]["all"]["probes"], 0)
        self.assertEqual(x["metrics"]["tool_only"]["all"]["reference"], 0)

    def test_single_query(self):
        d = m.Device(np.array([0, 3, 5]), 9200050)
        answer = d.ask(np.array([-1, 2, 3]))
        self.assertEqual(int(answer[0]), 0)
        with self.assertRaises(ValueError):
            d.ask(np.array([2, 2, 2]))

    def test_reject_tie(self):
        belief = np.zeros((1, 16))
        belief[0, m.CURRENT == 1] = 0.75 / 8
        belief[0, m.CURRENT == -1] = 0.25 / 8
        self.assertEqual(m.stop(belief)[0][0], 0)
