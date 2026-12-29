import unittest

import numpy as np
import rtm_repair_memodaydory_juniperplover as c


class TestAllocation(unittest.TestCase):
    def setUp(self):
        self.p = c.fit.Params()
        self.t = c.Tool(np.random.default_rng(150546001), (130, 2), self.p, c.fit.STEPS)

    def test_three_steps(self):
        for w in (c.MIX, c.STICK):
            bank = c.compile_bank(self.p, w, 3)
            log, x = c.execute(self.t, bank)
            np.testing.assert_array_equal(x, c.address(log))
            np.testing.assert_allclose(
                bank.read[x], c.direct(log, self.p, w), atol=1.0e-14, rtol=0
            )
            self.assertTrue(np.all(bank.gain[0][0, :2] > 0))
            self.assertEqual(bank.read.size, 7**3)

    def test_six_steps(self):
        bank = c.compile_bank(self.p)
        single = c.compile_bank(self.p, c.STICK)
        r = c.trial(150546002, self.p, self.p, bank, single, 180)
        self.assertEqual(r["scores"]["external"]["hits"], r["scores"]["memory"]["hits"])
        self.assertEqual(r["calls"], 5 * 180 * 6)

    def test_information(self):
        for a, b in [(0, 0), (1, 1)]:
            k = c.kernel(self.p)
            np.testing.assert_allclose(k[a], k[a + 3] + k[b + 5])

    def test_indifferent(self):
        bank = c.compile_bank(c.fit.Params(delta=0.5), length=2)
        np.testing.assert_allclose(bank.gain[1], 0, atol=1.0e-20)
        np.testing.assert_allclose(bank.read, 0.5)

    def test_tie(self):
        x = np.zeros((2, 2), int)
        obs = np.full_like(x, 2)
        coin = np.array([0, 1], bool)
        np.testing.assert_array_equal(
            c.choose(np.zeros((1, 3)), x, obs, coin, "best"), coin
        )

    def test_capacity(self):
        x = c.compile_bank(self.p, length=3)
        for mode in ["best", "random", "agree", "reverse"]:
            before = self.t.calls
            c.execute(self.t, x, mode)
            self.assertEqual(self.t.calls - before, 3 * 130)

    def test_silence(self):
        x = c.compile_bank(self.p, length=2)
        hist, _i = c.execute(self.t, x)
        other = tuple(y._replace(reply=~y.reply) for y in hist)
        np.testing.assert_array_equal(c.address(hist, True), c.address(other, True))

    def test_limit(self):
        self.assertRaises(ValueError, c.compile_bank, self.p, c.MIX, 7)
