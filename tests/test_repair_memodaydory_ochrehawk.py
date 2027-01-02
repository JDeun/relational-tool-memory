import unittest

import numpy as np
import rtm_repair_memodaydory_ochrehawk as h


class Choice(unittest.TestCase):
    def test_branch(self):
        par = {"threshold": 0.4, "rule": "up", "best": "hh", "eh_rate": 0.625}
        a = np.array([0.1, 0.4, 0.3, 0.2])
        self.assertEqual(h.choose(a, par, "memory"), "he")
        self.assertEqual(h.choose(a, par, "swapped"), "eh")
        self.assertEqual(h.choose(a, par, "random", 0.625), "he")
        self.assertEqual(h.choose(a, par, "random", 0.624), "eh")
        self.assertEqual(h.choose(a, par, "best"), "hh")
        par["rule"] = "down"
        self.assertEqual(h.choose(a, par, "memory"), "eh")
        self.assertEqual(h.choose(a, par, "external"), "eh")
        self.assertEqual(h.choose(a, par, "swapped"), "he")
        self.assertEqual(len(set(h.ARMS)), 24)

    def test_state(self):
        a = np.array([0.2, 0.1, 0.15, 0.55])
        par = {"threshold": 0.4, "rule": "up"}
        self.assertEqual(h.choose(a, par, "memory"), "eh")
        z = np.ones(4)
        trace = h.next_odds(h.encode(a), (z, a, 0.2, (3, 1.5), "quarter"))
        b = h.decode(trace)
        np.testing.assert_allclose(b, [0.31, 0.1, 0.15, 0.44])
        np.testing.assert_equal(
            h.next_odds(trace, (None, a, 0.2, None, "plain")), trace
        )
        self.assertEqual(h.choose(b, par, "memory"), "eh")

    def test_plain(self):
        x = np.full(4, 0.25)
        r = h.encode(x)
        np.testing.assert_allclose(
            h.next_odds(r, (np.ones(4), x, 0.2, None, "plain")), r
        )

    def test_evidence(self):
        w = np.full(4, 0.25)
        z = np.ones(4)
        for ratio, gamma in (
            (0.999, 0.0),
            (1.0, 0.0),
            (1.04, 1 - 1 / 1.04**4),
            (2.0, 0.75),
        ):
            self.assertAlmostEqual(h.strength((1, ratio), z, w), gamma)
            state = h.decode(
                h.next_odds(h.encode(w), (z, w, 0.2, (1, ratio), "memory"))
            )
            np.testing.assert_allclose(
                state, [0.25 + 0.2 * gamma, 0.25 - 0.2 * gamma, 0.25, 0.25]
            )
        self.assertEqual(h.strength((1, 2.0), None, w), 0.0)

    def test_paired(self):
        class Counter:
            def random(self, n):
                return np.arange(n)

        self.assertEqual(h.schedule(Counter()), (0, 1, 2, 3, 4, 5, 5, 6, 6))
        self.assertEqual(len(h.ARMS), len(set(h.ARMS)))
