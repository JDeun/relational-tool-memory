"""Hand checks for COQUETTE with one or two nonzero latent states."""

import unittest

import rtm_repair_memodaydory_coquette as c


def pair(positive, negative):
    return tuple(
        {(1, 1, 1, 1): positive, (-1, 1, 1, 1): negative}.get(state, 0)
        for state in c.STATES
    )


class CoquetteTests(unittest.TestCase):
    def test_unlinked(self):
        self.assertEqual(
            c.signals(-1, -1, 1, 0), {"N": 0, "E": -1, "G": 1, "L": -1, "V": -1}
        )
        self.assertEqual(c.predict(pair(1, 1)), (1, 1))

    def test_one_purchase(self):
        w = pair(1, 1)
        best = c.adaptive(w, 1, c.ACTIONS)
        self.assertEqual(best, c.Outcome(50, (64, 0, 0, 0, 0), "N"))
        self.assertEqual(c.batch(w, 1), best)
        costly = c.adaptive(w, 1, "V")
        self.assertEqual(costly.hits, best.hits)
        self.assertEqual(costly.price_units, 3 * 64)

    def test_stop_tie(self):
        w = pair(49, 15)
        self.assertEqual(c.fixed(w, 1, "N").value, c.stop(w, 1).value)
        self.assertEqual(c.adaptive(w, 1, c.ACTIONS).first, "stop")
        self.assertEqual(c.batch(w, 1).first, "stop")

    def test_repeated_purchases(self):
        w = pair(1, 1)
        result = c.fixed(w, 2, "NN")
        self.assertEqual(result.hits, 50 * 32)
        self.assertEqual(result.counts, (4 * 32**2, 0, 0, 0, 0))
        self.assertEqual(c.fixed(w, 2, "NV").value, c.fixed(w, 2, "VN").value)
