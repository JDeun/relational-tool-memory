import unittest

import numpy as np
import rtm_repair_memodaydory_willowgrovefinch as z


class Correction(unittest.TestCase):
    def test_candidates(self):
        seed = 250566001
        for board, scout, _ in z.release(seed, 4, 7):
            for q in [scout, *board.options, *board.final]:
                for mode in (0, 1):
                    self.assertEqual(
                        z.pair(q, mode),
                        tuple(z.Clock.run(q, (i, mode)) for i in range(2)),
                    )
            self.assertEqual(z.pair(scout, 0), z.pair(scout, 1))
            for q in board.options:
                self.assertEqual(z.pair(q, 0), z.pair(q, 1)[::-1])

    def test_unchanged(self):
        s = z.start()
        for n in range(24):
            s = z.advance(s, np.array([0.5, 0.5]), n)
            np.testing.assert_allclose(s, z.start())

    def test_feedback(self):
        seed = 250566001
        counts = z.m.train(seed, z.Clock)
        for k in range(8):
            state = z.validate(seed, k, counts)
            self.assertEqual(state["diag"]["revision"], 3)
            self.assertEqual(state["scores"]["direct"], state["scores"]["memory"])
