"""Control the information available to the eighth-query policy."""

import unittest

import numpy as np
import rtm_repair_memodayeighthvalue_fit as m
from rtm_repair_memodayeighthvalue_measure import live


class EighthValue(unittest.TestCase):
    def test_first_replies_only(self):
        # Exactly one inconsistent vote under either balanced partition.
        masks = np.tile(np.arange(32) % 2 == 0, (2, 1))
        total = np.stack((-np.ones(32, int), np.ones(32, int)))
        route = np.arange(64).reshape(32, 2)

        class Fake:
            def __init__(self, last):
                self.last = last
                self.calls = []

            def execute(self, sql, params):
                self.calls.append(tuple(params))
                return self

            def fetchall(self):
                return [(j, int(j != 1)) for j in range(7)]

            def fetchone(self):
                return (self.last,)

        a, b = Fake(0), Fake(1)

        def run(db, value):
            return live(db, route, total, np.arange(32), masks, np.full(16, value))

        x, y = run(a, 1), run(b, 1)
        self.assertEqual(a.calls, b.calls)
        self.assertEqual([len(c) for c in a.calls], [14, 3])
        self.assertEqual(x[0], 1)
        self.assertEqual(y[0], 1)
        self.assertFalse(np.array_equal(x[2], y[2]))
        self.assertEqual(run(Fake(0), 0)[0], 7)

    def test_retracted_predictions(self):
        s = m.read(9399)
        self.assertTrue(s["reproduced"])
        self.assertEqual(s["modelHits"].shape, (2, 3, 128, 6, 5, 3))
        np.testing.assert_array_equal(
            s["modelHits"][:, :, :, :, 1], s["modelHits"][:, :, :, :, 4]
        )
        np.testing.assert_array_equal(
            m.read(9397)["last"][:, :, 1], m.read(9397)["last"][:, :, 2]
        )
