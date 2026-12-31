import unittest

import numpy as np
import rtm_repair_memodaydory_wheatfieldchat as y


class Calendar(unittest.TestCase):
    def test_mode(self):
        rng = np.random.default_rng(264366001)
        for style in (0, 1):
            q = y.query(rng, 1, style)
            for i in (0, 1):
                for mode in (0, 1):
                    self.assertEqual(y.ReadOnly.run(q, (i, mode)), y.z.pair(q, 0)[i])
            q = y.g.option(rng, 1, style, 1)
            self.assertNotEqual(y.ReadOnly.run(q, (0, 0)), y.ReadOnly.run(q, (0, 1)))

    def test_map(self):
        event = next(y.release(264366001, 4, 3))
        out, pool = y.output_map(event[0])
        self.assertEqual(len(out), 4)
        np.testing.assert_array_equal(pool[:4], pool[4:])
        self.assertFalse(event[2].calls)
