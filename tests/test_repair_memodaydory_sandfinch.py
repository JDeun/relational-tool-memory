import unittest

import numpy as np
import rtm_repair_memodaydory_sandfinch as t


class Slots(unittest.TestCase):
    def test_no_answers_in_history(self):
        b, _ = t.batch(np.random.default_rng(959412), 12)
        h = b.ledger
        self.assertEqual(t.encode(h).shape, (48, 4, 18))
        self.assertTrue((h.confirmed[~h.mask] == -1).all())
        swap = h._replace(confirmed=np.where(h.mask[:, :, None], h.confirmed, 1))
        np.testing.assert_array_equal(t.encode(h), t.encode(swap))
        np.testing.assert_array_equal(t.r.slot(b.query), np.tile(np.arange(4), 12))
