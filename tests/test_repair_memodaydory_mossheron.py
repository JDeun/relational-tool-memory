import unittest

import numpy as np
import rtm_repair_memodaydory_kestrelowl as exact
import rtm_repair_memodaydory_mossheron as h


class Switch(unittest.TestCase):
    def test_do(self):
        for k in range(1, 5):
            for s, u, r, b in exact.product(exact.SIG, repeat=4):
                for cmd in range(5):
                    op = cmd if cmd <= 2 else cmd - 2
                    result = h.execute(
                        np.array(k), s, u, r, op, b if cmd <= 2 else None
                    )
                    self.assertEqual(
                        tuple(result.tolist()), exact.run(k, s, u, r, cmd, b)
                    )

    def test_mask(self):
        w = h.draw(np.random.default_rng(991001), 32, 4)
        for op in (0, 1, 2):
            log = h.record(w, np.full_like(w.action, op), 2)
            self.assertFalse(log.right.any())
        h.audit(w, 4)
