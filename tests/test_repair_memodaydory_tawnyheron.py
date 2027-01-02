import unittest

import numpy as np
import rtm_repair_memodaydory_tawnyheron as q


class Transfer(unittest.TestCase):
    def test_no_target(self):
        rng = np.random.default_rng(83399001)
        net = q.d.train(rng)
        past = q.c.draw(rng, 48, 3)
        _, ledger = q.logbook(past, rng)
        a = q.weights([net] * 3, past.history, ledger)
        for w in a.values():
            np.testing.assert_allclose(w, [0.5, 0.25, 0.25])

    def test_prefix(self):
        rng = np.random.default_rng(83399002)
        net = q.d.train(rng)
        models = [q.h.shift(net, r) for r in q.h.maps(net)]
        dev = q.c.draw(rng, 48, 2)
        _, ledger = q.logbook(dev, rng)
        a = q.weights(models, dev.history, ledger)
        y = ledger[1].copy()
        y[6:] = -y[6:]
        b = q.weights(models, dev.history, (ledger[0], y, *ledger[2:]))
        for k in ("bare6", "time6", "all6"):
            np.testing.assert_array_equal(a[k], b[k])
