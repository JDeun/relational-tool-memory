import unittest

import numpy as np
import rtm_repair_memodaydory_heathwoodswift as f


class LearnedCheck(unittest.TestCase):
    def test_objective(self):
        _, (pre, post, diff) = f.train(167156001)
        self.assertLess(diff, 1e-6)
        self.assertGreater(pre, post)

    def test_choice(self):
        w = f.a.draw(167156002, 6, 60)
        z = w.obs
        act = np.arange(len(z.q)) % 3
        reply = f.e.Check(w, 167156002).ask(act)
        np.testing.assert_allclose(
            f.posterior(z, act, reply), f.e.after(*f.e.stats(z), act, reply), atol=1e-12
        )

    def test_new_names(self):
        model = f.b.fit(167156003)
        for k in (2, 3):
            f.trial(167156010 + k, k, f.initial(167156004), model, 24)
