import unittest

import numpy as np
import rtm_repair_memodaydory_hollybrookchat as z


class Active(unittest.TestCase):
    def test_choice(self):
        seed = 270566001
        w = z.b.narrow(z.u.start(seed))
        obs = np.ones(5)
        gm = np.full((10, 2), 0.05)
        known = [(obs, np.arange(4), np.arange(4))] * 6
        vals = np.full((3, 2), 0.5)
        self.assertEqual(
            z.choose(known, vals, gm, w, True, z.b.shared, z.b.external), 0
        )

    def test_match(self):
        seed = 270566001
        params, data = z.u.teach(seed)
        init = z.b.narrow(z.u.start(seed))
        weights = [z.u.fit(data, init, flag, z.b.shared) for flag in (True, False)]
        r = z.trial(seed, 6, "again", params, weights)
        self.assertEqual(r["scores"]["memory"], r["scores"]["direct"])
        self.assertEqual(r["scores"]["policy_late"][3], r["scores"]["early_on_late"][3])
