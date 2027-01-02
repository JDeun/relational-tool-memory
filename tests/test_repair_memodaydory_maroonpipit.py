import unittest

import numpy as np
import rtm_repair_memodaydory_maroonpipit as x


class Exclusion(unittest.TestCase):
    def test_exclusion(self):
        par = {"route": [0.6, 0, 0, 0.4]}
        for a, b in ((0.4, -1), (-1, 0.4), (0.3, 0.1), (-1, -1), (0.1, 0.1)):
            ctx = (0, 1, np.array([a, b]))
            pick = x.layer3.route(ctx, par, "external")[0]
            self.assertEqual(
                x.layer3.route(ctx, par, "no_long" if pick == 2 else "no_recent")[0],
                pick,
            )
            if pick:
                self.assertNotEqual(
                    x.layer3.route(ctx, par, "no_recent" if pick == 2 else "no_long")[
                        0
                    ],
                    pick,
                )
