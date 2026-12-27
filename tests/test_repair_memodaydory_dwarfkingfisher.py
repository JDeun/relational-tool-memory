import unittest

import rtm_repair_memodaydory_dwarfkingfisher as d


class Audit(unittest.TestCase):
    def test_weights(self):
        for zoom in (d.Y, (0,)):
            self.assertEqual(
                sum(sum(d.branch((4, 3, 2), y, z)[0]) for y in d.Y for z in zoom),
                9 * d.SCALE,
            )

    def test_trust(self):
        self.assertEqual(d.Plan(budget=0, n=1).correct, d.Q(7, 8))
        self.assertEqual(d.Plan(budget=1, n=1, force=True).count, 1)
        self.assertGreaterEqual(d.Plan(n=3).value, max(x.value for x in d.fixed(3)))
