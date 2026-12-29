import unittest

import rtm_repair_memodaydory_coralbrookrail as a


class Role(unittest.TestCase):
    def test_diag(self):
        d = a.exact(a.R[:6])
        self.assertEqual(d["aligned"], d["reverse"])

    def test_orbit(self):
        d = a.exact(a.R[6:])
        self.assertEqual(d["random"], d["independent"])

    def test_roles(self):
        d = a.exact(a.R)
        self.assertEqual(len(set(d.values())), 5)

    def test_change(self):
        self.assertGreater(a.G[0], a.G[1])
        self.assertGreater(a.G[1], a.G[2])
