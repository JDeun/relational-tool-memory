import unittest

import rtm_repair_auditstop_verify as v


class Paths(unittest.TestCase):
    def test_branches(self):
        acts = {
            (1, 0, 0, 0, 0): (1, 0, 0.5),
            (1, 1, 0, 0, 0): (0, 0, 0),
            (1, 1, 1, 0, 0): (0, 0, 1),
        }
        self.assertEqual(len(list(v.paths(1, 0, acts, {}))), 2)
        self.assertEqual(list(v.paths(1, 1, acts, {})), [(0, 0, 0, 0, 0.5)])
