import unittest

import rtm_repair_memoquotanear_run as prior
from rtm_repair_memoquotabatch_run import Memory, positions


class SameModel(unittest.TestCase):
    def test_shared(self):
        self.assertIs(Memory, prior.Memory)
        self.assertIs(positions, prior.positions)
