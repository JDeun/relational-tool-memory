import unittest

import numpy as np
from rtm_repair_memolinkchallenge_policy import audit_choices, world


class Reserve(unittest.TestCase):
    def test_init(self):
        env, count, high, switched = world(1)
        self.assertEqual(set(env[3]), set(range(8)))
        self.assertGreater(count[high == 1].mean(), count[high == 0].mean())
        self.assertEqual(len(switched), 8192)

    def test_block_receipt(self):
        with self.assertRaises(ValueError):
            audit_choices(
                np.ones((1, 4)),
                np.ones(1),
                np.ones((1, 5)),
                lambda p, c, f: f(0, np.zeros((1, 7), int)),
            )
