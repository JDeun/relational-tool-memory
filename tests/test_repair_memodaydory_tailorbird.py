import unittest

import rtm_repair_memodaydory_tailorbird as t


class Restore(unittest.TestCase):
    def test_observation(self):
        initial = t.initial(8, 0, 0)
        self.assertEqual(t.compact(initial), t.moments(t.expand(initial)))
        for action in t.EVENTS:
            self.assertEqual(t.apply(t.apply(initial, action), action, True), initial)
