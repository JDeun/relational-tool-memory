import unittest

import rtm_repair_memodaydory_cinnamonrail as t


class Strict(unittest.TestCase):
    def test_ties_and_omissions(self):
        def trial(adv):
            return {
                "env": [
                    {t.BASE: [3 + a] * 3, **dict.fromkeys(t.CONTROLS, [3] * 3)}
                    for a in adv
                ]
            }

        self.assertTrue(t.summarize([trial([1] * 4)] * 8)["passed"])
        hit = t.summarize([trial([1, 0, 0, 0])] * 8)
        self.assertEqual(hit["strict"], [True, False, True, True, True])
        self.assertFalse(hit["passed"])
        self.assertFalse(t.summarize([trial([1] * 4)] * 6)["passed"])
