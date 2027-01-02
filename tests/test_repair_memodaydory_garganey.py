import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_garganey as g


class Hand(unittest.TestCase):
    def test_exact_opposition_and_clipping(self):
        x = g.case(Q(1, 4), Q(1, 16), 0, 1)
        self.assertEqual(x["rule"], {"skip": 0, "replies": (0, 1)})
        self.assertEqual(
            x["gain"], {"point": Q(11, 64), "channel": Q(7, 64), "joint": 0}
        )
        self.assertEqual(x["call"], {"point": True, "channel": True, "joint": False})
        self.assertEqual(g.interval(0, Q(1, 4)), (0, Q(1, 4)))
        self.assertEqual(g.interval(1, Q(1, 4)), (Q(3, 4), 1))

    def test_channel_error(self):
        x = g.case(Q(3, 8), Q(3, 8), Q(1, 4), 1)
        self.assertEqual(x["gain"]["point"], Q(5, 128))
        self.assertEqual(x["gain"]["channel"], -Q(1, 256))
        self.assertFalse(x["call"]["channel"])

    def test_channel_only_does_not_cover_answer_error(self):
        x = g.case(Q(3, 8), Q(1, 16), Q(1, 4), 1)
        self.assertEqual(x["gain"]["channel"], Q(27, 128))
        self.assertEqual(x["gain"]["joint"], -Q(1, 16))
        self.assertEqual(g.stats([x])["channel"]["possibleLoss"], 1)
        self.assertEqual(g.counterexamples([x])["channelFailsJoint"], x)
        self.assertIsNone(g.counterexamples([x])["pointFailsChannel"])

    def test_fixed_choice(self):
        x = g.case(Q(3, 8), Q(15, 16), Q(1, 2), Q(1, 2))
        self.assertEqual(x["rule"], {"skip": 0, "replies": (0, 0)})
        self.assertTrue(all(v == -g.COST for v in x["gain"].values()))
        self.assertFalse(any(x["call"].values()))

    def test_reply_reversal(self):
        x = g.case(Q(3, 8), Q(1, 16), Q(1, 4), 1)
        y = g.case(Q(3, 8), Q(15, 16), Q(1, 4), 1)
        self.assertEqual(x["rule"]["replies"], y["rule"]["replies"][::-1])
        self.assertEqual(x["gain"], y["gain"])
