import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_lantern as x


def signed_pair(n, a):
    # The true sign D determines whether X and Y have the same orientation.
    return ((n, a, a, n, n), (n, -a, a, -n, n))


class LanternTest(unittest.TestCase):
    def test_common_and_independent_errors(self):
        self.assertEqual(x.channel(Q(0)), ((49, 1), (1, 49), (14, 14)))
        self.assertEqual(x.channel(Q(1, 16)), ((46, 4), (4, 46), (14, 14)))
        self.assertEqual(x.channel(Q(1, 2)), ((25, 25), (25, 25), (14, 14)))
        with self.assertRaises(ValueError):
            x.channel(Q(1, 3))

    def test_known_sign_ignores_conflicts(self):
        m = (1, 1, 1, 1, 1)
        for kind in ("F", "joint"):
            result = x.evaluate([(m, m)], 2, kind, Q(1, 8))
            policies = result["policies"]
            self.assertEqual(policies["skip"]["net"], Q(127, 128))
            self.assertEqual(policies["never"]["net"], Q(126, 128))
            self.assertEqual(policies["always"]["net"], Q(125, 128))
            self.assertEqual(policies["optional"], policies["skip"])
            self.assertEqual(policies["select"]["audits"], 0)
            self.assertEqual(result["groups"]["disagree"]["always_gain"], Q(-1, 128))

    def test_conflicts_only(self):
        result = x.evaluate([signed_pair(4, 1)], 8, "F", Q(0))
        groups = result["groups"]
        # Agreements have posterior error 1/50. Fixing it gains 1/200.
        self.assertEqual(groups["agree"]["gross_value"], Q(1, 200))
        self.assertEqual(groups["disagree"]["always_gain"], Q(14, 128))
        self.assertEqual(result["policies"]["select"]["audits"], Q(7, 32))
        self.assertEqual(result["select_minus_conflict"], 0)

    def test_hidden_common_flip_can_make_agreements_worth_checking(self):
        result = x.evaluate([signed_pair(1, 1)], 2, "F", Q(1, 2))
        policies = result["policies"]
        self.assertEqual(policies["never"]["net"], Q(63, 128))
        self.assertEqual(policies["select"]["net"], Q(125, 128))
        self.assertEqual(policies["optional"], policies["always"])
        self.assertEqual(policies["optional_no_audit"], policies["skip"])
        self.assertEqual(result["select_minus_conflict"], Q(25, 32) * Q(62, 128))

    def test_tied_audit_or_purchase_is_declined(self):
        tie = x.evaluate([signed_pair(32, 1)], 64, "F", Q(1, 2))
        self.assertEqual(tie["groups"]["agree"]["tie"], 1)
        self.assertEqual(tie["policies"]["select"]["audits"], 0)
        buy = x.evaluate([signed_pair(64, 3)], 128, "F", Q(1, 2))["policies"]
        self.assertEqual(buy["select"]["audits"], 1)
        self.assertEqual(buy["select"]["net"], buy["skip"]["net"])
        self.assertEqual(buy["optional"]["reports"], 0)
