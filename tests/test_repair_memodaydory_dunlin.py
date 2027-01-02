import unittest
from fractions import Fraction

import rtm_repair_memodaydory_dunlin as d
import torch


class CountSupport(unittest.TestCase):
    def test_weights_follow_fixed_odds(self):
        w = d.support()
        probs = [1 / 244, 1 / 28, 1 / 4, 3 / 4, 27 / 28, 243 / 244]
        torch.testing.assert_close(w[:, 0], torch.tensor(probs, dtype=d.k.DT))
        torch.testing.assert_close(w[:, 0], w[:, 1].flip(0))

    def test_five_favorable_endpoints(self):
        law = d.masses(Fraction(3, 4))
        self.assertEqual(law[0], (Fraction(1, 2048), Fraction(243, 2048)))
        self.assertEqual(law[5], tuple(reversed(law[0])))
        self.assertEqual(sum(x for x, y in law), Fraction(1, 2))
        with self.assertRaises(ValueError):
            d.masses(0.75)

    def test_shared_target(self):
        # Answer A now and B later. Agreements always win twice, disagreements
        # always win exactly once, independent of the probe count.
        split = d.k.u.SIGNS.T[:, None, :].expand(-1, 6, -1)
        self.assertEqual(
            d.expected(split, d.masses(Fraction(5, 8))),
            {"now": 3, "later": 3, "pooled": 6, "both": 2},
        )

    def test_wrong_polarity_in_one_and_both_queries(self):
        channel = d.k.u.channel_rule(d.support()).expand(2, -1, -1)
        alt = channel.clone()
        alt[0, 5, 1] *= -1
        mismatch = d.differences(alt, channel)
        self.assertEqual(mismatch["cells"], [[0, 5, 1]])
        self.assertEqual(mismatch["conflict_by_query_count"][0], [0, 0, 0, 0, 0, 1])

        def regret():
            return d.expectations({"channel": channel, "x": alt}, Fraction(3, 4))["x"][
                "channel_advantage_hits"
            ]

        self.assertEqual(
            regret(),
            {"now": "121/1024", "later": "0", "pooled": "121/1024", "both": "243/2048"},
        )
        alt[1, 5, 1] *= -1
        self.assertEqual(regret()["both"], "121/1024")
        self.assertEqual(d.differences(alt, channel)["pairs_changed"], 1)

    def test_agreeing_sign_has_no_latent_ambiguity(self):
        disagree = torch.zeros((2, 6, 4), dtype=torch.bool)
        disagree[1, 0, 3] = True
        loss = d.lost_hits(disagree, d.masses(Fraction(3, 4)))
        self.assertEqual(loss["pooled"], Fraction(244, 2048))
        self.assertEqual(loss["both"], loss["later"])

    def test_majority_analytic_probability(self):
        channel = d.k.u.channel_rule(d.support()).expand(2, -1, -1)
        result = d.expectations({"channel": channel}, Fraction(3, 4))
        # At most two incorrect votes, each with probability 1/4.
        best = Fraction(3**5 + 5 * 3**4 + 10 * 3**3, 4**5)
        self.assertEqual(
            set(result["channel"]["accuracy"].values()), {str((1 + best) / 2)}
        )
