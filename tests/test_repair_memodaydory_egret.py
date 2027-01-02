import unittest
from collections import Counter

import rtm_repair_memodaydory_egret as egret


def toy_table(first, second):
    """D reveals the correct pair. V and K give no information."""
    table = egret.blank()
    prior = Counter({(-1, -1): first, (1, 1): second})
    for check in ("none", "V", "K"):
        table[check][0 if check == "none" else 1].update(prior)
    table["D"][-1][-1, -1] = first
    table["D"][1][1, 1] = second
    return table


class TestEgret(unittest.TestCase):
    def test_copy_replays_noisy_u_after_switch(self):
        errors = (1, -1, 1, -1, -1, 1, 1, -1)
        world = (1, -1, -1, -1)
        history = (-1, -1, -1, 1, -1)
        self.assertEqual(egret.observe(*world, 0, errors), (history, (1, -1, -1)))
        self.assertEqual(egret.observe(*world, 1, errors), (history, (-1, -1, -1)))

    def test_ties_use_registration_order(self):
        table = toy_table(63, 1)
        self.assertEqual(egret.decide("adaptive", table)[0], "none")
        self.assertEqual(egret.decide("force", table)[0], "D")
        table["D"] = table["K"]
        self.assertEqual(egret.decide("force", table)[0], "D")
        counts = Counter({(1, -1): 2, (-1, 1): 2})
        self.assertEqual(egret.best_pair(counts), (-1, 1))

    def test_aggregate_before_readout_and_score_against_truth(self):
        independent = toy_table(3, 2)
        copy = toy_table(3, 2)
        copy["D"] = copy["V"]
        hidden = egret.mixture((independent, copy))
        self.assertEqual(hidden["D"][1], Counter({(-1, -1): 3, (1, 1): 4}))
        action, guesses = egret.decide("fresh", independent)
        self.assertEqual((action, guesses[1]), ("D", (1, 1)))
        scores = egret.rates(egret.tally(copy, 1, action, guesses))
        self.assertEqual(scores["joint"], "2/5")
        self.assertEqual(scores["hit"], "3/5")
        self.assertEqual(scores["net"], "123/320")
        self.assertEqual(scores["fixed"], "2/5")
        self.assertEqual(scores["lost"], "3/5")
        self.assertEqual(scores["changed"], "1")
        self.assertEqual(scores["copy_d"], "1")

    def test_hidden_can_stop_despite_independent_gain(self):
        independent = toy_table(4, 1)
        copy = toy_table(4, 1)
        copy["D"] = copy["V"]
        hidden = egret.mixture((independent, copy))
        self.assertEqual(egret.decide("fresh", independent)[0], "D")
        self.assertEqual(egret.decide("hidden", hidden)[0], "none")
        self.assertEqual(egret.decide("D", hidden)[1][1], (-1, -1))
