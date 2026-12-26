"""Hand-scored paired decisions for FALCON."""

import unittest

import rtm_repair_memodaydory_falcon as falcon


class FalconTests(unittest.TestCase):
    def setUp(self):
        self.events = [
            [-1] * 5 + [1, -1, 1, -1],
            [1] * 5 + [0, 1, 1, 1],
            [1] * 5 + [0, -1, -1, 1],
        ]
        self.truth = [[-1, -1, 1, -1], [1, -1, -1, 1], [1, 1, 1, 1]]
        self.path = falcon.decode("adaptive", "1-0003001", self.events)
        self.mid = falcon.decode("adaptive", "0022+2000", self.events)

    def test_whole_event_hits_and_changes(self):
        result = falcon.score(self.path, self.mid, self.events, self.truth)
        self.assertEqual(result["hit"], [2, 2, 1])
        self.assertEqual(result["joint"], 1)
        self.assertEqual(result["fixed"], [1, 1, 1])
        self.assertEqual(result["lost"], [0, 1, 2])
        self.assertEqual(result["calls"], 1)
        self.assertEqual(result["copy_d"], 1)
        self.assertEqual(result["net"], "21/64")
        self.assertEqual(result["T"]["1"], {"n": 2, "joint": 0})
        self.assertEqual(result["L"]["1"], {"n": 1, "joint": 1})
        self.assertEqual(result["loo"], -1)
        self.assertEqual(result["loo_net"], "-63/128")

    def test_delete_one_event_in_each_direction(self):
        perfect = falcon.decode("stop", "000002003", self.events)
        result = falcon.score(perfect, self.mid, self.events, self.truth)
        self.assertEqual(result["loo"], 1)
        self.assertEqual(result["loo_mid"], -2)
        self.assertEqual(result["loo_net"], "65/128")
        self.assertEqual(result["loo_net_mid"], "-1")

    def test_reject_mismatched_observation_and_regime(self):
        with self.assertRaises(ValueError):
            falcon.decode("adaptive", "1+0003001", self.events)
        with self.assertRaises(ValueError):
            falcon.decode("force", "1-0003001", self.events)
        with self.assertRaises(ValueError):
            falcon.decode("stop", "000", self.events)
