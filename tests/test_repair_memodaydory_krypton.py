import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_krypton as k
import torch


class TestKrypton(unittest.TestCase):
    def test_probability_tie(self):
        scores = torch.tensor([0.5 - 2**-48, 0.5], dtype=torch.float64).repeat(80, 1)
        self.assertEqual(k.decision(scores), [[0, 1]] * 80)

    def test_integer_tie(self):
        scores = torch.tensor([31, 32]).repeat(80, 1)
        self.assertEqual(k.decision(scores, 64), [[0, 1]] * 80)

    def test_shape(self):
        with self.assertRaises(ValueError):
            k.decision(torch.zeros(2, 80))

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            k.decision(torch.full((80, 2), float("nan")))

    def test_bounds(self):
        with self.assertRaises(ValueError):
            k.decision(torch.full((80, 2), 65), 64)

    def test_frozen_output(self):
        model = {
            "m": [[0, 64]] * 80,
            "seed": 7,
            "training": [1, 2],
            "weights": {"site4": [1]},
        }
        values = {key: torch.ones((80, 2), dtype=torch.float64) for key in k.PREDICTORS}
        values["site4_reverse"] = 1 - values["site4"]
        errors = {"site4": {"bits": 0}}
        with patch.object(k.nickel, "predict", return_value=(values, errors)):
            record = k.freeze(model)
        self.assertEqual(record["bits"]["table"], [[0, 1]] * 80)
        self.assertEqual(record["bits"]["site4_reverse"], [[0, 0]] * 80)
        self.assertEqual(record["bits"]["site4"], [[1, 1]] * 80)
        self.assertEqual(record["errors"], {"bits": 0})
        self.assertEqual({key: record[key] for key in model}, model)
