import unittest

import numpy as np
import rtm_repair_rolepanel_verify as audit


class FrozenCheck(unittest.TestCase):
    def test_change(self):
        data = {
            "weights": np.eye(2),
            "coef": np.ones((2, 4)),
            "route": np.array(["a\nb\nc"]),
            "inputs": ["x"],
            "outputs": ["y"],
        }
        dev = {
            **data,
            "inputs": ["z"],
            "outputs": ["n"],
            "route": np.array(["a\nb\nd"]),
        }
        trained = {"coef": data["coef"], "grid": np.arange(5)}
        audit.unchanged(data, dev, trained, trained)
        for key in ("coef", "grid"):
            with self.assertRaises(ValueError):
                audit.unchanged(data, dev, trained, {**trained, key: trained[key] + 1})
        with self.assertRaises(ValueError):
            audit.unchanged(
                data, {**dev, "weights": np.zeros((2, 2))}, trained, trained
            )
        with self.assertRaises(ValueError):
            audit.unchanged(data, {**dev, "route": data["route"]}, trained, trained)
