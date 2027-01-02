import unittest

import numpy as np
import rtm_repair_farbank_tools as tools
import rtm_repair_freshtrust_inputs as prev
from rtm_repair_followon_data import continuation, prior
from rtm_repair_followon_inputs import bank
from rtm_repair_reliant_kernel import kernel


class SamePast(unittest.TestCase):
    def test_future_only(self):
        old = prior.panel(prev.bank(), tools=tools)
        old["gram"], _ = kernel(
            old["historyExample"], old["example"], old["index"][:, :2]
        )
        old.update(beta=np.zeros(20), general=np.zeros(24))
        result = continuation(old, bank())
        np.testing.assert_array_equal(old["historyExample"], result["historyExample"])
        self.assertFalse(set(old["example"].flat) & set(result["example"].flat))
        with self.assertRaises(ValueError):
            continuation(old, prev.bank()[:, 4:])
        old["receipt"] *= -1
        with self.assertRaisesRegex(ValueError, "receipt"):
            continuation(old, bank())
