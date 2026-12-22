import unittest

import numpy as np
from rtm_repair_memodriftpair_policy import validate


class Frozen(unittest.TestCase):
    def test_archives(self):
        keys = np.zeros((768, 8), int)
        x = {
            "keys": keys,
            "weights": np.ones((2, 6)),
            "sim": np.ones((768, 2, 6)),
            "scale": np.ones(6),
            "tokens": np.zeros((512, 3, 21)),
            "pastPos": np.ones(512, int),
            "bits": np.arange(2),
            "writePositions": np.arange(16, 20),
            "seconds": np.ones(10),
        }
        old = {
            "slot_router": np.ones(6),
            "external_router": np.ones(6),
            "sim": x["sim"][:256],
            "scale": x["scale"],
        }
        validate(x, old, keys)
        for channel in (1, 2):
            x["tokens"][0, channel, 1] = 1
            with self.assertRaises(AssertionError):
                validate(x, old, keys)
            x["tokens"][0, channel, 1] = 0
        x["weights"][0, 0] += 1
        with self.assertRaises(AssertionError):
            validate(x, old, keys)
