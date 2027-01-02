import unittest

import numpy as np
import rtm_repair_memodaypacked_data as packed
import rtm_repair_memodaypriority_data as priority
from rtm_repair_memodaypacked_extra import compute
from rtm_repair_memodayrate_route import route


class RateRouteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.params = priority.read(8999)["params"]

    def compare(self, obs, reference):
        for i in range(4):
            inputs = [obs[k][i] for k in ("history", "actions", "observed")]
            learned, direct = [route(*inputs, self.params, d) for d in (False, True)]
            np.testing.assert_allclose(
                [learned, direct], reference[:, i], atol=1e-14, rtol=0
            )
            np.testing.assert_array_equal(learned > 0.5, direct > 0.5)
            np.testing.assert_array_equal(
                np.maximum(learned, 1 - learned) >= 0.70,
                np.maximum(direct, 1 - direct) >= 0.60,
            )

    def test_captured_probabilities(self):
        self.compare(packed.read(9007), packed.read(9008)["prob"])

    def test_fresh_sql_against_full_posterior(self):
        sample = priority.sample(4, 902477, 3)
        for r in range(3):
            obs = {
                "history": sample["history"][r],
                "actions": sample["actions"],
                "observed": sample["observed"][r],
            }
            self.compare(obs, compute(obs, self.params)["prob"])

    def test_all_eight_confirmation_patterns(self):
        rng = np.random.default_rng(902478)
        a = np.stack([rng.permutation(8)[:3] for _ in range(32)]).reshape(4, 8, 3)
        first = rng.integers(2, size=(4, 8, 8))
        first[2:] = 1 - first[:2]
        h = np.stack([first, 1 - first], axis=-1).reshape(4, 64, 2)
        disagreement = (np.arange(8)[:, None] >> np.arange(3)) & 1
        v = np.take_along_axis(first, a, axis=2) ^ disagreement
        obs = {
            "history": np.stack([np.zeros_like(h), np.ones_like(h), h], axis=-1),
            "actions": a,
            "observed": np.stack([np.zeros_like(v), np.ones_like(v), v], axis=-1),
        }
        self.compare(obs, compute(obs, self.params)["prob"])

    def test_invalid_inputs(self):
        obs = packed.read(9007)
        h, a, v = [obs[k][0].copy() for k in ("history", "actions", "observed")]
        for invalid in (a[0, 1], -1, 8):
            a[0, 0] = invalid
            with self.assertRaises(ValueError):
                route(h, a, v, self.params, True)
        h[0, 1] = h[0, 0]
        with self.assertRaises(ValueError):
            route(h, obs["actions"][0], v, self.params, False)
