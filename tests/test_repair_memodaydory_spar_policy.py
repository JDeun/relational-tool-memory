"""Hand-built tiny kernels. No model, prompts or experimental panels."""

import unittest

import numpy as np
import rtm_repair_memodaydory_spar_policy as policy


def toy():
    # One observation per tool. The three readouts are independently varied.
    roles = [[(i >> j) & 1 for j in range(3)] for i in range(8)]
    x = np.zeros((8, 5, 3, 2), dtype=np.float32)
    calls = []
    for i, (active, need, direction) in enumerate(roles):
        change = need ^ direction
        previous = active ^ need
        current = previous ^ change
        calls.append([[1, 1 - previous, previous], [0, current, 1 - current]])
        x[i, 1, 0, 0] = (2 * change - 1) * (i + 1)
        for j, bit in ((2, 1), (3, need), (4, direction)):
            x[i, j, 1 + active, 0] = (2 * bit - 1) * 5
            x[i, j, 2 - active, 0] = -(2 * bit - 1)
    text = np.concatenate([x, x[::-1]])
    return text, text[:, 2], {"roles": roles, "calls": calls}


class SparPolicy(unittest.TestCase):
    def test_held_tool_and_active_routing(self):
        x, bag, train = toy()
        pred, raw = policy._fit(x, bag, train)
        self.assertEqual(tuple(pred), policy.ARMS)
        np.testing.assert_array_equal(raw["selected"], [1, 2, 3, 4])
        self.assertEqual(raw["alpha"].shape, (7, 4, 8))
        self.assertEqual(raw["cvHits"].shape, (4, 5, 8))
        self.assertEqual(raw["scores"].shape, (11, 4, 8))
        self.assertTrue(all(a.dtype.kind in "fi" for a in raw.values()))
        for i, (a, b, c) in enumerate(train["roles"][::-1]):
            for arm in ("selected", "all"):
                self.assertEqual(
                    [int(pred[arm][task][i]) for task in policy.TASKS],
                    [b ^ c, a, b, c],
                )
            for j, arm in enumerate(("first", "second")):
                self.assertEqual(int(pred[arm]["active"][i]), j)
                self.assertEqual(int(pred[arm]["needs"][i]), b ^ a ^ j)
                self.assertEqual(int(pred[arm]["direction"][i]), c ^ a ^ j)
        self.assertEqual(pred["always"], {**pred["selected"], "change": "0" * 8})
        self.assertEqual(pred["lexical"], pred["layer2"])
        # With a single signed normalized feature the dual is y/(n+lambda).
        for j in range(4):
            np.testing.assert_allclose(
                raw["alpha"][j + 1, j], raw["trainLabels"][j] / 8.1
            )
        second, repeated = policy._fit(x, bag, train)
        self.assertEqual(second, pred)
        for k in raw:
            self.assertEqual(raw[k].tobytes(), repeated[k].tobytes())

    def test_tie_zero_no_validation_leak(self):
        x, bag, train = toy()
        x[:8] = 0
        pred, raw = policy._fit(x, bag, train)
        np.testing.assert_array_equal(raw["selected"], np.zeros(4))
        self.assertTrue(all(bits == "00000000" for bits in pred["selected"].values()))
        train["calls"][0][0] = [1, 1, 1]
        with self.assertRaises(ValueError):
            policy._fit(x, bag, train)
