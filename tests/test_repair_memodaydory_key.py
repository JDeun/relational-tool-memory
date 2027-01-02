"""Synthetic SQL intervention and reversal checks."""

import unittest

import numpy as np
from rtm_repair_memodaydory_key import measure, past, replicas
from rtm_repair_memodaydory_keycheck import replay
from rtm_repair_memodaydory_keyplan import compile_plan
from test_repair_memodaydory_keyplan import Pairs, Reader


def fixture():
    n = 3
    old = np.ones((n, 32), np.int8)
    truth = np.stack([old, -old], axis=1)
    shared = np.stack([old, old], axis=1)
    cache = np.stack(
        [
            np.stack([shared, -shared], axis=2),
            np.stack([shared, shared], axis=2),
            np.stack([shared, shared], axis=2),
        ],
        axis=1,
    )
    return {
        **past(n, 14153),
        "old": old,
        "route": np.arange(64).reshape(32, 2),
        "cache": cache,
        "truth": truth,
        "refresh": np.broadcast_to(np.arange(32) % 2 == 0, (n, 32)),
        "order": np.tile(np.arange(32), (n, 1)),
    }


class Intervention(unittest.TestCase):
    def test_effective(self):
        b = fixture()
        for i in range(3):
            for link in range(4):
                key = b["effective"][i, link]
                x = replicas(b, i, link, 2, 0)
                self.assertTrue((x[:2] == 1).all())
                for k in range(2):
                    np.testing.assert_array_equal(
                        x[2 + k], np.where((k == key) & b["refresh"][i], -1, 1)
                    )
                y = replicas(b, i, link, 0, 0)
                self.assertTrue((y[1:] == -1).all())

    def test_rollback_and_tampering(self):
        b = fixture()
        plan = compile_plan(Pairs(), Reader())
        raw = measure(b, plan)
        info = replay(b, plan, raw)
        self.assertEqual(info["reads"], 3 * 4 * 3 * 2 * 4 * 6 * 8)
        for name in ("site", "pred", "replica", "reply"):
            raw[name][0, 0, 1, 0, 1, 0, 0] += 1
            with self.assertRaises(AssertionError):
                replay(b, plan, raw)
            raw[name][0, 0, 1, 0, 1, 0, 0] -= 1
        raw["reply"][0, 0, 1, 0, 1::2, 0, 0] *= -1
        with self.assertRaises(AssertionError):
            replay(b, plan, raw)
