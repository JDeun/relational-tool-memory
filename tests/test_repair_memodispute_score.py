import unittest
from unittest.mock import patch

import numpy as np
from rtm_repair_memodispute_score import outcomes, p, report, response, submit


class Execution(unittest.TestCase):
    def test_lock(self):
        with patch.dict(p.PINS, {8197: "unexpected"}), self.assertRaises(ValueError):
            report()

    def test_approval(self):
        for tr in (0, 1):
            for j, k in enumerate((1, 0, 1, 0, 0, 1, 0, 1)):
                self.assertEqual(submit(j, [1, 0, 0, 0, 1], tr, 0), k)

    def test_calls(self):
        bits = np.zeros((256, 8, 5), int)
        d = {
            "bits": bits,
            "group": np.arange(256) // 16,
            "kind": np.arange(256) % 8,
            "lane": np.zeros(256),
            "transport": np.zeros(256),
        }
        h = {
            "states": np.tile(np.arange(8), (2, 128, 1)),
            "choice": np.repeat([[0], [4]], 128, axis=1),
        }
        calls = []
        reply, keep, *_ = response(d, h, d, lambda *args: calls.append(args) or 1)
        self.assertEqual(len(calls), 256)
        self.assertFalse(keep[0, :, 0].any())
        self.assertTrue(keep[:, :, 1].all())
        a = np.zeros((2, 128, 2, 8, 33), bool)
        a[:, :, 1] = True
        z = outcomes(a, reply)
        self.assertEqual(z.shape, (2, 128, 8, 34))
        self.assertTrue(z[..., :33].all())
        self.assertFalse(z[..., 33].any())
        h["choice"][0, 0] = 8
        with self.assertRaises(ValueError):
            response(d, h, d, None)

    def test_all_three(self):
        import rtm_repair_memodispute_score as x

        for n in (8194, 8197, 8200):
            expected = {8194: x.LOCK, 8197: x.SECOND_LOCK, 8200: x.THIRD_LOCK}
            expected[n] = "changed"
            with (
                patch.dict(p.PINS, expected),
                patch.object(x.io, "load") as read,
                self.assertRaises(ValueError),
            ):
                report()
            read.assert_not_called()
