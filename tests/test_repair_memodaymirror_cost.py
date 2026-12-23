"""Cold block boundaries, role reversals, zero-work hits and payload sizes."""

import unittest

import numpy as np
import rtm_repair_memodayjoule_cost as joule
import rtm_repair_memodaymirror_cost as cost
from test_repair_memodayjoule_cost import fixture as prior


def fixture():
    raw, target, parity = prior()
    del raw["timedMask"], raw["secondCount"]
    # Each of the first four batches contains four new pairs in both directions.
    # Repeat those batches to exercise the all-hit path before the next reset.
    miss = np.zeros((4, 8, 4, 8), dtype=bool)
    miss[:, :4, (0, 2), ::2] = True
    miss[:, :4, 1] = True
    miss[:, :, 3] = True
    raw["miss"] = miss.reshape(32, 4, 8)
    raw["stateBytes"] = np.array(8196, dtype=np.int64)
    entries = np.minimum(np.arange(1, 9), 4)
    raw["cache"] = np.tile(entries, 4)[:, None] * [4 * 16396, 8 * 8200, 16, 0]
    # Uniform sequence lengths within each block permit full batches of eight.
    raw["forwards"] = np.tile([[1, 2, 1, 2]] * 4 + [[0, 0, 0, 2]] * 4, (4, 1))
    raw["tokenCount"] = raw["forwards"] * 8 * np.repeat([3, 4, 5, 6], 8)[:, None]
    return raw, target, parity


class MirrorCostTest(unittest.TestCase):
    def test_payload_and_median_exclude_warmups(self):
        expected = joule.summarize(*prior())
        expected["forwards"] = [16, 32, 16, 64]
        expected["tokenCount"] = np.array([1, 2, 1, 4]) * 32 * (3 + 4 + 5 + 6)
        expected["cacheBytes"] = [16 * 16396, 32 * 8200, 64, 0]
        expected["medianMs"] = np.array([21, 20, 42, 10]) * 16.5
        for fn in (cost.summarize, cost.recount):
            out = fn(*fixture())
            self.assertEqual(set(out), set(expected))
            for field in expected:
                np.testing.assert_allclose(out[field], expected[field], err_msg=field)

    def test_unequal_groups_and_skewed_times(self):
        raw, target, parity = fixture()
        raw["forwards"][0] = [2, 3, 2, 3]
        raw["time"][0, :, 0] *= 0.01
        for fn in (cost.summarize, cost.recount):
            out = fn(raw, target, parity)
            np.testing.assert_array_equal(out["forwards"], [17, 33, 17, 65])
            np.testing.assert_allclose(
                out["medianMs"], np.array([21, 20, 42, 10]) * 16.5
            )

    def test_malformed_record(self):
        for key, index, value in (
            ("calls", (), 2048),
            ("stateBytes", (), 0),
            ("stateBytes", (), 8192),
            ("cache", (3, 1), 0),
            ("cache", (7, 2), 0),
            ("cache", (8, 0), 16 * 16396),
            ("cache", (28, 3), 4),
            ("miss", (4, 3, 1), False),
            ("miss", (9, 1, 1), False),
            ("miss", (15, (0, 2), 1), True),
            ("forwards", (4, 1), 1),
            ("forwards", (11, 3), 1),
            ("forwards", (18, (0, 2)), 9),
            ("forwards", (2, 0), 2),
            ("tokenCount", (3, 2), 25),
            ("tokenCount", (2, 3), 49),
            ("tokenCount", (6, 1), 1),
            ("tokenCount", (9, 1), 0),
            ("spanNs", (1, 1), 0),
        ):
            args = fixture()
            args[0][key][index] = value
            for fn in (cost.summarize, cost.recount):
                with (
                    self.subTest(key=key, index=index, fn=fn),
                    self.assertRaises(ValueError),
                ):
                    fn(*args)

    def test_arrival_order_and_per_block_totals(self):
        for arm in (0, 2, (0, 2)):
            args = fixture()
            miss = args[0]["miss"]
            miss[8, arm, 0] = False
            miss[8, arm, 1] = True
            with self.assertRaises(ValueError):
                cost.summarize(*args)
        args = fixture()
        args[0]["tokenCount"][[2, 10], 3] += [1, -1]
        with self.assertRaises(ValueError):
            cost.summarize(*args)

    def test_counter_types(self):
        for key in ("stateBytes", "miss", "cache", "forwards", "tokenCount"):
            args = fixture()
            args[0][key] = args[0][key].astype(np.int32)
            with self.subTest(key=key), self.assertRaises(ValueError):
                cost.recount(*args)
