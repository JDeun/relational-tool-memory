"""Synthetic archive isolation, one-read budget, damaged record and restoration."""

import sqlite3
import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayepisode_sql as service


class EpisodeTest(unittest.TestCase):
    def test_archive_sql(self):
        perm = np.random.default_rng(71).permutation(256)
        db = sqlite3.connect(":memory:")
        queries = []
        db.set_trace_callback(queries.append)
        with patch.object(service.sqlite3, "connect", return_value=db):
            ep = service.generate(31, perm)
        self.assertEqual(set(ep), {"histFlags", "histDates", "histDay", "histCalls"})
        self.assertEqual(ep["histCalls"].shape, ())
        self.assertEqual(ep["histCalls"], 8192)
        self.assertEqual(sum(q.strip().startswith("SELECT") for q in queries), 8192)
        self.assertTrue(all(x.dtype == np.int64 for x in ep.values()))
        flags, dates = ep["histFlags"], ep["histDates"]
        self.assertEqual(flags.shape, (256, 32, 2))
        self.assertEqual(dates.shape, flags.shape)
        self.assertTrue(np.isin(flags, [0, 1]).all())
        self.assertTrue(np.isin(dates, np.arange(8)).all())
        self.assertTrue((dates[..., 0] != dates[..., 1]).all())
        carrier, warehouse = flags.transpose(2, 0, 1)
        keep = np.choose(
            perm[:, None] % 4,
            (carrier == 0, carrier == 1, warehouse == 0, warehouse == 1),
        )
        np.testing.assert_array_equal(
            ep["histDay"], np.where(keep, dates[..., 0], dates[..., 1])
        )
        z = service.factors(ep)
        self.assertEqual(z.dtype, np.int64)
        self.assertEqual(z.shape, flags.shape)
        np.testing.assert_array_equal(
            z, np.where(keep[..., None], 1, -1) * np.where(flags == 0, 1, -1)
        )

    def test_only_archived_outcome_depends_on_rule(self):
        order = np.arange(256)
        first = service.generate(7, order)
        opposite = service.generate(7, order ^ 1)
        even = service.generate(7, order)
        for key, x in first.items():
            np.testing.assert_array_equal(x, even[key])
            if key != "histDay":
                np.testing.assert_array_equal(x, opposite[key])
        self.assertTrue((first["histDay"] != opposite["histDay"]).all())
        original = service.factors(first)
        damaged = service.factors(first, damage=True)
        np.testing.assert_array_equal(damaged, service.factors(opposite))
        np.testing.assert_array_equal(damaged, -original)
        np.testing.assert_array_equal(service.factors(first), original)
        np.testing.assert_array_equal(first["histDay"], even["histDay"])

    def test_factors_need_no_current_values(self):
        flags = np.zeros((256, 32, 2), dtype=np.int64)
        flags[..., 1] = 1
        dates = np.tile([[[4, 3]]], (256, 32, 1))
        day = np.full((256, 32), 4, dtype=np.int64)
        day[1, 2] = 3
        ep = {
            "histFlags": flags,
            "histDates": dates,
            "histDay": day,
            "histCalls": np.array(8192),
        }
        a = service.factors(ep)
        np.testing.assert_array_equal(a[0, 0], [1, -1])
        np.testing.assert_array_equal(a[1, 2], [-1, 1])
        np.testing.assert_array_equal(service.factors({**ep, "current": None}), a)

    def test_invalid_archive(self):
        ep = service.generate(11, np.arange(256))
        dates = ep["histDates"]
        invalid = (dates[..., 0] + 1) % 8
        invalid = np.where(invalid == dates[..., 1], (invalid + 1) % 8, invalid)
        for key, x in (
            ("histCalls", np.array(8191)),
            ("histCalls", np.array([8192])),
            ("histFlags", ep["histFlags"] + 1),
            ("histDates", dates[:, :, :1]),
            ("histDates", dates * 0),
            ("histDay", invalid),
            ("histDay", ep["histDay"] - 8),
        ):
            with self.assertRaises(ValueError):
                service.factors({**ep, key: x})
        for k, x in ep.items():
            with self.assertRaises(ValueError):
                service.factors({**ep, k: x.astype(float)})
        with self.assertRaises(TypeError):
            service.factors(ep, damage=1)

    def test_invalid_mapping(self):
        order = np.arange(256)
        with patch.object(service.sqlite3, "connect") as connect:
            for bad in (
                order + 1,
                order - 1,
                order[:-1],
                order % 255,
                order.astype(float),
                order.reshape(16, 16),
            ):
                with self.assertRaises(ValueError):
                    service.generate(4, bad)
            connect.assert_not_called()
