"""CPU preparation uses two separate receipt reads per request, including repeats."""

import sqlite3
import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayprofile_front as front


class TestFront(unittest.TestCase):
    def setUp(self):
        self.public = {
            "prompts": [
                "Keep River. Reset Pond. To Pond?",
                "새봄행은 유지. 강솔행은 표준. 새봄까지 며칠?",
            ],
            "places": [["River", "Pond"], ["강솔", "새봄"]],
        }
        offers = np.zeros((2, 4, 8), dtype=np.int64)
        offers[:, :, :2] = [[1, 3], [1, 4], [2, 3], [2, 4]]
        offers[:, :, 4] = [[0, 1, 2, 3], [4, 5, 6, 7]]
        offers[:, :, 7] = [[3, 2, 1, 0], [7, 6, 5, 4]]
        archive = np.zeros((2, 8), dtype=np.int64)
        archive[0, 4], archive[1, 7] = 6, 1
        self.orders = {
            "test_offers": offers,
            "test_sku": [4, 7],
            "test_archive": archive,
            "test_observed": [[1, 4], [2, 3]],
        }

    def test_scope_repeats_and_raw_inputs(self):
        with (
            front.Front(self.public, self.orders) as f,
            patch.object(front, "normalize", wraps=front.normalize) as norm,
        ):
            trace = []
            f.db.set_trace_callback(trace.append)
            self.assertEqual(f.calls, 0)
            self.orders["test_observed"][0][1] = 3
            a, b, c = f.fetch([1, 0, 1], np.array([1, 0, 0], dtype=np.int32))
            self.assertEqual(
                a[0], "대상 지역행은 유지. 다른 지역행은 표준. 대상 지역까지 며칠?"
            )
            self.assertEqual(
                a[1], "Keep Other Region. Reset Requested Region. To Requested Region?"
            )
            self.assertEqual(
                b[1], "Keep Requested Region. Reset Other Region. To Requested Region?"
            )
            self.assertEqual(a[0], a[2])
            np.testing.assert_array_equal(c, [[1, 5], [6, 1], [6, 1]])
            self.assertEqual(c.dtype, np.int64)
            f.fetch([0], [1])
            self.assertEqual(norm.call_count, 4)
            self.assertEqual(f.calls, 8)
            self.assertEqual(len(trace), 8)
            for stmt, (i, j) in zip(
                trace, ((i, j) for i in (1, 0, 0, 1) for j in (0, 1)), strict=True
            ):
                self.assertIn(f"order_id={i} AND sku={j}", stmt)
            with self.assertRaises(sqlite3.OperationalError):
                f.db.execute("DELETE FROM receipt")
        with self.assertRaises(sqlite3.ProgrammingError):
            f.fetch([0], [0])

    def test_invalid_requests_do_not_read(self):
        with front.Front(self.public, self.orders) as f:
            for p, o in (
                ([0], [2]),
                ([-1], [0]),
                ([0], []),
                ([0.0], [1]),
                ([[0]], [0]),
                ([True], [0]),
            ):
                with self.assertRaises(ValueError):
                    f.fetch(p, o)
            self.assertEqual(f.fetch([], [])[2].shape, (0, 2))
            self.assertEqual(f.calls, 0)

    def test_unknown_and_ambiguous_receipts(self):
        for reply in ([6, 7], [1, 4]):
            self.orders["test_observed"][0] = reply
            self.orders["test_offers"][0, 0, :2] = [1, 4]
            with front.Front(self.public, self.orders) as f:
                with self.assertRaises(ValueError):
                    f.fetch([0], [0])
                self.assertEqual(f.calls, 2)
