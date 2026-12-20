"""Independent checks of the four in-memory dispatch tools and feedback paths."""

import bz2
import gzip
import json
import plistlib
import unittest
from unittest.mock import patch

import numpy as np
import rtm_trace_tools as tools


class TraceTools(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = tools.table()

    def test_full_outcomes_and_receipts(self):
        self.assertEqual(tools.FAMILIES, ("zlib", "csv", "compression", "document"))
        self.assertEqual(set(self.data), {"bits", "status", "receipts"})
        bits, status, receipts = (self.data[k] for k in ("bits", "status", "receipts"))
        self.assertEqual(bits.shape, (4, 4, 2))
        self.assertEqual(status.shape, (4, 4, 3, 24))
        self.assertEqual(receipts.shape, status.shape)
        self.assertEqual(receipts.dtype.kind, "U")
        self.assertTrue(all(not a.dtype.hasobject for a in self.data.values()))
        self.assertTrue(np.all(receipts != ""))
        for f in range(4):
            np.testing.assert_array_equal(bits[f], [[1, 1], [1, 0], [0, 0], [0, 1]])
            for state, correct in enumerate((0, 1, 2, 0)):
                for action in range(3):
                    np.testing.assert_array_equal(
                        status[f, state, action], int(action != correct)
                    )
                self.assertEqual(len(set(receipts[f, state, correct])), 24)
                np.testing.assert_array_equal(
                    receipts[f, state, correct], receipts[f, 0, 0]
                )

    def test_sender_check_then_convert_or_retain(self):
        # A sender check alone cannot distinguish equal versions from a mismatch.
        for f, state in np.ndindex(4, 4):
            is_a, _ = self.data["bits"][f, state]
            action = 1 if is_a else 2
            results = self.data["status"][f, state]
            failed = results[action, 0]
            self.assertEqual(failed, int(state in (0, 3)))
            np.testing.assert_array_equal(results[0 if failed else action, 1:], 0)

    def test_loop_and_first_transfer_inform_subsequent_records_only(self):
        for f, state in np.ndindex(4, 4):
            _, equal = self.data["bits"][f, state]
            results = self.data["status"][f, state]
            first = 0 if equal else 1
            rejected = results[first, 0]
            self.assertEqual(rejected, int(state == 2))
            following = 2 if rejected else first
            np.testing.assert_array_equal(results[following, 1:], 0)
            if not equal:
                np.testing.assert_array_equal(results[3 - following], 1)

    def test_inspection_and_work_never_share_a_record(self):
        for family in tools.FAMILIES:
            if family in ("zlib", "csv"):
                obj, key = tools.dispatch.codec, "record"
            else:
                obj, key = tools, "_record"
            with patch.object(obj, key, wraps=getattr(obj, key)) as records:
                tools.inspect(family, 1, 1)
                tools.inspect(family, 2, 3)
                for n in range(1, 25):
                    tools.execute(family, 1, n, 1)
                self.assertEqual(
                    [c.args[1] for c in records.call_args_list], [0, 0, *range(1, 25)]
                )

    def test_native_formats_and_single_attempt(self):
        for family, read_a, read_b in (
            ("compression", gzip.decompress, bz2.decompress),
            ("document", json.loads, lambda b: plistlib.loads(b, fmt=plistlib.FMT_XML)),
        ):
            x = tools._record(family, 7)
            self.assertEqual(read_a(tools._encode(family, 0, x)), x)
            self.assertEqual(read_b(tools._encode(family, 1, x)), x)
            with patch.object(tools, "_decode", wraps=tools._decode) as decode:
                result, calls, receipt = tools.execute(family, 2, 7, 1)
                self.assertEqual((result, calls, decode.call_count), (1, 2, 1))
                self.assertTrue(receipt)
            self.assertEqual(tools.execute(family, 2, 7, 2)[:2], (0, 4))
            self.assertEqual(tools.execute(family, 0, 7, 1)[:2], (1, 4))

    def test_invalid_calls(self):
        for family in tools.FAMILIES:
            for state, n, action in (
                (-1, 1, 1),
                (4, 1, 0),
                (0, 0, 0),
                (1, 25, 2),
                (0, 1, 3),
                (1, 1.0, 1),
            ):
                with self.assertRaises(ValueError):
                    tools.execute(family, state, n, action)
            for k in (0, 2, 4, True):
                with self.assertRaises(ValueError):
                    tools.inspect(family, 1, k)
        with self.assertRaises(ValueError):
            tools.inspect("unknown", 1, 1)
        with self.assertRaises(ValueError):
            tools.execute("unknown", 0, 1, 0)
