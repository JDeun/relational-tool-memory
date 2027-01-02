"""Matched-version round trips and schema validation only."""

import unittest
import zlib

import rtm_dispatch_codecs as codec


class DispatchCodecs(unittest.TestCase):
    def test_record_catalog_and_matching_round_trips(self):
        self.assertEqual(codec.FAMILIES, ("zlib", "csv", "struct", "datetime"))
        for family in codec.FAMILIES:
            records = [codec.record(family, n) for n in range(32)]
            self.assertEqual(len(set(records)), 32)
            for value in records:
                self.assertIsInstance(value, tuple)
                self.assertEqual(len(value), 3)
                self.assertTrue(all(isinstance(part, str) for part in value))
                if family == "datetime":
                    d, m, y = map(int, value)
                    self.assertEqual(len(value[2]), 4)
                    self.assertTrue(2001 <= y <= 2012)
                    self.assertEqual(len({d, m, y - 2000}), 3)
                    self.assertTrue({d, m, y - 2000} <= set(range(1, 13)))
                for version in (0, 1):
                    wire = codec.encode(family, version, value)
                    self.assertIsInstance(wire, bytes)
                    self.assertEqual(codec.decode(family, version, wire), value)

    def test_matched_text_with_quotes_and_numeric_boundaries(self):
        for family, value in (
            ("csv", ("", "south; north, west", 'first "row"\r\n진입')),
            ("zlib", ('"nested"', "행\n조회", "")),
            ("struct", ("65535", "0", "259")),
            ("datetime", ("29", "2", "2004")),
        ):
            for version in (0, 1):
                payload = codec.encode(family, version, value)
                self.assertEqual(codec.decode(family, version, payload), value)

    def test_invalid_arguments(self):
        for n in (-1, 32, 0.5, True, "1", None):
            with self.assertRaises(ValueError):
                codec.record("csv", n)
        for family, version in (
            ("missing", 0),
            ("csv", 2),
            ("struct", -1),
            ("zlib", True),
            ("datetime", 1.0),
        ):
            with self.assertRaises(ValueError):
                codec.encode(family, version, ("1", "2", "2003"))
            with self.assertRaises(ValueError):
                codec.decode(family, version, b"123456")
        with self.assertRaises(ValueError):
            codec.record("missing", 0)
        for family in codec.FAMILIES:
            for value in (
                (),
                ("a", "b"),
                ("a", "b", "c", "d"),
                ("a", "b", 3),
                ["1", "2", "2003"],
            ):
                with self.assertRaises(ValueError):
                    codec.encode(family, 0, value)
            for wire in (b"", None, "1,2,3", bytearray(6)):
                with self.assertRaises(ValueError):
                    codec.decode(family, 1, wire)
        for family, value in (
            ("struct", ("0", "65536", "0")),
            ("struct", ("-1", "0", "1")),
            ("datetime", ("31", "2", "2001")),
            ("datetime", ("1", "1", "2100")),
        ):
            with self.assertRaises(ValueError):
                codec.encode(family, 1, value)

    def test_invalid_wire_and_field_counts(self):
        for payload in (b'["one","two"]', b'["a",2,"c"]', b'{"a":1}', b"not json"):
            with self.assertRaises(ValueError):
                codec.decode("zlib", 0, zlib.compress(payload))
        compressed = codec.encode("zlib", 0, ("a", "b", "c"))
        for family, wire in (
            ("zlib", compressed[:-1]),
            ("zlib", compressed + b"extra"),
            ("zlib", b"plain"),
            ("csv", b"a,b"),
            ("csv", b"a,b,c,d"),
            ("csv", b"a,b,c\nd,e,f"),
            ("csv", b'a,b,"unfinished'),
            ("csv", b"\xff,b,c"),
            ("struct", b"x" * 7),
            ("datetime", b"31/02/01"),
            ("datetime", b"1/2/03"),
        ):
            with self.subTest(family=family, wire=wire), self.assertRaises(ValueError):
                codec.decode(family, 0, wire)
