"""Synthetic checks only. No CPython source data is consumed here."""

import hashlib
import unittest
import zlib
from unittest.mock import patch

import switch_corpus as corpus


class TestSwitchCorpus(unittest.TestCase):
    def test_offsets_and_global_suffix_deduplication(self):
        first = b"a" * 2048
        other = b"c" * 2048
        prefix = b"p" * 1024
        duplicate_suffix = b"x" * 1536 + first[-512:]
        files = [
            ("a", "file0", prefix + first + first + other + b"t" * 2047),
            ("b", "file1", prefix + duplicate_suffix + first),
            ("c", "file2", prefix + b"d" * 2048),
            ("d", "file3", prefix + b"s" * 2047),
        ]
        with patch.object(corpus, "_files", return_value=files):
            table = corpus.catalogue()
            self.assertEqual(table, corpus.catalogue())
            self.assertEqual(list(table), ["a", "b", "c", "d"])
            self.assertEqual(
                table["a"],
                [
                    {"name": "file0", "offset": 1024, "block": first},
                    {"name": "file0", "offset": 5120, "block": other},
                ],
            )
            self.assertEqual(table["b"], [])
            self.assertEqual(table["c"][0]["block"], b"d" * 2048)
            self.assertEqual(table["d"], [])
            expected = {
                k: {"bytes": len(d), "sha256": hashlib.sha256(d).hexdigest()}
                for _, k, d in files
            }
            self.assertEqual(corpus.manifests(), expected)

    def test_independent_stream_sizes(self):
        prefix = bytes(range(256)) * 4
        parts = [prefix[75:203], b"X" * 32, prefix[10:202], prefix[-512:]]
        block = prefix + b"".join(parts[:3]) + b"g" * 160 + parts[-1]
        for flag, strategy in [
            (True, zlib.Z_DEFAULT_STRATEGY),
            (False, zlib.Z_HUFFMAN_ONLY),
        ]:
            expected = []
            for part in parts:
                lengths = []
                for kwargs in [{}, {"zdict": prefix}]:
                    enc = zlib.compressobj(6, zlib.DEFLATED, 15, 8, strategy, **kwargs)
                    packet = (
                        enc.compress(part[:9])
                        + enc.compress(part[9:])
                        + enc.flush(zlib.Z_FINISH)
                    )
                    lengths.append(len(packet))
                expected.append(lengths[0] - lengths[1])
            self.assertEqual(corpus.measurements(block, flag), expected)
            self.assertTrue(all(type(n) is int for n in expected))
        self.assertEqual(corpus.measurements(block), corpus.measurements(block, True))
        self.assertGreater(corpus.measurements(block)[-1], 0)
        self.assertLess(corpus.measurements(block, False)[-1], 0)

    def test_inaccessible_gap(self):
        block = bytes(range(256)) * 8
        changed = block[:1376] + b"z" * 160 + block[1536:]
        for flag in [True, False]:
            self.assertEqual(
                corpus.measurements(block, flag), corpus.measurements(changed, flag)
            )

    def test_invalid_inputs(self):
        for value in [b"", bytes(2047), bytes(2049), "a" * 2048]:
            with self.assertRaises(ValueError):
                corpus.measurements(value)

    def test_trailing_data_is_rejected(self):
        with patch.object(corpus.zlib, "decompressobj") as decoder:
            decoder.return_value.decompress.return_value = b"a" * 128
            decoder.return_value.flush.return_value = b""
            decoder.return_value.eof = True
            decoder.return_value.unused_data = b"x"
            decoder.return_value.unconsumed_tail = b""
            with self.assertRaises(ValueError):
                corpus.measurements(b"a" * 2048)
