import unittest

from rtm_lib_source import decode, describe, prefix, span

UID = "e8ed3334-8b65-45a6-aed0-03ab1adbfd5f"


class SourceTests(unittest.TestCase):
    def test_overlap(self):
        with self.assertRaises(ValueError):
            decode(b'["1.1.1"]', f'["1"]\na="{UID}"\n["1.1"]\na="{UID}"'.encode())

    def test_end(self):
        frames, skipped, _ = decode(
            b'["0.6.9"]\n["0.7.0"]\n["0.8.8"]\n["0.9.0"]\n["1.0.0"]\nyanked=true\n["1.1.1-alpha"]',
            f'["0.7-0.8"]\na="{UID}"'.encode(),
        )
        self.assertEqual(list(frames.values()), [(), (UID,), (UID,), ()])
        self.assertEqual(skipped, {"withdrawn": 1, "nonstandard": 1})

    def test_reread(self):
        x = describe({"abc": [set("a"), set("ab"), set("bc"), set("abc")]}, set("b"))
        self.assertEqual(
            (x["new"], x["known_new"], x["returned"], x["lost"], x["pairs"]),
            (2, 1, 1, 1, 0),
        )

    def test_prefix(self):
        self.assertEqual(span("v2.0 - *"), ((2, 0), ()))
        self.assertEqual(span("1.0.1 - 1"), ((1, 0, 1), (1,)))
        for v in ("1.0.1.0", "v1..1", ">1"):
            with self.assertRaises(ValueError):
                prefix(v)
