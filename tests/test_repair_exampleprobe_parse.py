import unittest

import numpy as np
import rtm_repair_casetransfer_data as data
from rtm_repair_exampleprobe_parse import parse


def prompt(body):
    return f"`ignored`\n[9]\nfield: {body}\nU+0061\n-1"


class LiteralParser(unittest.TestCase):
    def test_visible_example_and_descriptive_panels(self):
        current = data.io.load(data.DEST, data.PINS[7057])
        old = data.io.load(data.prev.DEST, data.PINS[7051])
        self.assertEqual(current["prompt"].shape, (64, 2))
        for i, j in np.ndindex(64, 2):
            with self.subTest(ticket=i, display=j):
                self.assertEqual(
                    parse(current["prompt"][i, j]), tuple(current["example"][i])
                )
                self.assertIsNone(parse(old["prompt"][i, j]))

    def test_changed_literals(self):
        for body, expected in [
            ("`[58, -103]` → `45`", ("[58, -103]", "45")),
            ("-8.725원 → +4.100e-3원", ("-8.725", "+4.100e-3")),
            ("‘茶,Ä,Σ’ → ‘차,ä,σ’", ("茶,Ä,Σ", "차,ä,σ")),
            (r'‘"hi,]",z’ → ["hi,]", "\"z"]', ('"hi,]",z', r'["hi,]", "\"z"]')),
            ("` x ` → ` y `", (" x ", " y ")),
            ("[U+1F610 U+006F] → [U+0061]", ("😐o", "a")),
            ("U+0061 → U+0078 U+0300", ("a", "x\u0300")),
            ("`Ré` (U+00E9) → `Ré` (U+0065 U+0301)", ("Ré", "Re\u0301")),
        ]:
            with self.subTest(body=body):
                self.assertEqual(parse(prompt(body)), expected)

    def test_abstain(self):
        for body in (
            "",
            "`a`",
            "`a` → `b` or `c`",
            "`x` → `y` → 23",
            "`x` U+007A → `y`",
            "`x` → `y` U+ZZZZ",
            "`x` → `y` [",
            "‘a → ‘b’",
            "`a` → `b",
            "`` → `b`",
            "[7,] → 3",
            "`[7` → `0`",
            "[U+D800] → [U+0061]",
            "[U+110000] → 7",
            "1.2.3 → 4",
            "--13 → 9",
            "v1 → v2",
            "3.2e → 1",
        ):
            with self.subTest(body=body):
                self.assertIsNone(parse(prompt(body)))

    def test_envelope(self):
        text = prompt("`x` → `y`")
        self.assertIsNone(parse(text.replace(": ", ":")))
        self.assertIsNone(parse(text.replace("field", "")))
        self.assertIsNone(parse(text + "\nmore"))
        self.assertIsNone(parse(text.splitlines()[2]))
