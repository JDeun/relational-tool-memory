import json
import unittest

import rtm_repair_anchorkey_data as src


class Archive(unittest.TestCase):
    def test_archive_format(self):
        _, a = src.report()
        old = src.io.load(src.old.DEST, src.PINS[6967])
        for i, line in enumerate(a["archive"]):
            example = json.loads(line.split("[input,off,on]: ")[1])
            self.assertEqual(example, [old["inputs"][i, 1], *old["outputs"][i, 1]])
        for row, pair in zip(a["prompt"], a["pair"], strict=True):
            for order, text in enumerate(row):
                x, y, *suffix = text.splitlines()
                self.assertEqual(
                    x, "A. " + a["archive"][pair[order]] + ". State: pending"
                )
                self.assertEqual(
                    y, "B. " + a["archive"][pair[1 - order]] + ". State: pending"
                )
                self.assertEqual(len(suffix), 3)
        self.assertEqual(set(a), {"prompt", "archive", "pair", "receipt"})

    def test_displays(self):
        _, a = src.report()
        broken = a["prompt"].astype(object)
        broken[1, 1] += "!"
        with self.assertRaises(ValueError):
            src.prompts(a["pair"], broken, a["archive"])
